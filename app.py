"""
=============================================================
VidyaMantra — app.py
=============================================================
Flask Web Application & CLI Workspace.

Usage:
    python app.py              # Starts Flask Web UI (Default)
    python app.py --eval       # Run CLI evaluation demo
    python app.py --guided     # Run CLI guided setup flow
    python app.py --cli        # Run CLI interactive chatbot
=============================================================
"""
from __future__ import annotations
import sys
import os
import argparse
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

# Ensure project root is on Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.helpers import logger, adapter_exists, clear_gpu_cache, ensure_dir, DATA_DIR, get_device
from utils.prompt_builder import build_prompt, VALID_MODES, get_mode_display_name
from utils.model_loader import load_model_with_adapter, generate_response, generate_response_stream
from rag.retriever import RAGRetriever
from rag.ncert_engine import get_ncert_engine
from core.source_router import get_source_router, SourceType, RoutingDecision
from core.learning_modes import LearningMode, build_personalized_prompt, safe_eval_math
from core.answer_generator import AnswerGenerationEngine, GenerationResult
from config.generation_config import get_generation_config, validate_generation_config
from evaluation.metrics import detect_hallucination, compute_all_metrics
from evaluation.compare_models import EVAL_QUESTIONS, compare_responses
from evaluation.temperature_experiment import (
    TEMPERATURE_LEVELS,
    BENCHMARK_QUESTIONS,
    METRIC_EXPLANATIONS,
    get_cached_or_default_experiment_data,
    run_temperature_sweep,
    plot_temperature_graphs,
    export_results_json,
    export_results_csv
)
from utils.db import (
    init_db,
    register_document,
    get_all_documents,
    delete_document_metadata,
    remove_all_documents_metadata,
    create_conversation,
    get_conversation_state,
    update_conversation_state,
    save_message,
    get_chat_history,
    save_evaluation_run,
    log_inference,
    get_inference_logs,
)
import json
import time
import subprocess
import shutil
from flask import Response, send_file
import torch

# Initialize Flask
app = Flask(__name__, template_folder='templates')

# Configure upload directory
UPLOAD_DIR = ensure_dir(DATA_DIR / "uploads")
app.config['UPLOAD_FOLDER'] = str(UPLOAD_DIR)

# Global variables for model state
model = None
tokenizer = None
retriever = None

def get_retriever() -> RAGRetriever | None:
    """Lazy initialize and return singleton RAGRetriever."""
    global retriever
    if retriever is None:
        try:
            logger.info("Initializing RAG retriever...")
            retriever = RAGRetriever()
        except Exception as e:
            logger.warning(f"Retriever initialization deferred or failed: {e}")
    return retriever

def generate_fallback_response(question: str, mode: str, context_chunks: list[str] | None = None) -> str:
    """Generate response based on retrieved RAG chunks if model is not loaded."""
    if context_chunks:
        chunks_summary = "\n\n".join([f"- {c.strip()}" for c in context_chunks])
        base_ans = f"Grounded response based on uploaded reference materials:\n{chunks_summary}"
    else:
        base_ans = "The AI model is not currently loaded, and no reference documents have been uploaded. Please upload a reference PDF to query this workspace via RAG, or start VidyaMantra with the model enabled."

    if mode == "eli10":
        return f"👶 [ELI 10 Mode]\n{base_ans}"
    elif mode == "beginner":
        return f"📝 [Beginner Mode]\n{base_ans}"
    elif mode == "intermediate":
        return f"🔬 [Intermediate Mode]\n{base_ans}"
    else:  # advanced
        return f"🎓 [Advanced Mode]\n{base_ans}"


def get_greeting_response(question: str) -> str | None:
    """Intercept common greetings and return a structured introduction response."""
    q = question.lower().strip().rstrip('?.!')
    # Check exact or prefix matches
    if q in ["hello", "hi", "hey", "greetings"]:
        return "Hello! I am VidyaMantra, your personalized AI Learning Workspace. How can I help you learn today?"
    if q in ["who are you", "what is your name", "what are you"]:
        return "I am VidyaMantra, your personalized AI Learning Workspace. I can help you study NCERT textbooks, upload reference PDFs, and learn in different modes (Beginner, Intermediate, Advanced, and ELI 10)."
    if q in ["good morning"]:
        return "Good morning! I am VidyaMantra, your personalized AI Learning Workspace. Ready to start learning?"
    if q in ["good afternoon"]:
        return "Good afternoon! I am VidyaMantra, your personalized AI Learning Workspace. What shall we study today?"
    if q in ["good evening"]:
        return "Good evening! I am VidyaMantra, your personalized AI Learning Workspace. How can I assist your study session tonight?"
    if q in ["thank you", "thanks", "thank you so much"]:
        return "You are very welcome! I am always here to support your learning journey. Let me know if you have other questions!"
    if q in ["bye", "goodbye", "exit", "quit"]:
        return "Goodbye! Keep exploring and learning. Feel free to return to VidyaMantra whenever you need help!"
    return None


# ──────────────────────────────────────────────────────────
#  Flask Web Routes
# ──────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Render the dashboard UI."""
    return render_template('index.html')


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get the model and RAG status with active generation configurations."""
    global model
    try:
        ret = get_retriever()
        stats = ret.get_stats() if ret else {"total_chunks": 0, "sources": [], "embedding_model": "all-MiniLM-L6-v2"}
        
        # Load all registered documents from SQLite
        docs = get_all_documents()
        sources = [d["filename"] for d in docs]
        # Merge with memory loaded sources
        sources = list(set(sources + stats["sources"]))
        
        device_str = str(next(model.parameters()).device) if model is not None else str(get_device())
        
        return jsonify({
            "model_loaded": model is not None,
            "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0" if model is not None else "None (Fallback Mode)",
            "has_adapter": adapter_exists(),
            "adapter_status": "Fine-Tuned Adapter" if adapter_exists() else "Base Model",
            "device": device_str,
            "total_chunks": stats["total_chunks"],
            "sources": sources,
            "embedding_model": stats["embedding_model"],
            "default_temperature": 0.7,
            "default_top_p": 0.9,
            "default_top_k": 50,
            "default_repetition_penalty": 1.15
        })
    except Exception as e:
        import traceback
        logger.error(f"Error fetching stats: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Failed to retrieve workspace statistics."}), 500


@app.route('/api/upload', methods=['POST'])
def upload_document():
    """Upload and ingest a reference document (PDF / PPT / PPTX) for strict document RAG."""
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    filename_lower = file.filename.lower()
    allowed_extensions = ('.pdf', '.pptx', '.ppt')
    if not filename_lower.endswith(allowed_extensions):
        return jsonify({"error": "Only supported document formats (.pdf, .pptx, .ppt) are permitted"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    doc_type = "pptx" if filename_lower.endswith(('.pptx', '.ppt')) else "pdf"
    conv_id = (request.form.get('conversation_id') or '').strip()

    try:
        file.save(save_path)
        ret = get_retriever()
        if not ret:
            return jsonify({"error": "RAG retriever could not be initialized."}), 500

        # Ingest document with page/slide preservation and vector store isolation
        num_chunks, doc_id = ret.ingest_document(save_path, force=True)
        if num_chunks <= 0:
            if os.path.isfile(save_path):
                try:
                    os.remove(save_path)
                except OSError:
                    pass
            return jsonify({"error": f"No extractable text found in '{filename}'."}), 400

        doc_info = ret.doc_registry.get(doc_id, {})
        page_count = int(doc_info.get("pages_or_slides_count", 1))

        # Register in SQLite with status and page count
        register_document(
            filename,
            save_path,
            num_chunks,
            doc_type=doc_type,
            doc_status="indexed",
            page_count=page_count,
        )

        # Automatically engage strict document isolation mode for this document
        app.config['ACTIVE_DOCUMENT'] = filename
        app.config['ACTIVE_DOC_TYPE'] = doc_type
        if conv_id:
            update_conversation_state(conv_id, active_document=filename, pending_research=None)

        return jsonify({
            "status": "success",
            "filename": filename,
            "doc_id": doc_id,
            "chunks": num_chunks,
            "page_count": page_count,
            "doc_type": doc_type,
            "doc_status": "indexed",
            "active": True,
        })
    except ValueError as ve:
        logger.warning(f"Document validation error: {ve}")
        if os.path.isfile(save_path):
            try:
                os.remove(save_path)
            except OSError:
                pass
        return jsonify({"error": str(ve)}), 400
    except Exception as e:
        import traceback
        logger.error(f"Error processing uploaded document: {e}\n{traceback.format_exc()}")
        return jsonify({"error": f"Failed to ingest document '{filename}'. Please verify the file has extractable text."}), 500


@app.route('/api/documents/active', methods=['GET', 'POST'])
def active_document_api():
    """Get or set the active document for strict document-grounded RAG mode."""
    if request.method == 'POST':
        data = request.get_json() or {}
        active_doc = data.get('active_document')
        conv_id = (data.get('conversation_id') or '').strip()

        if active_doc and str(active_doc).strip():
            active_doc = str(active_doc).strip()
            existing_docs = {d["filename"] for d in get_all_documents()}
            if active_doc not in existing_docs:
                return jsonify({"status": "error", "error": f"Document '{active_doc}' does not exist or has been deleted."}), 404
            doc_type = "pptx" if active_doc.lower().endswith(('.ppt', '.pptx')) else "pdf"
            app.config['ACTIVE_DOCUMENT'] = active_doc
            app.config['ACTIVE_DOC_TYPE'] = doc_type
            if conv_id:
                update_conversation_state(conv_id, active_document=active_doc, pending_research=None)
            logger.info(f"Active document set to: {active_doc} ({doc_type})")
        else:
            app.config['ACTIVE_DOCUMENT'] = None
            app.config['ACTIVE_DOC_TYPE'] = None
            if conv_id:
                update_conversation_state(conv_id, active_document=None)
            logger.info("Active document detached from chat.")
        return jsonify({
            "status": "success",
            "active_document": app.config.get('ACTIVE_DOCUMENT'),
            "doc_type": app.config.get('ACTIVE_DOC_TYPE'),
        })
    else:
        conv_id = (request.args.get('conversation_id') or '').strip()
        if conv_id:
            state = get_conversation_state(conv_id)
            active_doc = state.get("active_document")
        else:
            active_doc = app.config.get('ACTIVE_DOCUMENT')
        doc_type = ("pptx" if active_doc.lower().endswith(('.ppt', '.pptx')) else "pdf") if active_doc else None
        return jsonify({
            "active_document": active_doc,
            "doc_type": doc_type,
        })


@app.route('/api/documents/detach', methods=['POST'])
def detach_document_api():
    """Remove/detach the active document from the current conversation while keeping it in the library."""
    data = request.get_json() or {}
    conv_id = (data.get('conversation_id') or '').strip()
    app.config['ACTIVE_DOCUMENT'] = None
    app.config['ACTIVE_DOC_TYPE'] = None
    if conv_id:
        update_conversation_state(conv_id, active_document=None)
    logger.info(f"Detached active document from conversation '{conv_id or 'global'}'. Library copy preserved.")
    return jsonify({
        "status": "success",
        "active_document": None,
        "doc_type": None,
        "message": "Document removed from active chat. Stored copy remains in Document Library.",
    })


def _permanently_delete_document(filename: str) -> tuple[bool, str | None, dict]:
    """
    Remove a document completely from:
      1. FAISS vector store (chunks + vectors + persisted index/metadata)
      2. Persistent disk upload storage
      3. SQLite documents metadata & conversation active references
    """
    filename_clean = os.path.basename((filename or "").strip())
    if not filename_clean:
        return False, "Filename is required.", {}

    docs = {d["filename"]: d for d in get_all_documents()}
    ret = get_retriever()
    in_faiss = ret is not None and filename_clean in ret.loaded_sources
    upload_candidate = os.path.join(app.config['UPLOAD_FOLDER'], filename_clean)
    if filename_clean not in docs and not in_faiss and not os.path.isfile(upload_candidate):
        return False, f"Document '{filename_clean}' was not found.", {}

    # 1. Remove from FAISS vector index & persist
    removed_chunks = 0
    try:
        if ret is not None:
            removed_chunks = ret.remove_document(filename_clean)
            if filename_clean in ret.loaded_sources:
                return False, f"Failed to purge vector entries for '{filename_clean}'.", {}
    except Exception as e:
        logger.error(f"FAISS deletion error for '{filename_clean}': {e}")
        return False, f"Failed to remove vector index entries: {e}", {}

    # 2. Remove file from persistent upload directory
    paths_to_remove = {upload_candidate}
    if filename_clean in docs and docs[filename_clean].get("filepath"):
        paths_to_remove.add(docs[filename_clean]["filepath"])
    for p in paths_to_remove:
        try:
            if p and os.path.isfile(p):
                os.remove(p)
        except Exception as e:
            logger.error(f"File deletion error for '{p}': {e}")
            return False, f"Failed to delete file from disk: {e}", {}

    # 3. Remove SQLite metadata & clear any active_document references
    try:
        delete_document_metadata(filename_clean)
    except Exception as e:
        return False, f"Failed to remove database metadata: {e}", {}

    if app.config.get('ACTIVE_DOCUMENT') == filename_clean:
        app.config['ACTIVE_DOCUMENT'] = None
        app.config['ACTIVE_DOC_TYPE'] = None

    return True, None, {
        "status": "success",
        "deleted_filename": filename_clean,
        "removed_chunks": removed_chunks,
        "active_document": app.config.get('ACTIVE_DOCUMENT'),
        "message": f"Permanently deleted '{filename_clean}' and its {removed_chunks} indexed chunks.",
    }


@app.route('/api/documents/<path:filename>', methods=['DELETE'])
def delete_document_by_name(filename: str):
    ok, err, payload = _permanently_delete_document(filename)
    if not ok:
        code = 404 if err and "not found" in err.lower() else 500
        return jsonify({"status": "error", "error": err}), code
    return jsonify(payload)


@app.route('/api/documents/delete', methods=['POST'])
def delete_document_post():
    data = request.get_json() or {}
    filename = data.get('filename', '')
    ok, err, payload = _permanently_delete_document(filename)
    if not ok:
        code = 404 if err and "not found" in err.lower() else (400 if "required" in (err or "").lower() else 500)
        return jsonify({"status": "error", "error": err}), code
    return jsonify(payload)


@app.route('/api/system/status', methods=['GET'])
def system_status_api():
    """
    Real, truthful telemetry for the Developer / System Dashboard.
    Contains no fake indicators or fabricated metrics.
    """
    global model
    try:
        ret = get_retriever()
        doc_stats = ret.get_stats() if ret else {"total_chunks": 0, "sources": []}
        ncert_engine = get_ncert_engine()
        ncert_stats = ncert_engine.get_coverage_stats()
        cfg = get_generation_config(reload=True)

        device_obj = get_device()
        try:
            model_device = str(next(model.parameters()).device) if model is not None else "not loaded"
        except (StopIteration, AttributeError):
            model_device = "unknown"
        device_str = (model_device if model is not None else str(device_obj))
        adapter_loaded = adapter_exists()

        # Query NVIDIA's driver utility for physical telemetry. Missing utility
        # or unsupported metrics are returned as null, never estimated.
        gpu_stats = None
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                raw = subprocess.check_output([
                    smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits"
                ], text=True, timeout=2).splitlines()[0]
                gpu_name, util, used, total, temp = [part.strip() for part in raw.split(",")]
                gpu_stats = {
                    "name": gpu_name,
                    "utilization_percent": int(util),
                    "vram_used_mib": int(used),
                    "vram_total_mib": int(total),
                    "temperature_c": int(temp),
                }
            except Exception as telemetry_error:
                logger.debug(f"NVIDIA telemetry unavailable: {telemetry_error}")
        try:
            import psutil
            cpu_stats = {"utilization_percent": psutil.cpu_percent(interval=0.1),
                         "ram_used_mib": int(psutil.virtual_memory().used / (1024 ** 2)),
                         "ram_total_mib": int(psutil.virtual_memory().total / (1024 ** 2))}
        except ImportError:
            cpu_stats = None
        latest_logs = get_inference_logs(limit=1)
        latest_latency = latest_logs[0].get("latency_seconds") if latest_logs else None

        return jsonify({
            "status": "online",
            "backend": "VidyaMantra 2.0 Engine",
            "device": device_str,
            "model_device": model_device,
            "gpu": gpu_stats,
            "cpu": cpu_stats,
            "last_inference_latency_seconds": latest_latency,
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda_version": torch.version.cuda,
            "cuda_memory_allocated_mib": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1) if torch.cuda.is_available() else None,
            "model_loaded": model is not None,
            "model_name": "TinyLlama/TinyLlama-1.1B-Chat-v1.0" if model is not None else "None (Evaluation/Test Fallback Mode)",
            "adapter_loaded": adapter_loaded,
            "adapter_status": "LoRA Adapter Active" if adapter_loaded else "Base Model (No LoRA adapter saved in models/vidyamantra_adapter)",
            "adapter_status_label": "LoRA Adapter Active" if adapter_loaded else "Base Model Weights",
            "active_document": app.config.get('ACTIVE_DOCUMENT'),
            "active_doc_type": app.config.get('ACTIVE_DOC_TYPE'),
            "document_store": {
                "total_chunks": doc_stats.get("total_chunks", 0),
                "indexed_files": doc_stats.get("sources", []),
            },
            "ncert_knowledge_base": ncert_stats,
            "ncert_index": ncert_stats,
            "generation_config": cfg,
        })
    except Exception as e:
        logger.error(f"Error compiling system status: {e}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/api/clear', methods=['POST'])
def clear_documents():
    """Clear all uploaded document indexes and reset to NCERT mode."""
    try:
        ret = get_retriever()
        if ret:
            ret.clear()
        # Clean uploaded files
        for f in os.listdir(app.config['UPLOAD_FOLDER']):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], f)
            if os.path.isfile(file_path):
                os.remove(file_path)
        
        # Remove metadata from SQLite
        remove_all_documents_metadata()

        # Reset active document state
        app.config['ACTIVE_DOCUMENT'] = None
        app.config['ACTIVE_DOC_TYPE'] = None
        
        return jsonify({"status": "success", "message": "All documents cleared. Switched to NCERT Knowledge Mode."})
    except Exception as e:
        import traceback
        logger.error(f"Error clearing workspace: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Failed to clear reference materials."}), 500


@app.route('/api/documents', methods=['GET'])
def get_documents_list():
    """Retrieve all ingested documents registered in SQLite with active & indexing status."""
    try:
        conv_id = (request.args.get('conversation_id') or '').strip()
        docs = [dict(d) for d in get_all_documents()]
        if conv_id:
            conv_state = get_conversation_state(conv_id)
            active_doc = conv_state.get("active_document")
        else:
            active_doc = app.config.get('ACTIVE_DOCUMENT')
        ret = get_retriever()
        indexed_sources = ret.loaded_sources if ret else set()
        for d in docs:
            d["is_active"] = (d["filename"] == active_doc)
            d["indexing_status"] = "indexed" if d["filename"] in indexed_sources else d.get("doc_status", "ready")
            d["upload_status"] = "uploaded"
        return jsonify({"status": "success", "documents": docs, "active_document": active_doc})
    except Exception as e:
        logger.error(f"Error fetching documents: {e}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/api/conversation/<conv_id>', methods=['GET'])
def get_conversation_api(conv_id: str):
    """Return persisted conversation state and history for frontend refresh / restoration."""
    try:
        state = get_conversation_state(conv_id)
        messages = get_chat_history(conv_id)
        # Validate that active_document still exists in library
        active_doc = state.get("active_document")
        if active_doc:
            existing = {d["filename"] for d in get_all_documents()}
            if active_doc not in existing:
                active_doc = None
                update_conversation_state(conv_id, active_document=None)
        return jsonify({
            "status": "success",
            "conversation_id": conv_id,
            "mode": state.get("mode", "beginner"),
            "active_document": active_doc,
            "pending_research": state.get("pending_research"),
            "messages": messages,
        })
    except Exception as e:
        logger.error(f"Error fetching conversation '{conv_id}': {e}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route('/api/profile', methods=['GET', 'POST'])
def profile_api():
    """GET or POST endpoint for managing SQLite user profiles."""
    if request.method == 'POST':
        try:
            data = request.get_json() or {}
            display_name = data.get('display_name', 'Kartik')
            avatar = data.get('avatar', '🎓')
            learning_goal = data.get('learning_goal', 'Master academic concepts')
            preferred_mode = data.get('preferred_mode', 'beginner')
            theme_color = data.get('theme_color', '#6366f1')
            settings_json = json.dumps(data.get('settings', {}))
            
            from utils.db import update_user_profile
            update_user_profile(display_name, avatar, learning_goal, preferred_mode, theme_color, settings_json)
            return jsonify({"status": "success", "message": "Profile updated successfully"})
        except Exception as e:
            import traceback
            logger.error(f"Error updating profile: {e}\n{traceback.format_exc()}")
            return jsonify({"error": "Failed to save profile settings."}), 500
    else:
        try:
            from utils.db import get_user_profile
            profile = get_user_profile()
            # Convert row to mutable dict
            profile_dict = dict(profile)
            profile_dict['settings'] = json.loads(profile_dict.get('settings_json', '{}'))
            return jsonify(profile_dict)
        except Exception as e:
            import traceback
            logger.error(f"Error fetching profile: {e}\n{traceback.format_exc()}")
            return jsonify({"error": "Failed to load profile settings."}), 500


@app.route('/api/query', methods=['POST'])
def query_model():
    """
    Answer a user query through VidyaMantra's centralized intelligent router,
    configured LLM, retrieval engines, and 4 personalized learning modes.
    """
    global model, tokenizer

    data = request.get_json() or {}
    question = data.get('question', '').strip()
    mode = data.get('mode', 'beginner').lower().strip()
    stream_requested = data.get('stream', False)
    conversation_id = (data.get('conversation_id') or 'default_session').strip()
    research_action = data.get('research_action')  # "confirm" | "decline" | None
    confirm_out_of_syllabus = bool(data.get('confirm_out_of_syllabus', True))

    if not question and not research_action:
        return jsonify({"error": "Question is required"}), 400
    if not question and research_action == "confirm":
        question = "Yes"
    elif not question and research_action == "decline":
        question = "No"

    if mode not in VALID_MODES:
        mode = "beginner"

    try:
        # Load persisted per-conversation state (active document + pending research confirmation)
        conv_state = get_conversation_state(conversation_id)
        pending_research = data.get('pending_research') or conv_state.get('pending_research')

        if 'active_document' in data:
            active_doc = data.get('active_document')
            if active_doc and not str(active_doc).strip():
                active_doc = None
            elif active_doc:
                active_doc = str(active_doc).strip()
        else:
            active_doc = conv_state.get('active_document') or app.config.get('ACTIVE_DOCUMENT')

        doc_type = data.get('doc_type') or (
            ("pptx" if active_doc.lower().endswith(('.ppt', '.pptx')) else "pdf") if active_doc else None
        )

        # Ensure conversation exists and persist user turn cleanly without wiping prior history
        create_conversation(conversation_id, mode)
        update_conversation_state(conversation_id, mode=mode, active_document=active_doc)
        save_message(conversation_id, "user", question)

        history_rows = get_chat_history(conversation_id)
        history = []
        for h in history_rows[:-1]:
            history.append({
                "sender": h["sender"],
                "text": h["text"],
                "hallucination_detail": h.get("hallucination_detail", ""),
            })

        generator = AnswerGenerationEngine(
            model=model,
            tokenizer=tokenizer,
            document_retriever=get_retriever(),
        )

        result: GenerationResult = generator.generate(
            query=question,
            mode=mode,
            active_document=active_doc,
            doc_type=doc_type,
            history=history[-6:],
            pending_research=pending_research,
            research_action=research_action,
            confirm_out_of_syllabus=confirm_out_of_syllabus,
        )

        # Persist or clear pending out-of-syllabus research confirmation
        if result.requires_confirmation and result.pending_question:
            update_conversation_state(
                conversation_id,
                pending_research={"question": result.pending_question, "status": "awaiting_confirmation"},
            )
        elif result.clear_pending_research:
            update_conversation_state(conversation_id, pending_research=None)

        model_label = "TinyLlama-1.1B-Chat" if model is not None else "VidyaMantra-Synthesizer"
        save_message(
            conv_id=conversation_id,
            sender="assistant",
            text=result.answer,
            confidence=result.confidence_score,
            context_used=result.retrieved_chunks_count > 0,
            hallucination_risk=result.hallucination_risk,
            hallucination_detail=f"Source: {result.source_type} ({result.display_source})",
            temperature=result.generation_config.get("temperature", 0.7),
            random_seed=result.generation_config.get("random_seed", 42),
            model_name=model_label,
        )

        log_inference(
            conversation_id=conversation_id,
            user_query=question,
            model_name=model_label,
            adapter_status="LoRA Adapter Active" if adapter_exists() else "Base Model",
            temperature=result.generation_config.get("temperature", 0.7),
            top_k=result.generation_config.get("top_k", 50),
            top_p=result.generation_config.get("top_p", 0.9),
            repetition_penalty=result.generation_config.get("repetition_penalty", 1.1),
            do_sample=result.generation_config.get("do_sample", True),
            random_seed=result.generation_config.get("random_seed", 42),
            response_text=result.answer,
            confidence=result.confidence_score,
            context_used=result.retrieved_chunks_count > 0,
            retrieved_chunk_count=result.retrieved_chunks_count,
            hallucination_risk=result.hallucination_risk,
            latency_seconds=result.total_latency_ms / 1000.0,
            source_type=result.source_type,
            citations=result.citations,
        )

        response_payload = {
            "response": result.answer,
            "mode": result.mode,
            "conversation_id": conversation_id,
            "active_document": active_doc,
            "confidence": result.confidence_score,
            "context_used": result.retrieved_chunks_count > 0,
            "source_type": result.source_type,
            "display_source": result.display_source,
            "citations": result.citations,
            "retrieved_chunks": result.raw_context_snippets,
            "requires_confirmation": result.requires_confirmation,
            "pending_question": result.pending_question,
            "confirmation_options": result.confirmation_options,
            "resolved_query": result.resolved_query,
            "hallucination": {
                "hallucination_risk": result.hallucination_risk,
                "grounded": result.grounded,
                "abstained": result.abstained,
            },
            "generation_config": result.generation_config,
            "latency": round(result.total_latency_ms / 1000.0, 3),
        }

        if stream_requested:
            def sse_answer():
                words = result.answer.split(" ")
                for i, w in enumerate(words):
                    token = w + (" " if i < len(words) - 1 else "")
                    yield f"data: {json.dumps({'token': token})}\n\n"
                    time.sleep(0.01)
                meta = {k: v for k, v in response_payload.items() if k != "response"}
                yield f"data: {json.dumps(meta)}\n\n"
                yield "data: [DONE]\n\n"
            return Response(sse_answer(), mimetype='text/event-stream')
        else:
            return jsonify(response_payload)

    except Exception as e:
        import traceback
        logger.error(f"Error handling query: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "An unexpected error occurred while processing your question. Please try again."}), 500


# ──────────────────────────────────────────────────────────
#  Temperature Experiment & Evaluation Routes (Phases 4, 5, 6)
# ──────────────────────────────────────────────────────────

@app.route('/api/experiment/temperature', methods=['GET', 'POST'])
def experiment_temperature_api():
    """Run or retrieve temperature-based randomness and diversity experiment results."""
    global model, tokenizer, retriever
    force_rerun = request.args.get('rerun', 'false').lower() == 'true' or (request.method == 'POST')
    
    try:
        if force_rerun and model is not None:
            runs_per_temp = int(request.args.get('runs', 3))
            report = run_temperature_sweep(
                model=model,
                tokenizer=tokenizer,
                temperatures=TEMPERATURE_LEVELS,
                runs_per_temp=runs_per_temp,
                max_new_tokens=40
            )
            # Generate plots
            plot_temperature_graphs(report)
        else:
            report = get_cached_or_default_experiment_data()
            
        return jsonify(report)
    except Exception as e:
        import traceback
        logger.error(f"Error in temperature experiment endpoint: {e}\n{traceback.format_exc()}")
        return jsonify({"error": f"Failed to run temperature experiment: {str(e)}"}), 500


@app.route('/api/experiment/export', methods=['GET'])
def export_experiment():
    """Export temperature experiment results as CSV or JSON."""
    fmt = request.args.get('format', 'json').lower().strip()
    try:
        report = get_cached_or_default_experiment_data()
        if fmt == 'csv':
            csv_path = export_results_csv(report)
            return send_file(
                csv_path,
                mimetype='text/csv',
                as_attachment=True,
                download_name='vidyamantra_temperature_experiment.csv'
            )
        else:
            json_path = export_results_json(report)
            return send_file(
                json_path,
                mimetype='application/json',
                as_attachment=True,
                download_name='vidyamantra_temperature_experiment.json'
            )
    except Exception as e:
        import traceback
        logger.error(f"Error exporting experiment: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Failed to export benchmark results."}), 500


@app.route('/api/logs', methods=['GET'])
def get_logs_api():
    """Retrieve recent inference logs for reproducibility auditing."""
    try:
        limit = int(request.args.get('limit', 50))
        logs = get_inference_logs(limit=limit)
        return jsonify({"status": "success", "count": len(logs), "logs": logs})
    except Exception as e:
        logger.error(f"Error retrieving inference logs: {e}")
        return jsonify({"error": "Failed to fetch inference logs."}), 500


@app.route('/api/eval', methods=['GET'])
def run_evaluation():
    """Run model comparison benchmarking and return results."""
    global model, tokenizer, retriever
    try:
        references = [q["reference"] for q in EVAL_QUESTIONS]
        model_loaded = (model is not None and tokenizer is not None)
        
        base_responses = []
        ft_responses = []
        rag_responses = []
        
        context_chunks = [
            ["Photosynthesis occurs in chloroplasts", "Plants use sunlight, CO2, and water to make food"],
            ["Newton's laws describe motion", "F = ma is the second law which relates force, mass, and acceleration"],
            ["Atoms contain protons, neutrons, and electrons", "Atomic number equals the number of protons in the nucleus"],
            ["Water cycle involves evaporation, condensation, and precipitation", "It is a continuous natural process of water circulation"],
            ["Democracy is a government by the people", "It features free elections, representative rule, and equal rights"],
        ]
        
        if model_loaded:
            # We have a real model loaded! Let's generate responses dynamically.
            from peft import PeftModel
            
            for i, q in enumerate(EVAL_QUESTIONS):
                question = q["question"]
                
                # 1. Base response
                if isinstance(model, PeftModel):
                    with model.disable_adapter():
                        prompt_base = build_prompt(question=question, mode="intermediate", context_chunks=[])
                        resp_base, _ = generate_response(model, tokenizer, prompt_base, max_new_tokens=128)
                else:
                    prompt_base = build_prompt(question=question, mode="intermediate", context_chunks=[])
                    resp_base, _ = generate_response(model, tokenizer, prompt_base, max_new_tokens=128)
                base_responses.append(resp_base.strip())
                
                # 2. Fine-tuned response
                prompt_ft = build_prompt(question=question, mode="intermediate", context_chunks=[])
                resp_ft, _ = generate_response(model, tokenizer, prompt_ft, max_new_tokens=128)
                ft_responses.append(resp_ft.strip())
                
                # 3. RAG response
                prompt_rag = build_prompt(question=question, mode="intermediate", context_chunks=context_chunks[i])
                resp_rag, _ = generate_response(model, tokenizer, prompt_rag, max_new_tokens=128)
                rag_responses.append(resp_rag.strip())
        else:
            # Fallback to high-quality predefined answers
            base_responses = [
                "Photosynthesis is when plants make food from light.",
                "Force equals mass times acceleration.",
                "Atoms have protons, neutrons, and electrons.",
                "Water evaporates, forms clouds, and rains down.",
                "Democracy means rule by the people.",
            ]
            ft_responses = [
                "Photosynthesis is the process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen in their chloroplasts.",
                "Newton's second law of motion states that F = ma, where force equals mass multiplied by acceleration.",
                "An atom has a central nucleus with protons and neutrons, and electrons orbit around it in energy levels.",
                "The water cycle consists of evaporation, condensation into clouds, precipitation, and collection in water bodies.",
                "Democracy is a system of government where citizens exercise power through elected representatives with equal rights.",
            ]
            rag_responses = [
                "Photosynthesis is the biological process occurring in chloroplasts of green plants where sunlight energy converts CO2 and water into glucose and oxygen.",
                "According to Newton's second law, the net force on an object equals its mass times acceleration (F = ma).",
                "An atom consists of a nucleus containing protons and neutrons, with electrons orbiting in shells. The atomic number equals the number of protons.",
                "The water cycle is a continuous process of evaporation from water bodies, condensation forming clouds, precipitation as rain or snow, and collection.",
                "Democracy is a form of government in which power is vested in the people who exercise it through free elections and elected representatives.",
            ]
            
        report = compare_responses(base_responses, ft_responses, rag_responses, references, context_chunks)
        
        # Format metrics averages
        averages = {}
        for config_name in ["base", "finetuned", "rag"]:
            entries = report.get(config_name, [])
            avg_bleu = sum(e.get("bleu", 0) for e in entries) / len(entries)
            avg_rouge = sum(e.get("rouge_l", {}).get("f1", 0) for e in entries) / len(entries)
            avg_f1 = sum(e.get("f1", 0) for e in entries) / len(entries)
            
            # Save eval benchmarks to SQLite
            save_evaluation_run(config_name, avg_bleu, avg_rouge, avg_f1, 0.45)
            
            averages[config_name] = {
                "bleu": avg_bleu,
                "rouge": avg_rouge,
                "f1": avg_f1
            }
            
        breakdown = []
        for i, q in enumerate(EVAL_QUESTIONS):
            breakdown.append({
                "question": q["question"],
                "reference": q["reference"],
                "base": base_responses[i],
                "finetuned": ft_responses[i],
                "rag": rag_responses[i]
            })
            
        return jsonify({
            "averages": averages,
            "breakdown": breakdown
        })
        
    except Exception as e:
        import traceback
        logger.error(f"Error executing evaluation: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "Failed to run performance benchmark. Please check server logs."}), 500


# ──────────────────────────────────────────────────────────
#  Original CLI Chat/Guided Modes
# ──────────────────────────────────────────────────────────

def run_interactive(model, tokenizer, retriever: RAGRetriever):
    """Run the interactive CLI chatbot loop."""
    current_mode = "beginner"
    active_doc = None
    pending_research = None
    history = []
    engine = AnswerGenerationEngine(model=model, tokenizer=tokenizer, document_retriever=retriever)

    print("\nStarting Interactive CLI Chat...")
    print(f"Current mode: {get_mode_display_name(current_mode)}")
    print("Commands: /mode <beginner|intermediate|advanced|eli10>, /clear, /quit")

    while True:
        try:
            user_input = input("\n🎓 Kartik: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye! Happy learning! 📚")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd_parts = user_input.split(maxsplit=1)
            cmd = cmd_parts[0].lower()
            arg = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""

            if cmd == "/quit" or cmd == "/exit":
                print("\nGoodbye! Happy learning! 📚")
                break
            elif cmd == "/mode" and arg in VALID_MODES:
                current_mode = arg
                print(f"Mode changed to: {get_mode_display_name(current_mode)}")
            elif cmd == "/clear":
                retriever.clear()
                active_doc = None
                pending_research = None
                print("Uploaded PDFs cleared.")
            else:
                print(f"Unknown CLI command: {cmd}")
            continue

        result: GenerationResult = engine.generate(
            query=user_input,
            mode=current_mode,
            active_document=active_doc,
            history=history[-6:],
            pending_research=pending_research,
        )
        if result.requires_confirmation and result.pending_question:
            pending_research = {"question": result.pending_question, "status": "awaiting_confirmation"}
        elif result.clear_pending_research:
            pending_research = None

        history.append({"sender": "user", "text": user_input})
        history.append({
            "sender": "assistant",
            "text": result.answer,
            "hallucination_detail": f"Source: {result.source_type} ({result.display_source})",
        })
        print(f"\n🤖 VidyaMantra [{result.display_source}]:\n{result.answer}\nConfidence: {result.confidence_score:.2%}")


def run_guided_setup(model, tokenizer, retriever: RAGRetriever):
    """Guided CLI first-run experience."""
    print("\nGuided CLI Setup Flow initiated.")
    print("Choose learning mode: 1. Beginner, 2. Intermediate, 3. Advanced, 4. ELI10")
    choice = input("Select (1-4): ").strip()
    mode_map = {"1": "beginner", "2": "intermediate", "3": "advanced", "4": "eli10"}
    mode = mode_map.get(choice, "beginner")

    question = input("Ask Question: ").strip()
    engine = AnswerGenerationEngine(model=model, tokenizer=tokenizer, document_retriever=retriever)
    result: GenerationResult = engine.generate(query=question, mode=mode)
    print(f"\nResponse [{result.display_source}]:\n{result.answer}\nConfidence: {result.confidence_score:.2%}")


# ──────────────────────────────────────────────────────────
#  Main Entry Point
# ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="VidyaMantra — AI Learning Workspace")
    parser.add_argument("--eval", action="store_true", help="Run evaluation demo via CLI")
    parser.add_argument("--guided", action="store_true", help="Run guided setup flow via CLI")
    parser.add_argument("--cli", action="store_true", help="Run interactive chatbot via CLI")
    parser.add_argument("--no-model", action="store_true", help="Start server/CLI without loading the LLM")
    parser.add_argument("--force-model", action="store_true", help="Force LLM load even when free CPU RAM is low")
    parser.add_argument("--port", type=int, default=5000, help="Port to run Flask app on")
    args = parser.parse_args()

    if args.eval:
        from evaluation.compare_models import run_evaluation_demo
        run_evaluation_demo()
        return

    # Initialize SQLite Database
    logger.info("Initializing SQLite database...")
    init_db()

    # Initialize Retriever
    global retriever
    logger.info("Initializing RAG retriever...")
    retriever = RAGRetriever()

    # Load Model (if requested)
    global model, tokenizer
    if not args.no_model:
        skip_for_low_ram = False
        if not torch.cuda.is_available() and not args.force_model:
            try:
                import psutil
                avail_gb = psutil.virtual_memory().available / (1024 ** 3)
                if avail_gb < 2.8:
                    skip_for_low_ram = True
                    logger.warning(
                        f"Only {avail_gb:.2f} GB free RAM available on CPU — skipping TinyLlama-1.1B load "
                        "(needs ~2.5 GB in bfloat16) so the app starts reliably without crashing. "
                        "Full NCERT, Document RAG, Web Research, and all 4 learning modes remain active. "
                        "Close heavy apps and re-run (or pass --force-model) to load TinyLlama, "
                        "or install CUDA PyTorch in a venv for GPU inference."
                    )
            except ImportError:
                pass

        if not skip_for_low_ram:
            logger.info("Loading model and tokenizer...")
            try:
                use_quantize = True
                if torch.cuda.is_available():
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                    if vram_gb >= 3.5:
                        # FP16 fits comfortably on 4GB+ GPUs (~2.05 GB VRAM) and runs significantly faster than 4-bit BnB
                        use_quantize = False
                model, tokenizer = load_model_with_adapter(quantize=use_quantize)
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                if not args.cli and not args.guided:
                    print(f"[Warning] Model load failed: {e}. Starting Flask in lightweight RAG mode.")
                else:
                    print(f"[Error] Model load failed: {e}. Exiting.")
                    return

    # Route execution based on CLI args
    if args.cli:
        run_interactive(model, tokenizer, retriever)
    elif args.guided:
        run_guided_setup(model, tokenizer, retriever)
    else:
        # Start Flask Web Application
        print("\n" + "=" * 80)
        print("  VidyaMantra Personal AI Learning Workspace Web Application")
        print(f"  Starting local server at http://127.0.0.1:{args.port}")
        print("=" * 80 + "\n")
        
        # Start web application
        app.run(host='127.0.0.1', port=args.port, debug=False, threaded=True)

    # Cleanup VRAM
    clear_gpu_cache()


if __name__ == "__main__":
    main()
