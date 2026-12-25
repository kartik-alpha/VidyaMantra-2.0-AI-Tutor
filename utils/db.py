"""
=============================================================
VidyaMantra — utils/db.py
=============================================================
SQLite Database helper for storing chat history, uploaded
documents metadata, conversation sessions, and evaluation
performance benchmarks.
=============================================================
"""
import sqlite3
import os
from pathlib import Path
from datetime import datetime
from utils.helpers import logger, DATA_DIR, ensure_dir

DB_PATH = DATA_DIR / "vidyamantra.db"

def get_db_connection():
    """Create a database connection and return it."""
    ensure_dir(DATA_DIR)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize SQLite database schema if tables do not exist."""
    logger.info(f"Initializing SQLite database at: {DB_PATH}")
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Documents Metadata Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT UNIQUE NOT NULL,
        filepath TEXT NOT NULL,
        chunk_count INTEGER NOT NULL,
        upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 2. Conversations Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        mode TEXT NOT NULL,
        created_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)

    # 3. Chat History / Messages Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id TEXT NOT NULL,
        sender TEXT NOT NULL, -- 'user' or 'assistant'
        text TEXT NOT NULL,
        confidence REAL,
        context_used INTEGER DEFAULT 0,
        hallucination_risk TEXT,
        hallucination_detail TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
    )
    """)

    # 4. Evaluation History Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS evaluation_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        model_config TEXT NOT NULL,
        bleu REAL NOT NULL,
        rouge REAL NOT NULL,
        f1 REAL NOT NULL,
        latency REAL NOT NULL
    )
    """)

    # 5. User Profile Table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_profile (
        id INTEGER PRIMARY KEY DEFAULT 1,
        display_name TEXT DEFAULT 'Kartik',
        avatar TEXT DEFAULT '🎓',
        learning_goal TEXT DEFAULT 'Master academic concepts',
        preferred_mode TEXT DEFAULT 'beginner',
        theme_color TEXT DEFAULT '#6366f1',
        settings_json TEXT DEFAULT '{}'
    )
    """)

    # 6. Detailed Inference Logs Table (Phase 6 Reproducibility)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS inference_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        conversation_id TEXT,
        user_query TEXT NOT NULL,
        model_name TEXT NOT NULL,
        adapter_status TEXT NOT NULL,
        temperature REAL NOT NULL,
        top_k INTEGER,
        top_p REAL,
        repetition_penalty REAL,
        do_sample INTEGER,
        random_seed INTEGER,
        response_text TEXT,
        confidence REAL,
        context_used INTEGER DEFAULT 0,
        retrieved_chunk_count INTEGER DEFAULT 0,
        hallucination_risk TEXT,
        latency_seconds REAL
    )
    """)

    # Migrations for existing messages table (backward compatibility)
    try:
        cursor.execute("PRAGMA table_info(messages)")
        existing_cols = [r[1] for r in cursor.fetchall()]
        if "temperature" not in existing_cols:
            cursor.execute("ALTER TABLE messages ADD COLUMN temperature REAL DEFAULT 0.7")
        if "random_seed" not in existing_cols:
            cursor.execute("ALTER TABLE messages ADD COLUMN random_seed INTEGER")
        if "model_name" not in existing_cols:
            cursor.execute("ALTER TABLE messages ADD COLUMN model_name TEXT")

        # Documents table migrations
        cursor.execute("PRAGMA table_info(documents)")
        existing_doc_cols = [r[1] for r in cursor.fetchall()]
        if "doc_type" not in existing_doc_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN doc_type TEXT DEFAULT 'pdf'")
        if "doc_status" not in existing_doc_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN doc_status TEXT DEFAULT 'indexed'")
        if "page_count" not in existing_doc_cols:
            cursor.execute("ALTER TABLE documents ADD COLUMN page_count INTEGER DEFAULT 1")

        # Conversations table migrations
        cursor.execute("PRAGMA table_info(conversations)")
        existing_conv_cols = [r[1] for r in cursor.fetchall()]
        if "active_document" not in existing_conv_cols:
            cursor.execute("ALTER TABLE conversations ADD COLUMN active_document TEXT")
        if "pending_research_json" not in existing_conv_cols:
            cursor.execute("ALTER TABLE conversations ADD COLUMN pending_research_json TEXT")
        if "updated_time" not in existing_conv_cols:
            cursor.execute("ALTER TABLE conversations ADD COLUMN updated_time TIMESTAMP")

        # Inference logs table migrations
        cursor.execute("PRAGMA table_info(inference_logs)")
        existing_log_cols = [r[1] for r in cursor.fetchall()]
        if "source_type" not in existing_log_cols:
            cursor.execute("ALTER TABLE inference_logs ADD COLUMN source_type TEXT DEFAULT 'NCERT'")
        if "citations" not in existing_log_cols:
            cursor.execute("ALTER TABLE inference_logs ADD COLUMN citations TEXT DEFAULT '[]'")
    except Exception as e:
        logger.warning(f"Database migration notice: {e}")

    # Insert default profile row if not exists
    cursor.execute("""
    INSERT OR IGNORE INTO user_profile (id, display_name, avatar, learning_goal, preferred_mode, theme_color, settings_json)
    VALUES (1, 'Kartik', '🎓', 'Master academic concepts', 'beginner', '#6366f1', '{}')
    """)

    conn.commit()
    conn.close()
    logger.info("SQLite database tables initialized successfully.")

# --- Document helper functions ---
def register_document(
    filename: str,
    filepath: str,
    chunk_count: int,
    doc_type: str = "pdf",
    doc_status: str = "indexed",
    page_count: int = 1,
):
    """Save or update document metadata cleanly without destroying unrelated state."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """INSERT INTO documents (filename, filepath, chunk_count, doc_type, doc_status, page_count)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(filename) DO UPDATE SET
                   filepath=excluded.filepath,
                   chunk_count=excluded.chunk_count,
                   doc_type=excluded.doc_type,
                   doc_status=excluded.doc_status,
                   page_count=excluded.page_count,
                   upload_time=CURRENT_TIMESTAMP""",
            (filename, filepath, chunk_count, doc_type, doc_status, page_count)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Error registering document: {e}")
    finally:
        conn.close()

def get_all_documents():
    """Retrieve all uploaded documents metadata."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM documents ORDER BY upload_time DESC")
    rows = cursor.fetchall()
    docs = [dict(row) for row in rows]
    conn.close()
    return docs

def delete_document_metadata(filename: str) -> int:
    """Remove a single document row from metadata and detach it from all conversations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM documents WHERE filename = ?", (filename,))
        deleted = cursor.rowcount
        cursor.execute("UPDATE conversations SET active_document = NULL WHERE active_document = ?", (filename,))
        conn.commit()
        return deleted
    except Exception as e:
        logger.error(f"Error deleting document metadata for '{filename}': {e}")
        raise
    finally:
        conn.close()

def remove_all_documents_metadata():
    """Remove all document listings from metadata."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM documents")
    cursor.execute("UPDATE conversations SET active_document = NULL")
    conn.commit()
    conn.close()

# --- Conversation & Chat history helpers ---
_UNSET = object()

def create_conversation(conv_id: str, mode: str):
    """Ensure a conversation session exists and update its mode without deleting message history."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """INSERT INTO conversations (id, mode, updated_time) VALUES (?, ?, CURRENT_TIMESTAMP)
               ON CONFLICT(id) DO UPDATE SET mode=excluded.mode, updated_time=CURRENT_TIMESTAMP""",
            (conv_id, mode)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Error creating/updating conversation: {e}")
    finally:
        conn.close()

def get_conversation_state(conv_id: str) -> dict:
    """Retrieve persisted conversation state (mode, active_document, pending_research)."""
    import json
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT id, mode, active_document, pending_research_json FROM conversations WHERE id = ?", (conv_id,))
        row = cursor.fetchone()
        if not row:
            return {"id": conv_id, "mode": "beginner", "active_document": None, "pending_research": None, "exists": False}
        pending = None
        raw_pending = row["pending_research_json"]
        if raw_pending:
            try:
                pending = json.loads(raw_pending)
            except Exception:
                pending = None
        return {
            "id": row["id"],
            "mode": row["mode"] or "beginner",
            "active_document": row["active_document"],
            "pending_research": pending,
            "exists": True,
        }
    finally:
        conn.close()

def update_conversation_state(
    conv_id: str,
    mode: str | None = _UNSET,
    active_document: str | None = _UNSET,
    pending_research: dict | None = _UNSET,
):
    """Persist per-conversation mode, active_document, and pending_research in SQLite."""
    import json
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT OR IGNORE INTO conversations (id, mode, updated_time) VALUES (?, 'beginner', CURRENT_TIMESTAMP)",
            (conv_id,)
        )
        updates = ["updated_time = CURRENT_TIMESTAMP"]
        params = []
        if mode is not _UNSET and mode is not None:
            updates.append("mode = ?")
            params.append(mode)
        if active_document is not _UNSET:
            updates.append("active_document = ?")
            params.append(active_document)
        if pending_research is not _UNSET:
            updates.append("pending_research_json = ?")
            params.append(json.dumps(pending_research) if pending_research is not None else None)
        params.append(conv_id)
        cursor.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", tuple(params))
        conn.commit()
    except Exception as e:
        logger.error(f"Error updating conversation state: {e}")
    finally:
        conn.close()

def save_message(conv_id: str, sender: str, text: str, confidence: float = None,
                 context_used: bool = False, hallucination_risk: str = None,
                 hallucination_detail: str = None, temperature: float = 0.7,
                 random_seed: int = None, model_name: str = None):
    """Save chat message to history database with generation parameters."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # Ensure conversation exists
        cursor.execute("INSERT OR IGNORE INTO conversations (id, mode) VALUES (?, 'beginner')", (conv_id,))
        
        cursor.execute(
            """INSERT INTO messages 
               (conversation_id, sender, text, confidence, context_used, hallucination_risk, hallucination_detail, temperature, random_seed, model_name) 
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (conv_id, sender, text, confidence, 1 if context_used else 0, hallucination_risk, hallucination_detail, temperature, random_seed, model_name)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Error saving message: {e}")
    finally:
        conn.close()

def log_inference(
    conversation_id: str | None,
    user_query: str,
    model_name: str,
    adapter_status: str,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    repetition_penalty: float,
    do_sample: bool,
    random_seed: int | None,
    response_text: str,
    confidence: float,
    context_used: bool,
    retrieved_chunk_count: int,
    hallucination_risk: str,
    latency_seconds: float,
    source_type: str = "NCERT",
    citations: list[str] | str | None = None,
) -> int | None:
    """Log complete inference configuration and generation result for reproducibility (Phase 6)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    log_id = None
    try:
        import json
        cit_str = json.dumps(citations) if isinstance(citations, list) else str(citations or "[]")
        cursor.execute(
            """INSERT INTO inference_logs (
                conversation_id, user_query, model_name, adapter_status,
                temperature, top_k, top_p, repetition_penalty, do_sample,
                random_seed, response_text, confidence, context_used,
                retrieved_chunk_count, hallucination_risk, latency_seconds,
                source_type, citations
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                conversation_id, user_query, model_name, adapter_status,
                float(temperature), int(top_k) if top_k is not None else None,
                float(top_p) if top_p is not None else None,
                float(repetition_penalty), 1 if do_sample else 0,
                int(random_seed) if random_seed is not None else None,
                response_text, float(confidence) if confidence is not None else None,
                1 if context_used else 0, int(retrieved_chunk_count),
                hallucination_risk, float(latency_seconds),
                source_type, cit_str
            )
        )
        conn.commit()
        log_id = cursor.lastrowid
    except Exception as e:
        logger.error(f"Error recording inference log: {e}")
    finally:
        conn.close()
    return log_id

def get_inference_logs(limit: int = 50) -> list[dict]:
    """Retrieve recent inference logs ordered by timestamp descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM inference_logs ORDER BY timestamp DESC LIMIT ?",
        (limit,)
    )
    rows = cursor.fetchall()
    logs = [dict(row) for row in rows]
    conn.close()
    return logs

def get_chat_history(conv_id: str):
    """Retrieve all messages for a specific session."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
        (conv_id,)
    )
    rows = cursor.fetchall()
    history = [dict(row) for row in rows]
    conn.close()
    return history

# --- Evaluation results persistence ---
def save_evaluation_run(model_config: str, bleu: float, rouge: float, f1: float, latency: float):
    """Store benchmark metrics results."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """INSERT INTO evaluation_history (model_config, bleu, rouge, f1, latency) 
               VALUES (?, ?, ?, ?, ?)""",
            (model_config, bleu, rouge, f1, latency)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Error saving evaluation: {e}")
    finally:
        conn.close()


# --- User Profile helper functions ---
def get_user_profile():
    """Retrieve the user profile, initializing it with default values if not exists."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM user_profile WHERE id = 1")
    row = cursor.fetchone()
    if row is None:
        try:
            cursor.execute(
                """INSERT OR IGNORE INTO user_profile (id, display_name, avatar, learning_goal, preferred_mode, theme_color, settings_json)
                   VALUES (1, 'Kartik', '🎓', 'Master academic concepts', 'beginner', '#6366f1', '{}')"""
            )
            conn.commit()
            cursor.execute("SELECT * FROM user_profile WHERE id = 1")
            row = cursor.fetchone()
        except Exception as e:
            logger.error(f"Error creating default user profile: {e}")
    
    profile = dict(row) if row else {
        "id": 1,
        "display_name": "Kartik",
        "avatar": "🎓",
        "learning_goal": "Master academic concepts",
        "preferred_mode": "beginner",
        "theme_color": "#6366f1",
        "settings_json": "{}"
    }
    conn.close()
    return profile

def update_user_profile(display_name: str, avatar: str, learning_goal: str, preferred_mode: str, theme_color: str, settings_json: str):
    """Update user profile settings in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """INSERT OR REPLACE INTO user_profile (id, display_name, avatar, learning_goal, preferred_mode, theme_color, settings_json)
               VALUES (1, ?, ?, ?, ?, ?, ?)""",
            (display_name, avatar, learning_goal, preferred_mode, theme_color, settings_json)
        )
        conn.commit()
        logger.info("User profile updated successfully in SQLite.")
    except Exception as e:
        logger.error(f"Error updating user profile: {e}")
    finally:
        conn.close()
