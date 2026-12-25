"""
=============================================================
VidyaMantra — rag/ncert_engine.py
=============================================================
NCERT Knowledge Retrieval Engine for Classes 6 to 12.
Ingests KadamParth/Ncert_dataset with balanced coverage across
all 7 classes (6, 7, 8, 9, 10, 11, 12) and all academic subjects.
Provides semantic retrieval, metadata filtering, relevance ranking,
and grounded citation synthesis.
=============================================================
"""

from __future__ import annotations
import os
import json
import re
from pathlib import Path
from dataclasses import dataclass, field
import numpy as np

from utils.helpers import logger, DATA_DIR, ensure_dir
from rag.embedder import get_embedder, EmbeddingModel

NCERT_INDEX_DIR = DATA_DIR / "ncert_index"


@dataclass
class NCERTRecord:
    """Represents a retrieved NCERT academic record with full curriculum metadata."""
    record_id: str
    grade: int
    class_label: str
    subject: str
    topic: str
    question: str
    answer: str
    explanation: str
    score: float
    difficulty: str = "Medium"
    student_level: str = "Intermediate"
    citation: str = ""

    def __post_init__(self):
        if not self.citation:
            self.citation = f"NCERT Class {self.grade} {self.subject} — Topic: {self.topic}"

    def get_context_text(self) -> str:
        """Format as clean instructional reference text without internal dataset tags."""
        parts = []
        if self.topic:
            parts.append(f"Subject: {self.subject} ({self.class_label})")
            parts.append(f"Topic: {self.topic}")
        if self.explanation:
            parts.append(self.explanation)
        if self.answer and self.answer.strip() and self.answer.strip() not in (self.explanation or ""):
            parts.append(f"Key Fact: {self.answer}")
        return "\n".join(parts)


class NCERTKnowledgeEngine:
    """
    Dedicated semantic search & metadata retrieval engine for the NCERT curriculum.
    Guarantees coverage of Classes 6, 7, 8, 9, 10, 11, and 12.
    """

    def __init__(self, index_dir: Path | str = NCERT_INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.embedder: EmbeddingModel = get_embedder()
        self.index = None
        self.records: list[dict] = []
        self._load_or_initialize()

    def _load_or_initialize(self):
        """Load index from disk if present."""
        index_file = self.index_dir / "index.faiss"
        meta_file = self.index_dir / "metadata.json"

        if index_file.exists() and meta_file.exists():
            try:
                import faiss
                self.index = faiss.read_index(str(index_file))
                with open(meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.records = data.get("records", [])
                logger.info(
                    f"Loaded NCERT knowledge index with {len(self.records)} records across "
                    f"{len(self.get_covered_grades())} grades from {self.index_dir}"
                )
            except Exception as e:
                logger.error(f"Failed to load NCERT index from disk: {e}")
                self.index = None
                self.records = []

    def is_indexed(self) -> bool:
        return self.index is not None and self.index.ntotal > 0 and len(self.records) > 0

    def get_covered_grades(self) -> list[int]:
        if not self.records:
            return []
        return sorted(list(set(r["grade"] for r in self.records if "grade" in r)))

    def get_covered_subjects(self) -> list[str]:
        if not self.records:
            return []
        return sorted(list(set(r["subject"] for r in self.records if "subject" in r)))

    def get_coverage_stats(self) -> dict:
        """Return detailed statistics of the indexed NCERT corpus."""
        if not self.is_indexed():
            return {
                "status": "not_indexed",
                "total_records": 0,
                "classes_covered": [],
                "subjects_covered": [],
                "grade_breakdown": {},
            }

        from collections import Counter
        grade_counts = Counter(r["grade"] for r in self.records)
        subject_counts = Counter(r["subject"] for r in self.records)

        return {
            "status": "ready",
            "total_records": len(self.records),
            "classes_covered": sorted(list(grade_counts.keys())),
            "all_seven_classes_present": all(g in grade_counts for g in [6, 7, 8, 9, 10, 11, 12]),
            "grade_breakdown": dict(sorted(grade_counts.items())),
            "subjects_covered": sorted(list(subject_counts.keys())),
            "subject_breakdown": dict(subject_counts.most_common(15)),
        }

    def build_index_from_hf(
        self,
        dataset_name: str = "KadamParth/Ncert_dataset",
        sample_per_grade: int = 700,
        force_rebuild: bool = False,
    ) -> dict:
        """
        Build and persist the NCERT index from KadamParth/Ncert_dataset.
        Selects a balanced stratified sample across all 7 grades (6–12) and key subjects.
        """
        if self.is_indexed() and not force_rebuild:
            logger.info("NCERT index already exists. Skipping rebuild.")
            return self.get_coverage_stats()

        logger.info(f"Building NCERT knowledge index from {dataset_name} (target ~{sample_per_grade}/grade)...")
        from datasets import load_dataset
        import faiss

        ds = load_dataset(dataset_name, split="train")

        # Stratified sampling across all 7 grades
        sampled_rows = []
        target_grades = [6, 7, 8, 9, 10, 11, 12]

        # Group by grade
        grade_groups: dict[int, list[dict]] = {g: [] for g in target_grades}
        for row in ds:
            g = row.get("grade")
            if g in grade_groups:
                grade_groups[g].append(row)

        for g in target_grades:
            rows_for_grade = grade_groups[g]
            if not rows_for_grade:
                logger.warning(f"No records found for Grade {g} in dataset!")
                continue

            # Ensure subject diversity within the grade
            np.random.seed(42)
            if len(rows_for_grade) > sample_per_grade:
                # Stratify across subjects
                subj_map: dict[str, list[dict]] = {}
                for r in rows_for_grade:
                    s = r.get("subject", "General")
                    subj_map.setdefault(s, []).append(r)

                grade_samples = []
                per_subj = max(1, sample_per_grade // max(1, len(subj_map)))
                for s, s_rows in subj_map.items():
                    if len(s_rows) <= per_subj:
                        grade_samples.extend(s_rows)
                    else:
                        chosen_indices = np.random.choice(len(s_rows), per_subj, replace=False)
                        grade_samples.extend([s_rows[i] for i in chosen_indices])

                # Fill any shortfall up to sample_per_grade
                if len(grade_samples) < sample_per_grade:
                    remaining = [r for r in rows_for_grade if r not in grade_samples]
                    shortfall = sample_per_grade - len(grade_samples)
                    if remaining:
                        fill_indices = np.random.choice(len(remaining), min(shortfall, len(remaining)), replace=False)
                        grade_samples.extend([remaining[i] for i in fill_indices])
                sampled_rows.extend(grade_samples)
            else:
                sampled_rows.extend(rows_for_grade)

        logger.info(f"Selected {len(sampled_rows)} balanced records across grades 6–12.")

        # Build embedding texts and structured metadata
        texts_to_embed = []
        structured_records = []

        for idx, row in enumerate(sampled_rows):
            grade_num = int(row.get("grade", 0))
            subj = str(row.get("subject", "Science")).strip()
            topic = str(row.get("Topic", "General Topic")).strip()
            q = str(row.get("Question", "")).strip()
            ans = str(row.get("Answer", "")).strip()
            exp = str(row.get("Explanation", "")).strip()

            # Rich representation for semantic matching
            embed_text = f"Class {grade_num} {subj} - {topic}: {q} {exp} {ans}"
            texts_to_embed.append(embed_text)

            rec_dict = {
                "record_id": f"ncert_g{grade_num}_{idx}",
                "grade": grade_num,
                "class_label": f"Class {grade_num}",
                "subject": subj,
                "topic": topic,
                "question": q,
                "answer": ans,
                "explanation": exp,
                "difficulty": str(row.get("Difficulty", "Medium")),
                "student_level": str(row.get("StudentLevel", "Intermediate")),
                "citation": f"NCERT Class {grade_num} {subj} — Topic: {topic}",
            }
            structured_records.append(rec_dict)

        # Generate embeddings in batches
        logger.info(f"Generating dense embeddings for {len(texts_to_embed)} NCERT records...")
        embeddings = self.embedder.embed_texts(texts_to_embed, batch_size=64)

        # Build FAISS Flat Inner Product index
        dim = embeddings.shape[1]
        faiss_idx = faiss.IndexFlatIP(dim)
        faiss_idx.add(embeddings.astype(np.float32))

        # Save to disk
        ensure_dir(self.index_dir)
        faiss.write_index(faiss_idx, str(self.index_dir / "index.faiss"))
        with open(self.index_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({"records": structured_records, "dimension": dim}, f, ensure_ascii=False, indent=2)

        self.index = faiss_idx
        self.records = structured_records
        logger.info(f"Successfully built and persisted NCERT index with {len(self.records)} records.")
        return self.get_coverage_stats()

    def search(
        self,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.30,
        grade_filter: int | None = None,
        subject_filter: str | None = None,
    ) -> list[NCERTRecord]:
        """
        Search NCERT knowledge corpus for query.
        Applies relevance thresholding ($0.30$) and optional grade/subject filters.
        """
        if not self.is_indexed():
            logger.warning("NCERT knowledge index is empty. Attempting auto-build...")
            try:
                self.build_index_from_hf()
            except Exception as e:
                logger.error(f"Auto-build of NCERT index failed: {e}")
                return []

        # Automatic detection of grade or subject in query if not explicitly passed
        if grade_filter is None:
            grade_match = re.search(r"\b(?:class|grade|std)\s*([6-9]|1[0-2])\b", query, re.IGNORECASE)
            if grade_match:
                grade_filter = int(grade_match.group(1))

        # Academic subject auto-detection when subject_filter is not provided
        inferred_subject_categories = []
        q_lower = query.lower()
        if re.search(r"\b(dandi|march|satyagraha|jallianwala|massacre|revolution|freedom|independence|movement|british|colonial|constitution|parliament|mughal|harappa|dynasty|empire|treaty|swadeshi|khilafat|gandhi|nehru)\b", q_lower):
            inferred_subject_categories = ["history", "social studies", "political science", "civics", "socialogy"]
        elif re.search(r"\b(newton|gravity|gravitation|motion|force|acceleration|velocity|momentum|inertia|optics|light|sound|electric|circuit|ohm|work|energy|power)\b", q_lower):
            inferred_subject_categories = ["physics", "science"]
        elif re.search(r"\b(photosynthesis|cell|respiration|digestive|plant|leaf|chlorophyll|enzyme|organism|heart|blood|lungs|ecosystem|biology|genetics)\b", q_lower):
            inferred_subject_categories = ["biology", "science"]
        elif re.search(r"\b(acid|base|salt|ph\b|reaction|compound|element|periodic|atom|molecule|bonding|valency|neutralisation|sieve|sieving|separation of mixture|mixtures?)\b", q_lower):
            inferred_subject_categories = ["chemistry", "science"]
        elif re.search(r"\b(equation|quadratic|linear|polynomial|calculus|derivative|integral|geometry|triangle|circle|trigonometry|probability|matrix)\b", q_lower):
            inferred_subject_categories = ["mathematics", "math"]

        # Extract focal entities from query for topic relevance validation
        focal_tokens = [t for t in re.findall(r"\b[a-zA-Z0-9_-]{4,}\b", q_lower) if t not in {
            "explain", "what", "which", "where", "when", "about", "describe", "tell", "show", "give", "please", "concept", "define"
        }]

        query_emb = self.embedder.embed_query(query)
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        query_emb = query_emb.astype(np.float32)

        # Retrieve extra candidates for subject-aligned ranking
        search_k = min(self.index.ntotal, max(top_k * 10, 40))
        scores, indices = self.index.search(query_emb, search_k)

        candidates: list[tuple[float, float, dict]] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.records):
                continue

            r = self.records[idx]
            if grade_filter is not None and r.get("grade") != grade_filter:
                continue
            if subject_filter is not None and subject_filter.lower() not in r.get("subject", "").lower():
                continue

            r_subj = r.get("subject", "").lower()
            r_topic = r.get("topic", "").lower()
            r_text = f"{r_topic} {r.get('question', '')} {r.get('explanation', '')} {r.get('answer', '')}".lower()
            adjusted_score = float(raw_score)

            # Apply subject alignment boost/penalty
            if inferred_subject_categories:
                if any(cat in r_subj for cat in inferred_subject_categories):
                    if "history" in inferred_subject_categories and r_subj in ["history", "social studies", "political science"]:
                        adjusted_score += 0.20
                    else:
                        adjusted_score += 0.08
                else:
                    if "history" in inferred_subject_categories and "science" in r_subj:
                        adjusted_score -= 0.35
                    else:
                        adjusted_score -= 0.15

            # Topic Relevance Validation:
            # If the query has specific focal entities (e.g., 'dandi'),
            # the record text MUST contain at least one focal token or have very high raw semantic similarity
            if focal_tokens:
                has_focal_overlap = any(ft in r_text for ft in focal_tokens)
                if not has_focal_overlap:
                    # Penalize records that share zero keywords with the specific question
                    adjusted_score -= 0.20

            if adjusted_score >= score_threshold:
                candidates.append((adjusted_score, float(raw_score), r))

        candidates.sort(key=lambda x: x[0], reverse=True)

        results: list[NCERTRecord] = []
        for adjusted_score, raw_score, r in candidates[:top_k]:
            rec = NCERTRecord(
                record_id=r["record_id"],
                grade=r["grade"],
                class_label=r["class_label"],
                subject=r["subject"],
                topic=r["topic"],
                question=r["question"],
                answer=r["answer"],
                explanation=r["explanation"],
                score=round(adjusted_score, 4),
                difficulty=r.get("difficulty", "Medium"),
                student_level=r.get("student_level", "Intermediate"),
                citation=r.get("citation", ""),
            )
            results.append(rec)

        top_sc = f"{results[0].score:.4f}" if results else "0.0000"
        logger.info(
            f"NCERT search for '{query[:45]}...' returned {len(results)} records "
            f"(threshold={score_threshold}, top score={top_sc})"
        )
        return results


# Module-level singleton accessor
_ncert_engine_instance: NCERTKnowledgeEngine | None = None


def get_ncert_engine() -> NCERTKnowledgeEngine:
    """Singleton getter for NCERTKnowledgeEngine."""
    global _ncert_engine_instance
    if _ncert_engine_instance is None:
        _ncert_engine_instance = NCERTKnowledgeEngine()
    return _ncert_engine_instance
