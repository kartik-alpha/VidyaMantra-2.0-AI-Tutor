"""
=============================================================
VidyaMantra — tests/test_full_system_regression.py
=============================================================
Comprehensive 11-Scenario End-to-End Regression Test Suite
Validates the complete VidyaMantra 2.0 system against all
architectural requirements:
  Scenario 1:  NCERT Dandi March (Class 8 History/Social Studies, Gandhi, Salt Tax)
  Scenario 2:  NCERT Newton's Laws (Class 9 Science/Physics, F=ma, Inertia)
  Scenario 3:  NCERT Jallianwala Bagh (Class 8 Social Studies, General Dyer, Amritsar)
  Scenario 4:  NCERT Indian Constitution (Class 11 Political Science/Civics)
  Scenario 5:  NCERT French Revolution (Class 9 Social Studies, 1789, Upheaval)
  Scenario 6:  NCERT Photosynthesis (Class 6/10 Science/Biology, Chloroplasts)
  Scenario 7:  Active Document Grounding (Fake Currency Synopsis)
  Scenario 8:  Unsupported Document Query (Honest Abstention)
  Scenario 9:  All 4 Learning Modes (Beginner, Intermediate, Advanced, ELI10)
  Scenario 10: Multi-Turn Follow-Up Coreference & Contextualization
  Scenario 11: Real-Time Current Affairs & Officeholder Web Search
=============================================================
"""

import sys
import os
import unittest
from pathlib import Path

# Ensure UTF-8 console output
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Setup import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.answer_generator import AnswerGenerationEngine, GenerationResult
from rag.retriever import RAGRetriever
from rag.ncert_engine import get_ncert_engine
from core.source_router import get_source_router, SourceType


class TestVidyaMantraFullRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 70)
        print("  VIDYAMANTRA 2.0 — FULL SYSTEM REGRESSION SUITE")
        print("=" * 70)
        cls.retriever = RAGRetriever()
        cls.engine = AnswerGenerationEngine(document_retriever=cls.retriever)
        cls.active_doc = "Project_Synopsis__Fake_Currency_Detection_System_1.pdf"

    # -------------------------------------------------------------
    # Scenario 1: Dandi March
    # -------------------------------------------------------------
    def test_01_dandi_march(self):
        print("\n[Scenario 1] Testing NCERT Dandi March Retrieval & Grounding...")
        res: GenerationResult = self.engine.generate("Explain the Dandi March.", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        self.assertFalse(res.abstained)
        
        # Verify citations point to History/Social Studies, NOT Science
        citations_str = " ".join(res.citations)
        self.assertTrue("Social Studies" in citations_str or "History" in citations_str)
        self.assertFalse("Separation of Mixtures" in citations_str)
        
        # Verify content contains key historical terms
        ans_lower = res.answer.lower()
        self.assertTrue("gandhi" in ans_lower or "independence" in ans_lower)
        self.assertFalse("sieving" in ans_lower)
        print("  Passed: Dandi March retrieved correctly from History/Social Studies.")

    # -------------------------------------------------------------
    # Scenario 2: Newton's Laws of Motion
    # -------------------------------------------------------------
    def test_02_newtons_laws(self):
        print("\n[Scenario 2] Testing NCERT Newton's Laws of Motion...")
        res: GenerationResult = self.engine.generate("Explain Newton's laws of motion.", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        citations_str = " ".join(res.citations)
        self.assertTrue("Class 9 Science" in citations_str or "Physics" in citations_str)
        
        ans_lower = res.answer.lower()
        self.assertTrue("motion" in ans_lower or "force" in ans_lower)
        print("  Passed: Newton's laws grounded in Class 9 Science.")

    # -------------------------------------------------------------
    # Scenario 3: Jallianwala Bagh Massacre
    # -------------------------------------------------------------
    def test_03_jallianwala_bagh(self):
        print("\n[Scenario 3] Testing NCERT Jallianwala Bagh Massacre...")
        res: GenerationResult = self.engine.generate("What was the Jallianwala Bagh massacre?", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        citations_str = " ".join(res.citations)
        self.assertTrue("Class 8 Social Studies" in citations_str)
        
        ans_lower = res.answer.lower()
        self.assertTrue("amritsar" in ans_lower or "massacre" in ans_lower or "british" in ans_lower)
        print("  Passed: Jallianwala Bagh correctly identified with Amritsar historical context.")

    # -------------------------------------------------------------
    # Scenario 4: Indian Constitution
    # -------------------------------------------------------------
    def test_04_indian_constitution(self):
        print("\n[Scenario 4] Testing NCERT Indian Constitution...")
        res: GenerationResult = self.engine.generate("Explain the Indian Constitution.", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        citations_str = " ".join(res.citations)
        self.assertTrue("Political Science" in citations_str or "Social Studies" in citations_str)
        
        ans_lower = res.answer.lower()
        self.assertTrue("constitution" in ans_lower and ("rights" in ans_lower or "principles" in ans_lower or "preamble" in ans_lower or "document" in ans_lower))
        print("  Passed: Indian Constitution grounded in Political Science.")

    # -------------------------------------------------------------
    # Scenario 5: French Revolution
    # -------------------------------------------------------------
    def test_05_french_revolution(self):
        print("\n[Scenario 5] Testing NCERT French Revolution...")
        res: GenerationResult = self.engine.generate("Explain the French Revolution.", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        citations_str = " ".join(res.citations)
        self.assertTrue("Class 9 Social Studies" in citations_str)
        
        ans_lower = res.answer.lower()
        self.assertTrue("french" in ans_lower and "revolution" in ans_lower)
        print("  Passed: French Revolution retrieved from Class 9 Social Studies.")

    # -------------------------------------------------------------
    # Scenario 6: Photosynthesis
    # -------------------------------------------------------------
    def test_06_photosynthesis(self):
        print("\n[Scenario 6] Testing NCERT Photosynthesis...")
        res: GenerationResult = self.engine.generate("What is photosynthesis?", mode="intermediate")
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        citations_str = " ".join(res.citations)
        self.assertTrue("Science" in citations_str)
        
        ans_lower = res.answer.lower()
        self.assertTrue("plant" in ans_lower or "chloroplast" in ans_lower or "glucose" in ans_lower or "sunlight" in ans_lower)
        print("  Passed: Photosynthesis grounded in Science curriculum.")

    # -------------------------------------------------------------
    # Scenario 7: Document RAG with Active Document
    # -------------------------------------------------------------
    def test_07_document_rag_active(self):
        print("\n[Scenario 7] Testing Document RAG on Fake Currency Synopsis...")
        res: GenerationResult = self.engine.generate(
            "What is the objective and methodology of the project?",
            active_document=self.active_doc
        )
        self.assertEqual(res.source_type, "DOCUMENT")
        self.assertTrue(res.grounded)
        self.assertFalse(res.abstained)
        self.assertGreater(res.retrieved_chunks_count, 0)
        
        # Verify strict document grounding: mentions currency/detection
        ans_lower = res.answer.lower()
        self.assertTrue("currency" in ans_lower or "detection" in ans_lower or "fake" in ans_lower or "counterfeit" in ans_lower)
        # Forbidden unrelated analogies
        self.assertFalse("toy car" in ans_lower)
        self.assertFalse("photosynthesis" in ans_lower)
        print("  Passed: Document RAG strictly grounded with no external analogies.")

    # -------------------------------------------------------------
    # Scenario 8: Unsupported Document Query (Abstention)
    # -------------------------------------------------------------
    def test_08_unsupported_document_query_abstention(self):
        print("\n[Scenario 8] Testing Document RAG Honest Abstention...")
        res: GenerationResult = self.engine.generate(
            "What are the thermodynamic phases of stellar black holes?",
            active_document=self.active_doc
        )
        self.assertEqual(res.source_type, "DOCUMENT")
        self.assertTrue(res.abstained)
        self.assertIn("couldn't find sufficient information", res.answer.lower())
        print("  Passed: System truthfully abstains on out-of-document questions.")

    # -------------------------------------------------------------
    # Scenario 9: 4 Learning Modes Consistency
    # -------------------------------------------------------------
    def test_09_all_four_learning_modes(self):
        print("\n[Scenario 9] Testing Pedagogical Adaptation across All 4 Modes...")
        modes = ["beginner", "intermediate", "advanced", "eli10"]
        query = "What is photosynthesis?"
        answers = {}
        
        for m in modes:
            r = self.engine.generate(query, mode=m)
            self.assertEqual(r.source_type, "NCERT")
            self.assertTrue(r.grounded)
            answers[m] = r.answer
            # Core biological fact must exist in every mode
            ans_lower = r.answer.lower()
            self.assertTrue("plant" in ans_lower or "sunlight" in ans_lower or "food" in ans_lower or "glucose" in ans_lower)
            
        # Verify tone differentiation
        self.assertIn("🌱", answers["eli10"])
        self.assertTrue("How Nature Works" in answers["beginner"] or "Simple" in answers["beginner"])
        self.assertTrue("Biochemical" in answers["advanced"] or "Analysis" in answers["advanced"])
        print("  Passed: All 4 modes adapt tone and structure while preserving core facts.")

    # -------------------------------------------------------------
    # Scenario 10: Multi-Turn Follow-Up Coreference
    # -------------------------------------------------------------
    def test_10_followup_coreference(self):
        print("\n[Scenario 10] Testing Conversational Follow-Up Coreference...")
        history = [
            {"sender": "user", "text": "Explain the Dandi March."},
            {"sender": "assistant", "text": "The Dandi March was an act of nonviolent civil disobedience in colonial India led by Mahatma Gandhi against the British salt monopoly."}
        ]
        res: GenerationResult = self.engine.generate(
            "Who led it and what was the main protest?",
            history=history
        )
        self.assertEqual(res.source_type, "NCERT")
        self.assertTrue(res.grounded)
        
        # Verify citations reflect Independence Movement
        citations_str = " ".join(res.citations)
        self.assertTrue("Indian Independence Movement" in citations_str or "Social Studies" in citations_str)
        print("  Passed: Follow-up question successfully contextualized and resolved.")

    # -------------------------------------------------------------
    # Scenario 11: Real-Time Current Affairs Web Search
    # -------------------------------------------------------------
    def test_11_current_affairs_web_search(self):
        print("\n[Scenario 11] Testing Current Affairs & Officeholder Confirmation -> Web Search...")
        res_ask: GenerationResult = self.engine.generate("Who is the current President of India?")
        self.assertEqual(res_ask.source_type, "AWAITING_RESEARCH")
        self.assertTrue(res_ask.requires_confirmation)

        res: GenerationResult = self.engine.generate(
            "Yes",
            pending_research={"question": res_ask.pending_question},
        )
        self.assertEqual(res.source_type, "WEB_SEARCH")
        self.assertTrue(res.grounded)
        self.assertFalse(res.abstained)
        
        ans_lower = res.answer.lower()
        self.assertTrue("droupadi murmu" in ans_lower or "murmu" in ans_lower)
        self.assertTrue(len(res.citations) > 0)
        self.assertTrue("wikipedia" in res.citations[0].lower() or "http" in res.citations[0].lower())
        print("  Passed: Current affairs confirmed and routed to Web Search with verified Wikipedia citations.")


def run_regression_suite():
    suite = unittest.TestLoader().loadTestsFromTestCase(TestVidyaMantraFullRegression)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_regression_suite()
    sys.exit(0 if success else 1)
