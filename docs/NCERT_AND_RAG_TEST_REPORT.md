# VidyaMantra 2.0 — NCERT & Document RAG Test Report

**Evaluation Date:** 21 November 2026  
**Test Suite:** `tests/test_full_system_regression.py`  
**Execution Environment:** Windows 11 x64, Python 3.13 Virtual Environment, PyTorch CPU  
**Total Tests:** 11 Scenarios Executed  
**Pass Rate:** **100% (11 / 11 Passing)**  

---

## 1. Knowledge Base Specifications

### 1.1 NCERT Classes 6–12 Knowledge Corpus
- **Source:** Curated `KadamParth/Ncert_dataset` Covering Central Board of Secondary Education (CBSE) Curricula
- **Total Records:** 3,500 structured instructional entries
- **Grade Distribution:** Exactly 500 records per grade across Classes 6, 7, 8, 9, 10, 11, and 12
- **Subject Coverage:** 13 primary academic subjects:
  - *History, Social Studies, Political Science, Civics, Geography, Economics*
  - *Physics, Chemistry, Biology, General Science*
  - *Mathematics, English Literature, Environmental Studies*
- **Vector Index:** FAISS IndexFlatIP (Cosine Similarity via L2 Normalized 384-dim Embeddings)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`

### 1.2 Dynamic Document Vector Store
- **Index Type:** FAISS IndexFlatIP with Metadata Schema
- **Chunking Configuration:** Sliding Window (400 characters chunk size, 50 characters overlap)
- **Metadata Fields:** `doc_id`, `filename`, `source`, `page_number`, `slide_number`, `chunk_id`, `timestamp`
- **Retrieval Engine:** Hybrid Semantic (70%) + Lexical Keyword Overlap (30%) with `threshold=0.18`

---

## 2. Standardized NCERT Benchmark Results

The following canonical academic queries were evaluated against the NCERT knowledge index:

| # | Academic Query | Target Subject | Top Retrieved Citation | Similarity Score | Verification Outcome |
|---|---|---|---|---|---|
| 1 | *"Explain the Dandi March."* | Class 8 Social Studies / History | `NCERT Class 8 Social Studies — Topic: Indian Independence Movement` | **0.6108** | **PASSED:** Grounded in Mahatma Gandhi's 1930 non-violent salt tax protest. Zero science cross-domain pollution. |
| 2 | *"Explain Newton's laws of motion."* | Class 9 Science / Physics | `NCERT Class 9 Science — Topic: Newton's Laws of Motion` | **0.8208** | **PASSED:** Explains First Law (Inertia), Second Law ($F=ma$), and Third Law (Action-Reaction). |
| 3 | *"What was the Jallianwala Bagh massacre?"* | Class 8 Social Studies / History | `NCERT Class 8 Social Studies — Topic: Jallianwala Bagh Massacre` | **0.9109** | **PASSED:** Amritsar, General Dyer, peaceful gathering, historical significance. |
| 4 | *"Explain the Indian Constitution."* | Class 11 Political Science | `NCERT Class 11 Political Science — Topic: The Importance and Relevance of the Indian Constitution` | **0.9669** | **PASSED:** Foundational law, fundamental rights, democratic framework. |
| 5 | *"Explain the French Revolution."* | Class 9 Social Studies / History | `NCERT Class 9 Social Studies — Topic: The French Revolution` | **0.9223** | **PASSED:** 1789, storming of Bastille, liberty/equality/fraternity, fall of monarchy. |
| 6 | *"What is photosynthesis?"* | Class 6 & 10 Science / Biology | `NCERT Class 6 Science — Topic: Photosynthesis` | **0.8434** | **PASSED:** Chloroplasts, chlorophyll, sunlight, carbon dioxide, water, glucose, oxygen. |

---

## 3. Grounded Document RAG & Strict Isolation Results

### 3.1 Document Ingestion & Verification
- **Test File:** `Project_Synopsis__Fake_Currency_Detection_System_1.pdf`
- **Chunks Indexed:** 5 high-density technical chunks
- **Document Isolation State:** Enforced (`active_document` flag engaged)

### 3.2 Evaluation Scenarios

#### Scenario A: Grounded Query
- **Question:** *"What is the objective and methodology of the project?"*
- **Source Assigned:** `DOCUMENT`
- **Retrieved Chunks:** 5 chunks (Scores 0.42 to 0.68)
- **Grounded Status:** `True`
- **Abstained Status:** `False`
- **Synthesized Response Summary:** Accurately detailed the automated computer vision and machine learning framework, feature extraction of currency security threads, watermark identification, color distribution analysis, and Tkinter GUI.
- **Sanity Check:** Prohibited analogies (e.g. "toy cars", "acceleration", "black holes") were completely absent from the answer.

#### Scenario B: Out-of-Document Query (Abstention Test)
- **Question:** *"What are the thermodynamic phases of stellar black holes?"*
- **Source Assigned:** `DOCUMENT`
- **Retrieved Chunks:** 0 chunks meeting relevance threshold (`threshold=0.18`)
- **Grounded Status:** `True`
- **Abstained Status:** `True`
- **Exact System Response:**  
  > *"I couldn't find sufficient information about this question in your uploaded document. Try asking about another section or uploading the relevant material."*
- **Pedagogical Significance:** Prevents silent model hallucination and builds student trust.

---

## 4. Multi-Turn Conversational Coreference

### Dialogue Flow Test
- **Turn 1 User:** *"Explain the Dandi March."*
- **Turn 1 Assistant:** *"The Dandi March was an act of nonviolent civil disobedience in colonial India led by Mahatma Gandhi against the British salt monopoly..."*
- **Turn 2 User:** *"Who led it and what was the main protest?"*
- **Contextualization Engine:** Reformulates query to:  
  `"Who led it and what was the main protest? (the Dandi March)"`
- **Retrieval Result:** Score `0.7632` matching `NCERT Class 8 Social Studies — Topic: Indian Independence Movement`.
- **Outcome:** Response accurately identifies Mahatma Gandhi, the 24-day 240-mile march to coastal Dandi, and the protest against the colonial British salt monopoly.

---

## 5. Learning Mode Pedagogical Consistency

The query *"What is photosynthesis?"* was executed across all 4 modes to verify content consistency:

| Mode | Tone / Reading Level | Heading Generated | Key Fact Preserved |
|---|---|---|---|
| **Beginner** | Clear, approachable, conversational | `### How Nature Works` | Plants convert sunlight, water, and CO2 into food and oxygen |
| **Intermediate** | Academic, balanced, structured | `### Biological Overview & Mechanism` | Cellular conversion of light energy to chemical energy (glucose) in chloroplasts |
| **Advanced** | Rigorous, biochemical, analytical | `### Comprehensive Biochemical & Physiological Analysis` | Light-dependent and light-independent reactions, ATP/NADPH synthesis, Calvin cycle |
| **ELI10** | Engaging, fun, emoji-assisted 🌱 | `### How Plants Make Food! 🌱` | Plant leaves act like tiny solar-powered kitchens making sugar snacks |

---

## 6. Real-Time Current Affairs Web Search

- **Query:** *"Who is the current President of India?"*
- **Routing Engine:** Detected real-time officeholder intent $\to$ Routed to `WEB_SEARCH`.
- **Retrieved Source:** Wikipedia (Verified Encyclopedia API).
- **Extracted Content:** Droupadi Murmu, 15th President of India (assumed office 25 July 2022).
- **Citations:** Clickable hyperlinks to `https://en.wikipedia.org/wiki/President_of_India`.
- **Outcome:** Verified real-time accuracy without stale LLM cutoff errors.
