# CampusIQ — One-Page Tools & Time-Spent Report

> *Update the actual hours below to match your real hands-on time before final submission.*

## Project Snapshot
- **Project:** CampusIQ — Private On-Device AI Assistant for Universities
- **Assignment:** Reducate.ai AI & Data Science Internship Assignment
- **Target Hardware:** Standard laptop (8 GB RAM, CPU-first, no GPU required)
- **Cloud AI APIs Used:** **None** (100% local Ollama + open-source sub-4B model)

## Tools & Technology Stack

| Category | Tool / Library | Purpose | Why Chosen (8 GB RAM Fit) |
| :--- | :--- | :--- | :--- |
| Language | Python 3.11 | Core application logic | Clean ecosystem, low overhead |
| Local LLM Runtime | Ollama | Serve local LLMs on `127.0.0.1:11434` | Zero cloud dependency, simple model tags |
| Local LLM Model | `qwen2.5:1.5b` (<4B params) | Grounded answer generation | ~1.0 GB download, runs on CPU/8 GB RAM |
| UI Framework | Streamlit | 7-page dark-mode SaaS dashboard | Rapid multipage UI, minimal boilerplate |
| PDF Extraction | PyMuPDF (`fitz`) | Page-by-page extraction + scanned check | Fast C-backed parsing, low memory |
| Retrieval | Scikit-learn (`TfidfVectorizer` + cosine) | Lightweight page-aware RAG retrieval | Zero heavy embedding models needed |
| Data & Export | Pandas + OpenPyXL | Tables, scoring sheets, Excel exports | Standard data analysis & `.xlsx` output |
| Telemetry | `psutil` + `time.perf_counter` | Real process RSS MB & latency timing | Verifiable, non-fabricated measurements |
| Charts | Matplotlib | Evaluation & university ranking charts | Lightweight static visuals matching dark UI |
| Research | Public web sources & official university sites | 25 private Indian universities dataset | Transparent evidence & source links |

## Estimated Time Breakdown (One-Page Log)

| Phase | Activity | Planned / Typical Hours | Status |
| :--- | :--- | :---: | :--- |
| 1. Setup & Architecture | Workspace inspection, folder layout, modular design | 0.5 hr | Done |
| 2. Core RAG Pipeline | `pdf_processor.py`, `retriever.py`, `llm_engine.py`, `metrics.py` | 1.5 hrs | Done |
| 3. Streamlit Dashboard | Theme + 7 pages (`app.py` + `pages/1..6`) | 1.5 hrs | Done |
| 4. Evaluation Harness | 25-question suite, scoring, A/B experiment, Excel export | 1.0 hr | Done |
| 5. University Research | Verify 25+ private Indian universities, rubric, CSV/XLSX | 1.0 hr | Done |
| 6. Docs & Pitch | README, 3-min demo script, VC pitch, privacy note | 0.5 hr | Done |
| 7. Live Verification | Install deps, pull `qwen2.5:1.5b`, upload 40+p PDF, run real eval | *Log actual* | Pending user local run |

## Key Engineering Trade-offs
1. **TF-IDF instead of dense neural embeddings:** Chosen deliberately to stay fast and stable under 8 GB RAM without downloading multi-hundred-MB embedding models or vector DBs.
2. **Page-locked chunks:** Chunks never silently span unrelated pages, guaranteeing every citation points to a real, inspectable PDF page.
3. **Honest defaults over fake metrics:** Evaluation displays `"Not measured"` until the user executes actual Ollama runs on their uploaded PDF.
4. **No cloud fallback:** If Ollama is offline or a model is missing, the UI shows clear remediation steps rather than calling OpenAI/Gemini/Claude.

## What I Would Build in Week One With You
- **Day 1 — Real Benchmark & Failure Audit:** Run the full 25-question suite against the team's primary academic/internal PDF corpus (e.g., AICTE model curriculum or real product docs) across 2–3 sub-4B models (`qwen2.5:1.5b`, `llama3.2:3b`, `gemma2:2b`) to establish true baseline latency, RAM, and hallucination rates.
- **Day 2–3 — Stronger Local Retrieval:** Upgrade TF-IDF to a lightweight hybrid retriever (**BM25 + TF-IDF** with simple query normalization) and add table-aware PDF extraction so multi-column syllabus and policy tables cite cleanly without bloating RAM.
- **Day 4 — One-Command Onboarding & Packaging:** Add a preflight health-check script (`setup_check.py`) and optional model-download helper so any new teammate or university IT admin can go from clone to working local assistant in under 5 minutes.
- **Day 5 — Live Pilot Demo & Feedback Loop:** Add one-click thumbs-up/down answer logging (stored locally) to capture real user failure cases, turning the Evaluation Lab into a continuous quality loop ready for a first university or enterprise pilot.