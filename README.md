# CampusIQ — Private On-Device AI Assistant for Universities

> Independent prototype built for the **Reducate.ai AI & Data Science Internship Assignment**.  
> Demonstrates concepts relevant to **Coding Pro** (AI-enabled campuses & education) and **Planto.ai** (on-device, privacy-first AI). *Not officially affiliated with or integrated into either company.*

---

## Features

- **100% Local RAG Assistant:** Upload a public academic PDF (40+ pages recommended), extract text page by page with PyMuPDF, retrieve relevant passages using lightweight TF-IDF + cosine similarity, and generate answers locally using **Ollama** + **`qwen2.5:1.5b`** (under 4B parameters).
- **Strict Grounding & Honest Refusal:** Every answer displays exact source page numbers and excerpts. If evidence is missing or below threshold, CampusIQ replies:  
  `"I could not find this information in the uploaded document."`
- **No Cloud Fallback:** Zero calls to OpenAI, Gemini, Claude, or any paid/cloud AI API.
- **Evaluation Lab:** 25-question test suite (10 easy, 10 difficult, 5 unanswerable), real latency & `psutil` memory measurement, accuracy scoring, hallucination tracking, before-and-after chunk-size experiment with chart, 3 worst failures analysis, and Excel export. Always displays `"Not measured"` until real tests run.
- **University Intelligence:** 25 researched real private/deemed universities in India scored with a transparent 100-point rubric, public source URLs, honest data-availability notes, interactive filters, charts, and CSV/Excel downloads.
- **7-Page Dark SaaS Dashboard:** Overview Dashboard, AI Document Assistant, Document Library, Evaluation Lab, University Intelligence, Insights & Reports, and About CampusIQ.

---

## Project Structure

```text
CampusIQ/
├── app.py                              # Overview Dashboard (entry point)
├── core/
│   ├── pdf_processor.py                # PyMuPDF extraction & page-aware chunking
│   ├── retriever.py                    # Scikit-learn TF-IDF + cosine similarity
│   ├── llm_engine.py                   # Local-only Ollama client & grounded RAG
│   ├── metrics.py                      # Real psutil RAM & latency measurement
│   ├── evaluation.py                   # 25-Q suite, A/B experiment, Excel export
│   ├── document_store.py               # Local PDF library storage & management
│   ├── university_data.py              # University loader, validator, Excel export
│   ├── state.py                        # Shared Streamlit session state & sidebar
│   └── ui_theme.py                     # Dark navy/violet/blue SaaS theme
├── pages/
│   ├── 1_AI_Document_Assistant.py      # PDF upload, RAG chat, source citations
│   ├── 2_Document_Library.py           # Stored PDFs, page preview, management
│   ├── 3_Evaluation_Lab.py             # Live 25-Q eval, A/B comparison, failures
│   ├── 4_University_Intelligence.py    # Ranked directory, rubric, charts
│   ├── 5_Insights_and_Reports.py       # CSV/Excel downloads & doc previews
│   └── 6_About_CampusIQ.py             # Architecture, privacy, stack, relevance
├── data/
│   └── india_private_universities_ai_readiness.csv
├── evaluation/
│   └── question_suite.json             # 25-question suite (10 easy, 10 hard, 5 unans.)
├── docs/
│   ├── pitch_and_demo_script.md        # 3-min demo script & VC/CTO pitch
│   └── tools_and_time_report.md        # One-page tools & time-spent report
├── outputs/                            # Generated CSV/Excel reports
├── requirements.txt
└── README.md
```

---

## Quick Setup (< 10 Minutes, excluding initial model download)

### 1. Install Python dependencies
Open a terminal in the `CampusIQ` folder:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install Ollama & pull a sub-4B local model
1. Download and install Ollama from [https://ollama.com/download](https://ollama.com/download).
2. Ensure Ollama is running locally (default: `http://127.0.0.1:11434`).
3. Pull the recommended lightweight model for 8 GB RAM laptops:

```powershell
ollama pull qwen2.5:1.5b
```

*(Other supported options under 4B: `qwen2.5:3b`, `llama3.2:1b`, `llama3.2:3b`, `gemma2:2b`.)*

### 3. Launch CampusIQ

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

---

## How to Demo & Test

1. **Overview Dashboard:** Confirm Ollama shows **Online**, model shows **Available**, and host RAM is displayed from `psutil`.
2. **AI Document Assistant:**
   - Upload any public academic PDF of **40+ pages** (e.g., university handbook, syllabus catalog, NEP 2020 PDF).
   - Ask 2–3 questions directly answerable from the PDF and verify the **Source Passages** expander cites exact page numbers.
   - Ask an off-topic question (e.g., *"What is the cafeteria's daily samosa count?"*) and confirm it returns `"I could not find this information in the uploaded document."`
3. **Document Library:** Inspect extracted text page by page, verify 40+ page indicator, or delete/switch active PDFs.
4. **Evaluation Lab:**
   - Update `evaluation/question_suite.json` if you want exact expected answers/pages tailored to your specific PDF.
   - Click **Run Baseline (Before)** with chunk size `600`, then **Run Experiment (After)** with chunk size `1200`.
   - Review the real comparison table, latency/accuracy charts, three worst failures, and export to `.xlsx`.
5. **University Intelligence:** Filter by state, search by name/city, inspect evidence & `Data_Availability_Notes`, view stacked breakdown chart, and download the Excel workbook.
6. **Insights & Reports:** Download CSV/Excel exports and preview the pitch script and tools report.

### Suggested Screenshots for Submission
1. Overview Dashboard showing live Ollama status and privacy architecture.
2. AI Document Assistant answering a question with expanded Source Passages (`Page X`).
3. AI Document Assistant refusing an unanswerable question cleanly.
4. Evaluation Lab showing real measured metrics + Before/After comparison chart.
5. University Intelligence ranked table + stacked top-10 breakdown chart.

---

## Limitations & Honesty Notes
- **Scanned PDFs:** Image-only/scanned PDFs cannot be extracted without OCR; CampusIQ detects and warns gracefully instead of crashing.
- **TF-IDF retrieval:** Optimized for 8 GB RAM laptops; may miss pure synonym paraphrases compared to dense embeddings.
- **Evaluation metrics:** Not pre-filled with fake numbers — run Evaluation Lab locally with Ollama to generate real metrics for your document.
- **University dataset:** Uses publicly available information; internal metrics such as exact GPU cluster counts or private LMS adoption percentages are explicitly flagged as unavailable in `Data_Availability_Notes`.
