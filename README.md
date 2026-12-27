# CampusIQ — Private On-Device AI Assistant for Universities
---

- **Pitch Video link :** https://www.loom.com/share/1e574a80d5f5457f943f7f39130c697e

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
### Screenshots

<img width="1917" height="1067" alt="image" src="https://github.com/user-attachments/assets/b4f382c8-4ef9-4a56-b49d-4b1c87673929" />
<img width="1892" height="1060" alt="image" src="https://github.com/user-attachments/assets/345e5ac5-7d19-4633-8522-70b6e2e0f23e" />
<img width="1917" height="1045" alt="image" src="https://github.com/user-attachments/assets/8562caf7-fad3-493a-8a6e-c33e5219e49d" />
<img width="1917" height="997" alt="image" src="https://github.com/user-attachments/assets/73e3d232-9887-4a3a-b43f-277b183e8443" />
<img width="1917" height="1067" alt="image" src="https://github.com/user-attachments/assets/e598550b-b8af-408c-8478-9bad5c5f768d" />






## Limitations & Honesty Notes
- **Scanned PDFs:** Image-only/scanned PDFs cannot be extracted without OCR; CampusIQ detects and warns gracefully instead of crashing.
- **TF-IDF retrieval:** Optimized for 8 GB RAM laptops; may miss pure synonym paraphrases compared to dense embeddings.
- **Evaluation metrics:** Not pre-filled with fake numbers — run Evaluation Lab locally with Ollama to generate real metrics for your document.
- **University dataset:** Uses publicly available information; internal metrics such as exact GPU cluster counts or private LMS adoption percentages are explicitly flagged as unavailable in `Data_Availability_Notes`.
