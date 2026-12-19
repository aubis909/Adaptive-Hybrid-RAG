# Hybrid-Search-RAG-System

Combining a semantic search + keyword search approach to easily retrieve information from your local documents.

Ensure your project directory matches the structure below:

```text
SMART-AI-ASSISTANT/
├── app/
│   ├── static/
│   │   └── index.html
│   └── main.py
├── data/
│   └── (Put your PDF files here)
├── .env
├── .gitignore
└── requirements.txt
```
#### Local Setup & Installation
 Clone the Repository
 
git clone <REPOSITORY_URL>
(Copy the URL under the HTTPS or SSH tab on GitHub depending on your SSH key configuration.)

#### Create virtual environment
python -m venv venv  # Use python3 depending on your installation

Activate the virtual environment:

#### Windows:

venv\Scripts\activate

#### Mac / Linux:

source venv/bin/activate

#### Install all required Python packages:

pip install -r requirements.txt

#### Configure API Keys
 
Create a .env file in the root directory and add your Google API key:

GOOGLE_API_KEY=your_google_api_key_here

Note: Obtain a free API key from Google AI Studio. This project uses the latest gemini-3.7-flash model.

#### Run the Application
Start the FastAPI server using Uvicorn:

uvicorn app.main:app --reload

Once running, your terminal will output a local server URL:

http://127.0.0.1:8000

Click or open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser to access the app.

#### Technical Details & Architecture

Keyword Search: Uses SQLite FTS5's BM25 ranking, persisted on disk, to find passages that share important terms with the question.

Semantic + Keyword Hybrid Retrieval: Runs BM25 and dense vector search separately and combines their rankings with Reciprocal Rank Fusion (RRF). At query time, exact technical anchors such as acronyms, identifiers, and numbers increase the BM25 contribution. For multi-part questions, the system retrieves per sub-question and selects evidence to cover each part before using remaining context slots for additional passages.

The app retrieves up to 24 candidates per search method and uses a diversity penalty to reduce overlapping passages while prioritizing question parts. The original question is included alongside up to four distinct decomposed queries. These are ranking heuristics; measure their effect on your own labeled questions.

Vector Database: Uses Chroma DB for semantic vector storage. PDF pages are streamed, split, and embedded in small batches. Both the vector and lexical indexes are persisted under `rag_index/`; unchanged PDFs reuse their index. This avoids keeping all pages and chunks in Python memory during ingestion. The first index build is the expensive step; later starts load the saved index.

Conversational Memory: Uses an SQLite database stored on your hard disk to store user chat history across interactions.

Document Capacity & Query Limits: Works best when uploading 10 to 20 documents inside the data/ folder. You can ask up to 3 questions at a time to the agent across different PDFs.

#### Retrieval Benchmark

The benchmark compares BM25, dense retrieval, fixed 50/50 RRF, adaptive RRF, fixed RRF with evidence coverage, and the combined adaptive evidence-coverage method on a manually labeled set of 13 questions over the included PDFs. The two ablations help separate the effect of adaptive weighting from the effect of coverage-based context selection. It measures page-level Recall@k, MRR@k, nDCG@k, complete evidence coverage (whether every question part retrieves at least one labeled evidence page), fraction of question parts covered, and context word count. It does not score generated answer quality; answer grounding should also be reviewed manually or with a separately validated answer-quality evaluator.

Run from the project root in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python benchmarks\run_retrieval_benchmark.py
```

The first run may download the `all-MiniLM-L6-v2` embedding model. The run creates a clean, in-memory vector index and writes aggregate and per-question results to `benchmarks/results.json`. No Google API key is needed for this retrieval-only benchmark.

To change the ranking metric cutoff or the context document limit:

```powershell
python benchmarks\run_retrieval_benchmark.py --k 8 --max-context-docs 12 --max-context-words 7000
```

Treat this small benchmark as a development check, not as proof of general performance. For a stronger result, expand `benchmarks/questions.json`, hand-check every required evidence page, include more multi-document and exact-identifier questions, and report results over multiple query categories. Compare the methods on the same questions and inspect per-question results; an aggregate gain can hide regressions on a category. The first metric to prioritize for the proposed method is `complete_evidence_coverage`; use Recall@k and nDCG@k to confirm it did not achieve coverage by flooding the context with weakly ranked pages. Lower MRR/nDCG or substantially higher `context_words` can indicate a quality or cost tradeoff.

#### External Retrieval Benchmark: StratRAG

StratRAG is a direct multi-hop retrieval benchmark: each question has a fixed pool of 15 passages, including two labeled gold passages and 13 distractors. The included runner compares random, BM25, dense MiniLM, the paper's min-max hybrid, this project's RRF hybrid, adaptive RRF, and RRF followed by a cross-encoder reranker. It reports Recall@1/2/5, complete-gold@2, MRR, nDCG@5, paired per-question scores, 95% bootstrap intervals for Recall@2, and breakdowns by question type.

Download the official validation JSONL (200 questions, about 2 MB) and run the benchmark:

```powershell
.\.venv\Scripts\python.exe benchmarks\download_stratrag.py --split validation
.\.venv\Scripts\python.exe benchmarks\run_stratrag_benchmark.py
```

The benchmark automatically downloads `all-MiniLM-L6-v2` and the default cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) on first use. This retrieval-only run does not call Gemini and needs no API key. To run a faster smoke-sized subset after the first full data download:

```powershell
.\.venv\Scripts\python.exe benchmarks\run_stratrag_benchmark.py --max-rows 25
```

The paper's validation split is only 200 questions, with 171 bridge, 17 comparison, and 12 yes/no items. Treat per-type results as descriptive, especially for the two small categories. `complete_gold@2` is stricter than Recall@2: it is 1 only when both gold passages appear in the top two. The dataset has no labels assigning a gold passage to a particular generated subquestion, so this benchmark can evaluate retrieval and reranking but cannot directly validate subquestion coverage selection.

To enable cross-encoder reranking in the web app, add this optional setting to `.env`:

```text
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

The cross-encoder reranks the hybrid candidate set and adds another model download and query-time cost. Compare its benchmark metrics and latency with `project_rrf` before enabling it for normal use. For larger local PDF corpora, adjust ingestion memory with `INDEX_BATCH_SIZE=32` (or another batch size) and choose an index location with `RAG_INDEX_DIR`; the batch size limits embedding batches, while Chroma still needs disk space and memory for its vector index.

#### Retrieval tuning

Optional `.env` settings:

```text
RETRIEVAL_CANDIDATES=24
CONTEXT_MAX_DOCS=12
CONTEXT_MAX_WORDS=7000
CONTEXT_DIVERSITY=0.35
```

Higher candidate counts and reranking increase query cost. Diversity ranges from 0 (no overlap penalty) upward; start with 0.35 and compare evidence coverage and ranking quality. The local benchmark includes an `adaptive_diverse` method to compare the new selector with the previous `adaptive_coverage` method. The external StratRAG benchmark measures rankings, not this multi-query selector.

#### Troubleshooting
ModuleNotFoundError: No module named 'fastapi'

If you encounter a FastAPI module error while running the server, run the following command in your terminal:

pip install "fastapi[standard]" uvicorn

Important: Ensure your virtual environment (venv) is activated before running this command. This issue frequently occurs if you move your project folder to another location (e.g., a pen drive).

#### Project Purpose
Rather than creating a hosted public link, this project is shared as a cloneable repository so developers can inspect what happens under the hood, learn classic RAG system mechanics, and modify or build upon the code.
