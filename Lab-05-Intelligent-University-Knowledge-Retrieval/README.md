# Lab 5 - Intelligent University Knowledge Retrieval Using Advanced RAG

## Laboratory Session

**Laboratory number:** 5  
**Course:** PUSL 3205 - Large Language Models and Generative AI  
**Title:** From Naive RAG to Intelligent University Knowledge Retrieval

## Objective

The objective of this practical was to build a university-document assistant that answers questions from indexed PDFs using Retrieval-Augmented Generation (RAG). The application combines dense vector search with BM25 retrieval, rank fusion, optional reranking, corrective retrieval, Sinhala/Tamil query detection and translation, and a knowledge graph.

The Streamlit app supports PDF uploads, document-grounded chat, source inspection, knowledge-graph exploration, and evaluation against question-and-answer datasets. It uses Ollama for local language-model and embedding inference, and ChromaDB to persist document chunks and embeddings.

## Tasks and Implementation

Main application: [`app.py`](./app.py).

### 1. Set up the environment and local models

The project uses Python, Streamlit, LangChain, ChromaDB, PyMuPDF, Sentence Transformers, and Ollama. Dependency versions and constraints are listed in [`requirements.txt`](./requirements.txt).

Create and activate a Python 3.12 virtual environment from the Lab 5 folder:

```powershell
py -3.12 -m venv rag_env
.\rag_env\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install Ollama separately, then download an answer-generation model and the embedding model used by the app:

```powershell
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

Start Ollama in a separate terminal if it is not already running:

```powershell
ollama serve
```

The app also supports other locally installed models listed by Ollama. The English-focused Cross-Encoder may need to download its model the first time it is used for English queries.

### 2. Ingest university PDFs

Users can upload PDF files through the **Data Ingestion Hub** or put PDFs in `data/` and use **Sync Local `data/` Folder**. The ingestion code in [`ingest.py`](./ingest.py):

- Validates the uploaded PDF and identifies duplicates using a SHA-256 content hash.
- Extracts page text with PyMuPDF.
- Splits text into chunks of up to **2,500 characters**, with **250 characters** of overlap.
- Stores each chunk in ChromaDB with its filename, page number, and file hash.
- Embeds chunks using `qwen3-embedding:0.6b`.
- Extracts university facts for the knowledge graph.

The rule-based knowledge graph extraction recognises supported English programme, module, faculty/department, duration, credit, requirement, and explicitly stated prerequisite patterns. It stores the graph as `chroma_db/knowledge_graph.graphml`; it is not a general-purpose or multilingual fact extractor.

**Files and Evidence:** `Screenshots/3 - Document & Knowledge Graph Ingestion.png`

![PDF upload and indexed-document inventory](Screenshots/3%20-%20Document%20%26%20Knowledge%20Graph%20Ingestion.png)

### 3. Retrieve evidence and generate answers

The AI Chat view uses the pipeline in [`app.py`](./app.py) to retrieve candidate passages and stream an answer from the selected Ollama model.

The retrieval implementation in [`hybrid_retrieval.py`](./hybrid_retrieval.py) combines:

- Dense retrieval from ChromaDB using Maximum Marginal Relevance (MMR).
- BM25 keyword retrieval over indexed chunks.
- Reciprocal Rank Fusion (RRF) to combine rankings.
- Optional Cross-Encoder reranking of retrieved passages.

The sidebar exposes additional options:

- Multi-hop retrieval using programme or module codes found in candidate passages.
- Contextual compression using the Cross-Encoder for English queries.
- HyDE query expansion.
- One corrective retrieval retry when there are no candidates or when an English Cross-Encoder score is below the relevance threshold.
- Knowledge Graph retrieval.
- Sinhala and Tamil script detection. When enabled, the app translates the native-language question to concise English search terms and retrieves with both original and translated queries; source chunks remain in their extracted language and the answer prompt requests a response in the user's language.

The configured Cross-Encoder is English-focused, so the chat skips both reranking and sentence compression for Sinhala and Tamil queries, retaining the dense/BM25 RRF order. Without a Cross-Encoder confidence score, low-confidence retry and automatic rejection of weak candidates are unavailable for Sinhala/Tamil queries (a retry can still occur if retrieval returns no candidates). Prior chat turns are not added to the answer prompt.

Answers are prompted to use retrieved passages and graph facts, answer in the user's language, and cite document pages. The prompt instructs the model to say when the retrieved evidence does not contain an answer; this is not a separate factuality verifier.

**Files and Evidence:**

- `Screenshots/1.1 - RAG AI Chat Interface.png`
- `Screenshots/1.2 - RAG AI Chat Interface.png`
- `Screenshots/1.3 - RAG AI Chat Interface (sinhala).png`
- `Screenshots/2 - Advanced RAG Modules.png`

![RAG chat interface](Screenshots/1.1%20-%20RAG%20AI%20Chat%20Interface.png)

![RAG controls and grounded answer](Screenshots/1.2%20-%20RAG%20AI%20Chat%20Interface.png)

![Sinhala query, response, and retrieval telemetry](Screenshots/1.3%20-%20RAG%20AI%20Chat%20Interface%20%28sinhala%29.png)

![Advanced RAG module controls](Screenshots/2%20-%20Advanced%20RAG%20Modules.png)

### 4. Inspect documents, chunks, and graph facts

The **Document & Knowledge Graph Explorer** provides three inspection modes:

1. **Visual Page:** renders a selected page and displays extracted text. A keyword search highlights matching pages and text.
2. **Vector Chunks:** shows the chunks stored in ChromaDB, including source page and chunk size.
3. **Knowledge Graph Triplets:** filters and displays extracted entity relationships with their source document and page.

These views help check what text was extracted and indexed before interpreting an answer.

**Files and Evidence:**

- `Screenshots/4.1 - Document Reader & Keyword Highlighter.png`
- `Screenshots/4.2 - Vector Chunks Inspector.png`
- `Screenshots/4.3 - Knowledge Graph Triplets Explorer.png`

![Document reader and keyword search](Screenshots/4.1%20-%20Document%20Reader%20%26%20Keyword%20Highlighter.png)

![Indexed vector chunks](Screenshots/4.2%20-%20Vector%20Chunks%20Inspector.png)

![Knowledge graph triplets](Screenshots/4.3%20-%20Knowledge%20Graph%20Triplets%20Explorer.png)

### 5. Evaluate retrieval methods

The **RAG Evaluation Lab** accepts CSV files with these required columns:

```csv
question,reference_answer,supporting_documents
```

An optional `supporting_facts` column can contain expected Knowledge Graph triplets. Multiple supporting documents or facts are separated with `|`.

The evaluation workspace compares:

- Basic dense-vector retrieval.
- BM25 plus vector retrieval, RRF, and reranking.
- Corrective retrieval.
- Hybrid retrieval with Knowledge Graph facts.
- **Native-language embedding** (UI label): retrieves with the original English, Sinhala, or Tamil question using dense MMR, BM25, and RRF.
- **Translated-query retrieval** (UI label): uses concise English search terms translated from Sinhala/Tamil questions with the same dense/BM25/RRF pipeline.
- **Cross-lingual RRF** (UI label): combines rankings from the original question and its English translation.

All three multilingual routes use the same `qwen3-embedding:0.6b` model and dense/BM25/RRF retrieval; this compares query strategies, not embedding models. The Cross-Encoder is skipped for Sinhala/Tamil questions. For English questions, the Native-language embedding route may use Cross-Encoder reranking, while the translated-query and cross-lingual routes do not, so the English comparison is not controlled for reranking. The lab reports document Recall@5 and MRR for each route. The CSV export records a combined elapsed time for translation and all three multilingual routes, not separate latency per route. If supporting graph facts are supplied, it also reports graph-fact Recall@5 and MRR. Answer generation is optional and off by default; enabling it generates up to seven comparison answers per question, with additional model calls possible for translation or corrective retries. **Answer correctness is not automatically scored** and requires human review.

The template, saved datasets, and CSV export controls are available in the Evaluation Lab. The current saved datasets are:

- `evaluation_questions.csv` — six questions with reference answers and supporting-document labels.
- `knowledge_graph.csv` — six questions with reference answers, supporting documents, and graph facts.
- `multilingual_evaluation.csv` — nine balanced English, Sinhala, and Tamil questions covering approved degree programmes, programme duration, and programme faculty.

**Files and Evidence:**

- `Screenshots/5.1 - RAG Evaluation Lab.png`
- `Screenshots/5.2 - RAG Evaluation Lab.png`
- `Screenshots/6 - Advanced RAG Techniques Comparison.png`

![Evaluation lab setup and question dataset](Screenshots/5.1%20-%20RAG%20Evaluation%20Lab.png)

![Saved dataset and loaded evaluation questions](Screenshots/5.2%20-%20RAG%20Evaluation%20Lab.png)

![Advanced retrieval comparison across seven configurations](Screenshots/6%20-%20Advanced%20RAG%20Techniques%20Comparison.png)

### 6. Group activity coverage

| Group | Implementation in Lab 5 |
|---|---|
| 1 — Hybrid Retrieval and Reranking | BM25, vector retrieval, RRF, Cross-Encoder reranking, and retrieval metrics are implemented. |
| 2 — Context-Aware / Hierarchical RAG | Not implemented. Ingestion uses fixed-size character chunks rather than section-based or parent-child retrieval. |
| 3 — Corrective and Evidence-Verified RAG | English queries can trigger one corrective retry on low Cross-Encoder confidence; if evidence remains weak, retrieved passages are removed. Without Cross-Encoder confidence, only empty retrieval triggers a retry. Sinhala/Tamil chat skips confidence-based filtering, and abstention accuracy is not separately benchmarked. |
| 4 — Knowledge Graph RAG | Programme, module, faculty/department, duration, credit, requirement, and explicit prerequisite facts can be extracted and retrieved. |
| 5 — Multilingual University RAG | English, Sinhala, and Tamil questions are evaluated through the Native-language embedding, Translated-query retrieval, and Cross-lingual RRF routes. All use the same embedding model; Recall@5 and MRR are exported for each route. |

## Repository Files and Running the Application

```text
Lab-05-Intelligent-University-Knowledge-Retrieval/
├── README.md
├── app.py
├── evaluation_datasets.py
├── hybrid_retrieval.py
├── ingest.py
├── rag_enhancements.py
├── rag_pipeline.py
├── requirements.txt
├── Screenshots/
├── data/
└── chroma_db/
```

After activating the environment, start the Streamlit app from the Lab 5 folder:

```powershell
streamlit run app.py
```

Streamlit uses port **8501** by default. To run the separate interactive command-line pipeline:

```powershell
python rag_pipeline.py
```

The CLI has a separate HyDE, hybrid/multi-hop retrieval, Cross-Encoder, compression, and Knowledge Graph pipeline. The Streamlit-only Sinhala/Tamil translation and Evaluation Lab are not exposed by the CLI.

## Results and Evidence

The screenshots show the chat interface, a Sinhala query example, advanced RAG controls, local PDF ingestion, document and chunk inspection, Knowledge Graph triplets, and the evaluation workflow. Generated answers are optional; enable answer generation to display them alongside reference answers.

The evaluation CSVs are small, document-specific datasets intended to demonstrate the comparison workflow. No aggregate experimental result CSV is included as a saved Lab 5 result; run the evaluation and export its results from the app to create one.

## Observations and Limitations

- Hybrid retrieval combines exact-term matching with semantic vector search, while reranking and corrective retry add extra processing and may increase latency.
- Retrieval metrics depend on accurate `supporting_documents` and `supporting_facts` labels. They measure retrieval, not whether a generated answer is factually correct.
- Sinhala and Tamil retrieval depends on the text extracted from the source PDF. Some legacy-font PDFs do not expose Sinhala as Unicode text; the chunks and embeddings then contain unusable text even if the PDF looks correct on screen.
- Cross-Encoder relevance checks are available for English queries. Sinhala/Tamil retrieval skips the English-focused Cross-Encoder, so it has no confidence score or confidence-based corrective filtering.
- ChromaDB retains indexed chunks separately from source PDFs. Removing a PDF directly from `data/` does not delete its indexed chunks; use the app's document-removal control to remove both.
- Group 5 compares original, translated, and fused query strategies with one embedding model; it does not compare embedding model families. English results also differ in Cross-Encoder use across routes. Reliable comparison requires verified Unicode text in the source PDF.

## Learning Outcomes

Through this laboratory, I learned how to:

- Build a local PDF question-answering application using LangChain, Ollama, ChromaDB, and Streamlit.
- Extract PDF text, split it into chunks, attach source metadata, and persist embeddings.
- Combine BM25 and vector retrieval with Reciprocal Rank Fusion.
- Apply Cross-Encoder reranking and corrective retrieval to improve evidence selection.
- Extract university entities and relationships into a NetworkX knowledge graph.
- Implement Sinhala/Tamil query detection, English search-term translation, and cross-lingual RRF.
- Compare original-query, translated-query, and fused hybrid retrieval with Recall@5 and MRR using the same embedding model.
- Evaluate document retrieval with Recall@5, MRR, and latency measurements.
- Inspect retrieved passages and graph facts to diagnose unsupported answers.
- Recognize that incorrect PDF text extraction and missing Unicode can make multilingual retrieval fail before embedding or generation begins.
- Distinguish retrieval metrics from answer-correctness evaluation and document the limitations of a small benchmark.
