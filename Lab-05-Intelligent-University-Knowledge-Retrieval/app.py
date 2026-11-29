import csv
import html
import io
import re
import time
import json
import hashlib
from html import escape as html_escape
import requests
import numpy as np
import networkx as nx
import fitz  # PyMuPDF
import streamlit as st
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Import core ingestion functions from your ingest.py
from ingest import (
    ingest_pdf,
    list_documents,
    rebuild_knowledge_graph,
    DATA_DIR,
    DB_PATH,
    COLLECTION,
)

# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings, OllamaLLM
# pyrefly: ignore[missing-import]
from langchain_core.prompts import PromptTemplate
# pyrefly: ignore[missing-import]
from langchain_core.documents import Document
# pyrefly: ignore[missing-import]
from sentence_transformers import CrossEncoder
from hybrid_retrieval import (
    BM25Index,
    reciprocal_rank_fusion,
    retrieval_metrics,
)
from rag_enhancements import (
    detect_query_language,
    retrieval_confidence,
    should_retry_retrieval,
)
from evaluation_datasets import (
    delete_evaluation_dataset,
    load_evaluation_datasets,
    save_evaluation_dataset,
)

# -----------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="University Document AI Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_LLMS = ["llama3.2:3b", "llama3.1:latest", "llama3:latest"]
GRAPH_PATH = DB_PATH / "knowledge_graph.graphml"
EVALUATION_DATASET_DIR = DB_PATH / "evaluation_datasets"
CHAT_HISTORY_PATH = DB_PATH / "chat_history.json"


def load_chat_history() -> List[Dict[str, Any]]:
    if not CHAT_HISTORY_PATH.exists():
        return []

    try:
        messages = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Saved chat history is not valid JSON: {exc}") from exc

    if not isinstance(messages, list):
        raise ValueError("Saved chat history must contain a list of messages.")
    for index, message in enumerate(messages, start=1):
        if (
            not isinstance(message, dict)
            or message.get("role") not in {"user", "assistant"}
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"Saved chat history contains an invalid message at item {index}.")
    return messages


def save_chat_history(messages: List[Dict[str, Any]]) -> bool:
    try:
        CHAT_HISTORY_PATH.write_text(
            json.dumps(messages, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except (OSError, TypeError) as exc:
        st.error(f"Could not save chat history: {exc}")
        return False
    return True

if "theme" not in st.session_state:
    st.session_state.theme = "light"

if "messages" not in st.session_state:
    try:
        st.session_state.messages = load_chat_history()
    except (OSError, ValueError) as exc:
        st.error(f"Could not restore saved chat history: {exc}")
        st.session_state.messages = []
elif st.session_state.messages and not CHAT_HISTORY_PATH.exists():
    save_chat_history(st.session_state.messages)

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if "active_view" not in st.session_state:
    st.session_state.active_view = "💬 AI Chat"

if "evaluation_results" not in st.session_state:
    st.session_state.evaluation_results = []

if "evaluation_upload_version" not in st.session_state:
    st.session_state.evaluation_upload_version = 0


# -----------------------------------------------------------------------------
# 2. CACHED RESOURCES (ELIMINATES UI FREEZING & RELOAD LATENCY)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_vectorstore() -> Chroma:
    """Load OllamaEmbeddings and ChromaDB once and keep in memory."""
    DB_PATH.mkdir(parents=True, exist_ok=True)
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH),
    )


@st.cache_resource(show_spinner=False)
def get_cached_reranker():
    """Load the Cross-Encoder reranker model once into RAM."""
    try:
        return CrossEncoder(RERANKER_MODEL)
    except Exception:
        return None


@st.cache_data(ttl=30, show_spinner=False)
def get_ollama_status_and_models() -> Tuple[bool, List[str]]:
    """Check Ollama availability without making the Streamlit UI block indefinitely."""
    try:
        res = requests.get("http://localhost:11434/api/tags", timeout=2.0)
        if res.status_code == 200:
            models = [
                m.get("name", "")
                for m in res.json().get("models", [])
                if "embed" not in m.get("name", "").lower()
            ]
            ordered = [m for m in DEFAULT_LLMS if m in models] + [
                m for m in models if m not in DEFAULT_LLMS
            ]
            return True, ordered if ordered else DEFAULT_LLMS
    except Exception:
        pass
    return False, DEFAULT_LLMS


@st.cache_data(show_spinner=False)
def get_indexed_stats_cached() -> Tuple[int, Dict[str, int]]:
    """
    Permanently cached vector DB stats. Only cleared when a file is uploaded or deleted,
    preventing ChromaDB from being queried on every button click or slider move.
    """
    try:
        vs = get_cached_vectorstore()
        total_chunks = vs._collection.count()
        if total_chunks == 0:
            return 0, {}

        data = vs._collection.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        file_counts: Dict[str, int] = {}
        for meta in metadatas:
            if meta and "filename" in meta:
                fname = meta["filename"]
                file_counts[fname] = file_counts.get(fname, 0) + 1
        return total_chunks, file_counts
    except Exception:
        return 0, {}


@st.cache_data(show_spinner=False)
def get_cached_knowledge_graph_stats() -> Tuple[int, int, List[Dict[str, str]]]:
    """Load NetworkX Knowledge Graph stats and triplets without blocking the UI."""
    if not GRAPH_PATH.exists():
        return 0, 0, []
    try:
        G = nx.read_graphml(str(GRAPH_PATH))
        triplets = []
        for u, v, data in G.edges(data=True):
            label = data.get("label", "RELATED_TO")
            source_data = G.nodes[u]
            target_data = G.nodes[v]

            def display_name(node_id: str, node_data: Dict[str, Any]) -> str:
                name = str(node_data.get("name") or node_id)
                if node_data.get("type") == "Module":
                    code = str(node_data.get("code") or node_id)
                    return f"{code} - {name}" if name != code else code
                return name

            triplets.append(
                {
                    "source": str(u),
                    "source_name": display_name(str(u), source_data),
                    "source_type": str(source_data.get("type", "")),
                    "source_aliases": str(source_data.get("aliases", "")),
                    "relation": str(label),
                    "target": str(v),
                    "target_name": display_name(str(v), target_data),
                    "target_type": str(target_data.get("type", "")),
                    "target_aliases": str(target_data.get("aliases", "")),
                    "source_code": str(source_data.get("code", "")),
                    "target_code": str(target_data.get("code", "")),
                    "module_type": str(data.get("module_type", "")),
                    "credits": str(data.get("credits", "")),
                    "file_hash": str(data.get("file_hash", "")),
                    "source_file": str(data.get("source_file", "")),
                    "page": str(data.get("page", "")),
                }
            )
        return G.number_of_nodes(), G.number_of_edges(), triplets
    except Exception:
        return 0, 0, []


@st.cache_resource(show_spinner=False)
def get_cached_lexical_index(selected_doc: str, total_chunks: int):
    """
    Pre-computes and caches a BM25 index instead of rebuilding it per query.
    """
    if total_chunks == 0:
        return None, [], []
    try:
        vs = get_cached_vectorstore()
        where_filter = (
            {"filename": selected_doc}
            if selected_doc != "All Indexed Documents"
            else None
        )
        all_data = vs.get(where=where_filter, include=["documents", "metadatas"])
        corpus_texts = all_data.get("documents", [])
        corpus_metas = all_data.get("metadatas", [])
        if not corpus_texts:
            return None, [], []

        return BM25Index(corpus_texts), corpus_texts, corpus_metas
    except Exception:
        return None, [], []


def clear_all_data_caches():
    """Clear cached stats whenever documents are added or removed."""
    get_indexed_stats_cached.clear()
    get_cached_knowledge_graph_stats.clear()
    get_cached_lexical_index.clear()


def _document_key(document: Document) -> tuple[str, int, int]:
    return (
        str(document.metadata.get("file_hash", "")),
        int(document.metadata.get("page", 0)),
        hash(document.page_content),
    )


def retrieve_hybrid_candidates(
    queries: List[str],
    vectorstore: Chroma,
    bm25_index: BM25Index | None,
    corpus_texts: List[str],
    corpus_metas: List[Dict[str, Any]],
    dense_k: int = 6,
    fetch_k: int = 16,
    selected_doc: str = "All Indexed Documents",
    candidate_limit: int = 10,
) -> List[Document]:
    """Run dense MMR and BM25 retrieval and fuse their rankings with RRF."""
    search_kwargs: Dict[str, Any] = {"k": dense_k, "fetch_k": fetch_k}
    if selected_doc != "All Indexed Documents":
        search_kwargs["filter"] = {"filename": selected_doc}

    dense_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs=search_kwargs,
    )
    rankings: List[List[Document]] = []

    for query in queries[:4]:
        try:
            rankings.append(dense_retriever.invoke(query))
        except Exception:
            continue

        if bm25_index is not None:
            lexical_docs = [
                Document(
                    page_content=corpus_texts[index],
                    metadata=corpus_metas[index] or {},
                )
                for index in bm25_index.rank(query, limit=8)
            ]
            rankings.append(lexical_docs)

    fused_docs = reciprocal_rank_fusion(rankings, key=_document_key)
    return fused_docs[:candidate_limit]


class LocalPDFUploadAdapter:
    """Wraps a local PDF Path object so it works with ingest.py's ingest_pdf()."""
    def __init__(self, path: Path):
        self.path = path
        self.name = path.name
        self._bytes = path.read_bytes()

    def getvalue(self) -> bytes:
        return self._bytes


def sync_local_data_folder() -> List[str]:
    """Index any PDF sitting in data/ that has not yet been indexed into Chroma."""
    pdf_files = list_documents()
    results = []
    vs = get_cached_vectorstore()

    for pdf_path in pdf_files:
        try:
            raw_bytes = pdf_path.read_bytes()
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            existing = vs.get(where={"file_hash": file_hash}, limit=1)
            if not existing.get("ids"):
                adapter = LocalPDFUploadAdapter(pdf_path)
                msg = ingest_pdf(adapter)
                if not pdf_path.name.startswith(file_hash[:12]):
                    pdf_path.unlink(missing_ok=True)
                results.append(msg)
        except Exception as e:
            results.append(f"Skipped {pdf_path.name}: {e}")

    if results:
        clear_all_data_caches()
    return results


def remove_file_from_knowledge_graph(file_hashes: List[str]):
    """Remove nodes and edges belonging to deleted files from knowledge_graph.graphml."""
    if not GRAPH_PATH.exists() or not file_hashes:
        return
    try:
        G = nx.read_graphml(str(GRAPH_PATH))
        hash_set = set(file_hashes)
        edges_to_remove = [
            (u, v)
            for u, v, d in G.edges(data=True)
            if d.get("source_file") in hash_set
        ]
        G.remove_edges_from(edges_to_remove)
        nodes_to_remove = [
            n
            for n, d in G.nodes(data=True)
            if d.get("source_file") in hash_set and G.degree(n) == 0
        ]
        G.remove_nodes_from(nodes_to_remove)
        nx.write_graphml(G, str(GRAPH_PATH))
    except Exception:
        pass


# -----------------------------------------------------------------------------
# 3. ZERO-FLICKER THEME ENGINE & FIXED CHATBOT LAYOUT CSS
# -----------------------------------------------------------------------------
def inject_custom_css(theme: str):
    if theme == "dark":
        p = {
            "bg_main": "#0F172A",
            "bg_sec": "#111827",
            "bg_card": "#1E293B",
            "bg_hover": "#334155",
            "text_pri": "#F8FAFC",
            "text_sec": "#94A3B8",
            "accent": "#818CF8",
            "accent_soft": "rgba(129, 140, 248, 0.16)",
            "kg_accent": "#2DD4BF",
            "kg_soft": "rgba(45, 212, 191, 0.16)",
            "border": "#334155",
            "shadow": "0 8px 28px rgba(2, 6, 23, 0.38)",
            "code_bg": "#111827",
            "color_scheme": "dark",
            "dataframe_filter": "invert(0.88) hue-rotate(180deg)",
        }
    else:
        p = {
            "bg_main": "#F8FAFC",
            "bg_sec": "#EEF2FF",
            "bg_card": "#FFFFFF",
            "bg_hover": "#E0E7FF",
            "text_pri": "#1E293B",
            "text_sec": "#64748B",
            "accent": "#4F46E5",
            "accent_soft": "rgba(79, 70, 229, 0.12)",
            "kg_accent": "#0D9488",
            "kg_soft": "rgba(13, 148, 136, 0.12)",
            "border": "#E2E8F0",
            "shadow": "0 6px 24px rgba(79, 70, 229, 0.08)",
            "code_bg": "#F1F5F9",
            "color_scheme": "light",
            "dataframe_filter": "none",
        }

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {{
            color-scheme: {p["color_scheme"]};
            --bg-main: {p["bg_main"]};
            --bg-sec: {p["bg_sec"]};
            --bg-card: {p["bg_card"]};
            --bg-hover: {p["bg_hover"]};
            --text-pri: {p["text_pri"]};
            --text-sec: {p["text_sec"]};
            --accent: {p["accent"]};
            --accent-soft: {p["accent_soft"]};
            --kg-accent: {p["kg_accent"]};
            --kg-soft: {p["kg_soft"]};
            --border: {p["border"]};
            --shadow: {p["shadow"]};
            --code-bg: {p["code_bg"]};
        }}

        /* Prevent Streamlit from dimming/blackening the screen during updates */
        [data-stale="true"],
        div[data-testid="stAppViewBlockContainer"] *,
        .stApp [data-testid="stVerticalBlock"] {{
            opacity: 1 !important;
            transition: none !important;
            filter: none !important;
        }}

        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes pulseDot {{
            0%, 100% {{ transform: scale(1); opacity: 1; }}
            50% {{ transform: scale(1.25); opacity: 0.65; }}
        }}

        .stApp {{
            background-color: var(--bg-main) !important;
            color: var(--text-pri) !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        html, body, [data-testid="stAppViewContainer"],
        [data-testid="stMain"], [data-testid="stHeader"],
        [data-testid="stBottom"] {{
            background-color: var(--bg-main) !important;
            color: var(--text-pri) !important;
        }}

        [data-testid="stBottom"] > div {{
            background-color: var(--bg-main) !important;
        }}

        section[data-testid="stSidebar"] {{
            background-color: var(--bg-sec) !important;
            border-right: 1px solid var(--border) !important;
        }}

        section[data-testid="stSidebar"] > div:first-child {{
            background-color: var(--bg-sec) !important;
        }}

        section[data-testid="stSidebar"] * {{
            color: var(--text-pri) !important;
        }}

        .stApp :where(h1, h2, h3, h4, h5, p, span, label, small, strong, li) {{
            color: var(--text-pri) !important;
        }}

        input, textarea, [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
            border-color: var(--border) !important;
        }}

        [data-testid="stSelectbox"] [role="group"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
            border-color: var(--border) !important;
        }}

        input::placeholder, textarea::placeholder {{
            color: var(--text-sec) !important;
        }}

        [data-baseweb="popover"], [data-baseweb="menu"],
        [role="listbox"], [role="option"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
        }}

        [data-baseweb="menu"] li:hover,
        [role="option"]:hover {{
            background-color: var(--bg-hover) !important;
        }}

        [data-testid="stFileUploaderDropzone"] {{
            background-color: var(--bg-card) !important;
            border: 1px dashed var(--border) !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stWidgetLabel"],
        [data-testid="stFileUploaderDropzone"] span {{
            color: var(--text-pri) !important;
        }}

        [data-testid="stFileChip"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            color: var(--text-pri) !important;
        }}

        [data-testid="stFileChip"] * {{
            color: var(--text-pri) !important;
        }}

        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stDownloadButton"] button {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
            border: 1px solid var(--border) !important;
        }}

        [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid="stDownloadButton"] button:hover {{
            background-color: var(--accent-soft) !important;
            border-color: var(--accent) !important;
        }}

        [data-testid="stAlertContainer"] {{
            color: var(--text-pri) !important;
        }}

        [data-testid="stAlertContainer"] * {{
            color: var(--text-pri) !important;
        }}

        [data-testid="stExpander"] summary {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            color: var(--text-pri) !important;
        }}

        [data-testid="stExpanderDetails"] {{
            background-color: var(--bg-card) !important;
            border-color: var(--border) !important;
        }}

        [data-testid="stSlider"] div[style*="left:"] {{
            background-color: var(--accent) !important;
        }}

        [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{
            background-color: var(--accent) !important;
        }}

        [data-testid="stCheckbox"] label[data-selected="false"] > div:first-of-type {{
            background-color: var(--bg-hover) !important;
        }}

        [data-testid="stCheckbox"] label > div:first-of-type > div {{
            background-color: var(--bg-card) !important;
        }}

        [data-testid="stElementToolbarButtonContainer"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            color: var(--text-pri) !important;
        }}

        [data-testid="stBaseButton-elementToolbar"] {{
            background-color: transparent !important;
            color: var(--text-pri) !important;
        }}

        .stDataFrameGlideDataEditor {{
            --gdg-accent-color: var(--accent) !important;
            --gdg-accent-fg: var(--text-pri) !important;
            --gdg-accent-light: var(--accent-soft) !important;
            --gdg-text-dark: var(--text-pri) !important;
            --gdg-text-medium: var(--text-sec) !important;
            --gdg-text-light: var(--text-sec) !important;
            --gdg-text-bubble: var(--text-sec) !important;
            --gdg-bg-icon-header: var(--text-sec) !important;
            --gdg-fg-icon-header: var(--text-pri) !important;
            --gdg-text-header: var(--text-sec) !important;
            --gdg-text-group-header: var(--text-sec) !important;
            --gdg-bg-group-header: var(--bg-sec) !important;
            --gdg-bg-group-header-hovered: var(--bg-hover) !important;
            --gdg-text-header-selected: var(--text-pri) !important;
            --gdg-bg-cell: var(--bg-card) !important;
            --gdg-bg-cell-medium: var(--bg-card) !important;
            --gdg-bg-header: var(--bg-sec) !important;
            --gdg-bg-header-has-focus: var(--bg-hover) !important;
            --gdg-bg-header-hovered: var(--bg-hover) !important;
            --gdg-bg-bubble: var(--bg-hover) !important;
            --gdg-bg-bubble-selected: var(--accent-soft) !important;
            --gdg-bg-search-result: var(--accent-soft) !important;
            --gdg-border-color: var(--border) !important;
            --gdg-horizontal-border-color: var(--border) !important;
            --gdg-link-color: var(--accent) !important;
            --gdg-resize-indicator-color: var(--accent) !important;
        }}

        .stDataFrame canvas {{
            filter: {p["dataframe_filter"]} !important;
        }}

        [role="radiogroup"] [role="radio"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
            border-color: var(--border) !important;
        }}

        [role="radiogroup"] [role="radio"][aria-checked="true"] {{
            background-color: var(--accent-soft) !important;
            color: var(--accent) !important;
            border-color: var(--accent) !important;
        }}

        code, pre {{
            font-family: 'JetBrains Mono', monospace !important;
            background-color: var(--code-bg) !important;
            border-radius: 6px;
        }}

        .pdf-extracted-text {{
            height: 600px;
            overflow: auto;
            padding: 0.75rem;
            color: var(--text-pri);
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 8px;
            font: 0.85rem/1.5 'JetBrains Mono', monospace;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }}

        .pdf-extracted-text mark {{
            background-color: #FACC15;
            color: #111827;
            border-radius: 3px;
            padding: 0 2px;
        }}

        .hero-header {{
            background: linear-gradient(125deg, var(--bg-card), var(--bg-sec));
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1.15rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: var(--shadow);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}

        .hero-title {{
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .hero-subtitle {{
            color: var(--text-sec) !important;
            font-size: 0.82rem;
            margin-top: 2px;
        }}

        .status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background: var(--bg-sec);
            border: 1px solid var(--border);
        }}

        .dot-online {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #10B981;
            animation: pulseDot 2s infinite ease-in-out;
        }}

        .dot-offline {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #EF4444;
        }}

        div[data-testid="stChatMessage"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 12px !important;
            padding: 0.95rem 1.2rem !important;
            margin-bottom: 0.75rem !important;
            box-shadow: var(--shadow);
            animation: fadeIn 0.2s ease-out;
        }}

        div[data-testid="stChatInput"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px !important;
            box-shadow: var(--shadow) !important;
        }}

        [data-testid="stChatInput"] > div {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
        }}

        div[data-testid="stChatInput"]:focus-within {{
            border-color: var(--accent) !important;
        }}

        .glass-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.65rem;
            box-shadow: var(--shadow);
        }}

        .citation-badge {{
            display: inline-block;
            background: var(--accent-soft);
            color: var(--accent) !important;
            border: 1px solid var(--accent);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.73rem;
            font-weight: 600;
            margin-right: 6px;
            margin-bottom: 4px;
        }}

        .kg-badge {{
            display: inline-block;
            background: var(--kg-soft);
            color: var(--kg-accent) !important;
            border: 1px solid var(--kg-accent);
            border-radius: 6px;
            padding: 2px 8px;
            font-size: 0.73rem;
            font-weight: 600;
            margin-right: 6px;
            margin-bottom: 4px;
        }}

        .telemetry-bar {{
            font-size: 0.76rem;
            color: var(--text-sec) !important;
            margin-top: 0.5rem;
            padding-top: 0.45rem;
            border-top: 1px dashed var(--border);
            display: flex;
            flex-wrap: wrap;
            gap: 14px;
        }}

        [data-testid="stMetric"] {{
            background: var(--bg-card) !important;
            border: 1px solid var(--border) !important;
            border-radius: 14px !important;
            color: var(--text-pri) !important;
            padding: 0.9rem 1rem !important;
            box-shadow: var(--shadow) !important;
        }}

        [data-testid="stMetricValue"] {{
            color: var(--text-pri) !important;
        }}

        [data-testid="stMetricLabel"] p {{
            color: var(--text-sec) !important;
            font-weight: 600;
        }}

        .eval-banner {{
            background: linear-gradient(125deg, var(--accent-soft), var(--bg-card));
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1.25rem 1.5rem;
            margin: 0.75rem 0 1rem;
        }}

        .eval-banner p {{
            color: var(--text-sec) !important;
            margin-bottom: 0;
        }}

        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-pri) !important;
            border: 1px solid var(--border) !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
        }}

        [data-testid="stBaseButton-secondary"]:hover {{
            border-color: var(--accent) !important;
            background-color: var(--accent-soft) !important;
        }}

        [data-testid="stBaseButton-primary"] {{
            background-color: var(--accent) !important;
            color: #FFFFFF !important;
            border-color: var(--accent) !important;
        }}

        [data-testid="stBaseButton-primary"]:hover {{
            background-color: var(--accent) !important;
            filter: brightness(1.08);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_custom_css(st.session_state.theme)


# -----------------------------------------------------------------------------
# 4. KNOWLEDGE GRAPH & ADVANCED RAG RETRIEVAL ENGINE
# -----------------------------------------------------------------------------
def retrieve_knowledge_graph_facts(query: str, max_facts: int = 6) -> List[str]:
    """
    Search the cached NetworkX knowledge graph for entities mentioned in the query
    and return 1-hop and 2-hop relational triplets.
    """
    _, _, triplets = get_cached_knowledge_graph_stats()
    if not triplets:
        return []

    query_words = {word.casefold() for word in re.findall(r"\w+", query)}
    if not query_words:
        return []

    query_normalized = " ".join(re.findall(r"[a-z0-9]+", query.casefold()))
    generic_terms = {
        "a", "an", "and", "are", "as", "at", "bachelor", "bsc", "by",
        "does", "for", "from", "hons", "in", "is", "it",
        "list", "module", "modules", "of", "offered", "offers", "programme",
        "program", "the", "what", "which", "who", "year",
    }

    def matches_entity(name: str, aliases: str, code: str = "") -> bool:
        normalized_code = " ".join(
            re.findall(r"[a-z0-9]+", code.casefold())
        )
        if normalized_code and normalized_code in query_normalized:
            return True
        for candidate in [name, *aliases.split("|")]:
            normalized = " ".join(
                re.findall(r"[a-z0-9]+", candidate.casefold())
            )
            if normalized and normalized in query_normalized:
                return True
            terms = {
                term
                for term in re.findall(r"[a-z0-9]+", candidate.casefold())
                if term not in generic_terms
            }
            if terms and terms.issubset(query_words):
                return True
        return False

    matched_entities = set()
    matched_entity_types: Dict[str, str] = {}
    for triplet in triplets:
        if matches_entity(
            triplet["source_name"],
            triplet["source_aliases"],
            triplet["source_code"],
        ):
            matched_entities.add(triplet["source"])
            matched_entity_types[triplet["source"]] = triplet["source_type"]
        if matches_entity(
            triplet["target_name"],
            triplet["target_aliases"],
            triplet["target_code"],
        ):
            matched_entities.add(triplet["target"])
            matched_entity_types[triplet["target"]] = triplet["target_type"]
    if not matched_entities:
        return []
    primary_entities = {
        entity_id
        for entity_id in matched_entities
        if matched_entity_types.get(entity_id)
        not in {"ModuleType", "CreditValue", "Duration"}
    }
    if primary_entities:
        matched_entities = primary_entities
    matched_programmes = {
        entity_id
        for entity_id in matched_entities
        if matched_entity_types.get(entity_id) == "Programme"
    }

    direct = [
        triplet
        for triplet in triplets
        if triplet["source"] in matched_entities
        or triplet["target"] in matched_entities
    ]
    if matched_programmes:
        direct = [
            triplet
            for triplet in direct
            if triplet["relation"] != "OFFERS"
            or triplet["source"] in matched_programmes
        ]
    requested_module_types = [
        module_type
        for module_type in ("core", "elective")
        if re.search(rf"\b{module_type}\b", query.casefold())
    ]
    requested_module_type = (
        requested_module_types[0] if len(requested_module_types) == 1 else ""
    )
    if requested_module_type:
        direct = [
            triplet
            for triplet in direct
            if triplet["relation"] != "OFFERS"
            or triplet["module_type"].casefold() == requested_module_type
        ]
    relation_preference = []
    if "prerequisite" in query.casefold() or "required before" in query.casefold():
        relation_preference.append("REQUIRES")
    if "faculty" in query.casefold() or "department" in query.casefold():
        relation_preference.append("OFFERED_BY")
    if (
        "module" in query.casefold()
        or "subject" in query.casefold()
        or requested_module_types
    ):
        relation_preference.append("OFFERS")
    if "duration" in query.casefold() or "years" in query.casefold():
        relation_preference.append("HAS_DURATION")
    if "credit" in query.casefold():
        relation_preference.append("HAS_CREDITS")

    connected_entities = {
        endpoint
        for triplet in direct
        for endpoint in (triplet["source"], triplet["target"])
    }
    direct_relations = {triplet["relation"] for triplet in direct}
    missing_relations = set(relation_preference) - direct_relations
    second_hop = [
        triplet
        for triplet in triplets
        if triplet not in direct
        and triplet["relation"] in missing_relations
        and (
            triplet["source"] in connected_entities
            or triplet["target"] in connected_entities
        )
    ]

    term_frequency: Dict[str, int] = {}
    seen_entities = set()
    for triplet in triplets:
        for entity_id, name in (
            (triplet["source"], triplet["source_name"]),
            (triplet["target"], triplet["target_name"]),
        ):
            if entity_id in seen_entities:
                continue
            seen_entities.add(entity_id)
            for term in set(re.findall(r"[a-z0-9]+", name.casefold())):
                term_frequency[term] = term_frequency.get(term, 0) + 1

    def rank_triplet(triplet: Dict[str, str]) -> tuple[int, float, str]:
        try:
            preference = relation_preference.index(triplet["relation"])
        except ValueError:
            preference = len(relation_preference)
        entity_terms = re.findall(
            r"[a-z0-9]+", triplet["target_name"].casefold()
        )
        relevance = sum(
            1 / term_frequency.get(term, 1)
            for term in entity_terms
            if term in query_words and term not in generic_terms
        )
        return preference, -relevance, triplet["target_name"].casefold()

    ordered = sorted(direct, key=rank_triplet) + sorted(
        second_hop, key=rank_triplet
    )
    fact_strings = []
    for triplet in ordered:
        relation = triplet["relation"]
        if relation == "OFFERS" and triplet["module_type"]:
            relation = f"OFFERS ({triplet['module_type'].title()})"
        fact = (
            f"[{triplet['source_name']}] --({relation})--> "
            f"[{triplet['target_name']}]"
        )
        if fact not in fact_strings:
            fact_strings.append(fact)
        if len(fact_strings) >= max_facts:
            break
    return fact_strings


def knowledge_graph_fact_metrics(
    retrieved_facts: List[str],
    supporting_facts: List[str],
    k: int = 5,
) -> tuple[float | None, float | None]:
    if not supporting_facts:
        return None, None

    def normalize_fact(fact: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", fact.casefold()))

    expected = {
        normalize_fact(fact)
        for fact in supporting_facts
        if normalize_fact(fact)
    }
    if not expected:
        return None, None

    ranked = [normalize_fact(fact) for fact in retrieved_facts[:k]]
    matched = set(ranked) & expected
    recall = len(matched) / len(expected)
    reciprocal_rank = next(
        (1 / rank for rank, fact in enumerate(ranked, start=1) if fact in expected),
        0.0,
    )
    return recall, reciprocal_rank


def run_advanced_rag_stream(
    query: str,
    model_name: str,
    top_k: int,
    temperature: float,
    selected_doc: str,
    use_hyde: bool,
    use_multihop: bool,
    use_reranker: bool,
    use_compression: bool,
    use_kg: bool,
    use_corrective: bool,
    use_multilingual: bool,
    total_chunks_count: int,
    status_container=None,
):
    """
    Executes the 5-stage Hybrid & Knowledge Graph RAG Pipeline:
      1. Query Expansion + HyDE (Hypothetical Document Embeddings)
      2. Multi-Hop Hybrid Retrieval (Dense MMR + Cached BM25 via RRF)
      3. Cross-Encoder Reranking
      4. Contextual Sentence Compression
      4.5. Knowledge Graph Traversal (NetworkX Triplets)
      5. Streaming LLM Response Generation
    """
    t0 = time.perf_counter()
    vectorstore = get_cached_vectorstore()
    cross_encoder = get_cached_reranker() if use_reranker else None
    llm = OllamaLLM(model=model_name, temperature=temperature)

    trace_info: Dict[str, Any] = {
        "expanded_queries": [query],
        "query_language": None,
        "translated_query": None,
        "retry_count": 0,
        "retry_query": None,
        "retrieval_confidence": None,
        "hop2_codes": [],
        "candidates_count": 0,
        "final_count": 0,
        "graph_facts": [],
    }

    # --- STAGE 1: QUERY EXPANSION & HyDE (UNIVERSITY DOCUMENT PROMPT) ---
    search_queries = [query]
    retrieval_question = query
    query_language = detect_query_language(query)
    if use_multilingual and query_language:
        if status_container:
            status_container.write(
                f"🌐 **Multilingual retrieval:** Translating {query_language} query to English..."
            )
        translation_prompt = PromptTemplate.from_template(
            "Translate the following {language} question into concise English search terms. "
            "Preserve module codes, names, and numbers exactly. Return only the English translation.\n\n"
            "Question: {question}"
        )
        translated_query = str(
            llm.invoke(
                translation_prompt.format(language=query_language, question=query)
            )
        ).strip().strip('"')
        if not translated_query:
            raise ValueError(f"Could not translate the {query_language} question.")
        retrieval_question = translated_query
        search_queries.append(translated_query)
        trace_info["query_language"] = query_language
        trace_info["translated_query"] = translated_query

    if use_hyde:
        if status_container:
            status_container.write("🪄 **Stage 1:** Generating HyDE hypothetical passage & sub-queries...")
        hyde_prompt = (
            "You are an expert university-document search optimizer.\n"
            "Given the user's question below, write 2 short search queries targeting key names, module codes, requirements, or facts, "
            "and 1 concise hypothetical passage that would answer it.\n"
            f"Question: {retrieval_question}\n"
            "Format:\nQ1: <query>\nQ2: <query>\nHYDE: <sentence>"
        )
        try:
            fast_llm = OllamaLLM(model=model_name, temperature=0.1)
            raw_exp = fast_llm.invoke(hyde_prompt)
            for line in raw_exp.splitlines():
                line = line.strip()
                if line.upper().startswith(("Q1:", "Q2:", "HYDE:")):
                    val = line.split(":", 1)[1].strip()
                    if len(val) > 5:
                        search_queries.append(val)
        except Exception:
            pass
    trace_info["expanded_queries"] = search_queries[:4]

    # --- STAGE 2: HYBRID + MULTI-HOP RETRIEVAL ---
    if status_container:
        status_container.write("🕸️ **Stage 2:** Executing Hybrid RRF (Dense MMR + Cached BM25) & Multi-Hop lookup...")

    bm25_index, corpus_texts, corpus_metas = get_cached_lexical_index(
        selected_doc, total_chunks_count
    )

    def retrieve_candidates(queries: List[str]) -> List[Document]:
        return retrieve_hybrid_candidates(
            queries=queries,
            vectorstore=vectorstore,
            bm25_index=bm25_index,
            corpus_texts=corpus_texts,
            corpus_metas=corpus_metas,
            dense_k=max(top_k + 2, 6),
            fetch_k=max(top_k * 4, 16),
            selected_doc=selected_doc,
            candidate_limit=10,
        )

    candidates = retrieve_candidates(search_queries)

    # Multi-Hop (Hop 2): Follow up on discovered codes or capitalized proper nouns
    if use_multihop and candidates:
        hop1_text = " ".join(d.page_content for d in candidates[:3])
        found_codes = set(re.findall(r"\b[A-Z]{2}\d{3}(?:\.\d)?\b", hop1_text))
        query_codes = set(
            re.findall(r"\b[A-Z]{2}\d{3}(?:\.\d)?\b", retrieval_question.upper())
        )
        new_codes = list(found_codes - query_codes)[:3]
        if new_codes:
            trace_info["hop2_codes"] = new_codes
            hop2_q = f"{retrieval_question} {' '.join(new_codes)}"
            try:
                hop2_docs = vectorstore.similarity_search(hop2_q, k=3)
                candidate_keys = {
                    f"{candidate.metadata.get('file_hash', '')}_{candidate.metadata.get('page', 0)}_{hash(candidate.page_content)}"
                    for candidate in candidates
                }
                for doc in hop2_docs:
                    key = f"{doc.metadata.get('file_hash', '')}_{doc.metadata.get('page', 0)}_{hash(doc.page_content)}"
                    if key not in candidate_keys:
                        candidates.append(doc)
                        candidate_keys.add(key)
            except Exception:
                pass

    trace_info["candidates_count"] = len(candidates)

    # --- STAGE 3: CROSS-ENCODER RERANKING & CORRECTIVE CHECK ---
    def rerank_candidates(documents: List[Document]) -> tuple[List[Document], float | None]:
        if (
            use_reranker
            and cross_encoder is not None
            and documents
            and query_language is None
        ):
            pairs = [
                [retrieval_question, document.page_content]
                for document in documents
            ]
            scores = cross_encoder.predict(pairs)
            confidence = retrieval_confidence([float(score) for score in scores])
            scored = sorted(
                zip(documents, scores), key=lambda item: float(item[1]), reverse=True
            )
            reranked = []
            for document, score in scored[:top_k]:
                document.metadata["rerank_score"] = round(float(score), 3)
                reranked.append(document)
            return reranked, confidence
        return documents[:top_k], None

    if status_container and use_reranker and candidates:
        if query_language:
            status_container.write(
                "🎯 **Stage 3:** Keeping multilingual RRF order; the configured "
                "Cross-Encoder is English-focused and is skipped for Sinhala/Tamil."
            )
        else:
            status_container.write(
                f"🎯 **Stage 3:** Reranking {len(candidates)} candidate chunks with Cross-Encoder..."
            )
    reranked_docs, confidence = rerank_candidates(candidates)
    quality_failed = should_retry_retrieval(
        len(reranked_docs), confidence
    )
    trace_info["retrieval_confidence"] = confidence

    if use_corrective and quality_failed:
        if status_container:
            status_container.write(
                "🔁 **Corrective retrieval:** Evidence quality is low; rewriting the query and retrying..."
            )
        rewrite_prompt = PromptTemplate.from_template(
            "Rewrite the question as one concise English search query for a university handbook. "
            "Preserve exact names, module codes, and numbers. Return only the query.\n\n"
            "Question: {question}"
        )
        retry_query = str(
            llm.invoke(rewrite_prompt.format(question=retrieval_question))
        ).strip().strip('"')
        if not retry_query:
            raise ValueError("Corrective retrieval produced an empty search query.")

        trace_info["retry_count"] = 1
        trace_info["retry_query"] = retry_query
        retry_queries = list(dict.fromkeys(search_queries[:3] + [retry_query]))
        candidates = retrieve_candidates(retry_queries)
        reranked_docs, confidence = rerank_candidates(candidates)
        quality_failed = should_retry_retrieval(len(reranked_docs), confidence)
        trace_info["retrieval_confidence"] = confidence
        trace_info["candidates_count"] = len(candidates)

        if quality_failed:
            reranked_docs = []

    trace_info["retrieval_quality"] = (
        "low" if quality_failed else "acceptable"
    )

    # --- STAGE 4: CONTEXTUAL COMPRESSION ---
    if use_compression and reranked_docs and query_language is None:
        if status_container:
            status_container.write("✂️ **Stage 4:** Applying contextual sentence compression...")
        compressed_docs: List[Document] = []
        for d in reranked_docs:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", d.page_content)
                if len(s.strip()) > 15
            ]
            if len(sentences) <= 4 or cross_encoder is None:
                compressed_docs.append(d)
                continue
            try:
                s_pairs = [[retrieval_question, s] for s in sentences]
                s_scores = cross_encoder.predict(s_pairs)
                keep_n = max(3, int(len(sentences) * 0.65))
                keep_idx = sorted(np.argsort(s_scores)[::-1][:keep_n])
                compressed_text = " ".join(sentences[i] for i in keep_idx)
                compressed_docs.append(
                    Document(page_content=compressed_text, metadata=dict(d.metadata))
                )
            except Exception:
                compressed_docs.append(d)
        final_docs = compressed_docs
    else:
        if use_compression and reranked_docs and query_language:
            if status_container:
                status_container.write(
                    "✂️ **Stage 4:** Skipping English Cross-Encoder compression "
                    "for Sinhala/Tamil passages."
                )
        final_docs = reranked_docs

    # --- STAGE 4.5: KNOWLEDGE GRAPH RETRIEVAL ---
    graph_facts: List[str] = []
    if use_kg:
        if status_container:
            status_container.write("🧠 **Stage 4.5:** Traversing NetworkX Knowledge Graph for entity links...")
        graph_facts = retrieve_knowledge_graph_facts(retrieval_question)
        trace_info["graph_facts"] = graph_facts

    trace_info["final_count"] = len(final_docs)
    retrieval_time = time.perf_counter() - t0

    # --- STAGE 5: FORMAT PROMPT & STREAM RESPONSE ---
    context_blocks = []
    if graph_facts:
        kg_formatted = "\n".join(f"- {fact}" for fact in graph_facts)
        context_blocks.append(f"[KNOWLEDGE GRAPH FACTS]\n{kg_formatted}")

    for idx, doc in enumerate(final_docs, 1):
        fname = doc.metadata.get("filename", "Document")
        page = doc.metadata.get("page", 0) + 1
        score = doc.metadata.get("rerank_score", "N/A")
        context_blocks.append(
            f"[Source {idx}: {fname} | Page {page} | Score: {score}]\n{doc.page_content.strip()}"
        )

    context_text = (
        "\n\n---\n\n".join(context_blocks)
        if context_blocks
        else "No matching context found in the vector database."
    )

    prompt_template = PromptTemplate.from_template(
        "You are an expert university handbook and document analyst.\n"
        "Answer in the same language as the user's question, using ONLY the provided Context and Knowledge Graph Facts below.\n"
        "- Cite the source document and page number naturally when stating facts, requirements, module details, or rules (e.g., [Page X]).\n"
        "- Format lists, prerequisites, and technical details cleanly using Markdown.\n"
        "- If the answer is not present in the context, state clearly that the uploaded documents do not contain that information.\n\n"
        "Retrieved Context & Knowledge Graph:\n{context}\n\n"
        "Question: {question}\n\n"
        "Grounded Answer:"
    )

    final_prompt = prompt_template.format(
        context=context_text,
        question=query,
    )

    stream_gen = llm.stream(final_prompt)
    return stream_gen, final_docs, retrieval_time, trace_info


# -----------------------------------------------------------------------------
# 5. SIDEBAR: CONTROLS, ADVANCED RAG TOGGLES & DATA SYNC
# -----------------------------------------------------------------------------
ollama_ok, available_models = get_ollama_status_and_models()
total_chunks, doc_chunk_map = get_indexed_stats_cached()
kg_nodes, kg_edges, kg_triplets = get_cached_knowledge_graph_stats()

with st.sidebar:
    st.markdown("### ⚙️ Workspace Controls")

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        if st.button(
            "☀️ Light" if st.session_state.theme == "dark" else "🌙 Dark",
            use_container_width=True,
        ):
            st.session_state.theme = (
                "light" if st.session_state.theme == "dark" else "dark"
            )
            st.rerun()
    with t_col2:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            try:
                CHAT_HISTORY_PATH.unlink(missing_ok=True)
            except OSError as exc:
                st.error(f"Could not delete saved chat history: {exc}")
            else:
                st.session_state.messages = []
                st.rerun()

    st.divider()

    st.markdown("#### 🧠 Model & Scope")
    llm_model = st.selectbox(
        "Generation LLM (Ollama)",
        options=available_models,
        index=0,
        help="Automatically lists your installed Ollama models.",
    )

    doc_options = ["All Indexed Documents"] + sorted(list(doc_chunk_map.keys()))
    selected_doc_scope = st.selectbox(
        "🎯 Document Scope Filter",
        options=doc_options,
        index=0,
    )

    top_k_slider = st.slider("Retrieved Chunks (k)", min_value=2, max_value=8, value=4)
    temp_slider = st.slider(
        "Model Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05
    )

    st.divider()

    st.markdown("#### 🚀 Advanced RAG Modules")
    use_kg = st.toggle(
        "🧠 Knowledge Graph RAG",
        value=True,
        help="Traverses NetworkX entity triplets (.graphml) for multi-hop relationship grounding.",
    )
    use_reranker = st.toggle(
        "🎯 Cross-Encoder Reranking",
        value=True,
        help="Re-scores retrieved chunks using ms-marco-MiniLM CrossEncoder.",
    )
    use_multihop = st.toggle(
        "🕸️ Multi-Hop + Hybrid RRF",
        value=True,
        help="Combines dense MMR + cached BM25 and performs 2-hop entity lookup.",
    )
    use_compression = st.toggle(
        "✂️ Contextual Compression",
        value=False,
        help="Strips low-score sentences from chunks. Keep OFF for faster response times on large documents.",
    )
    use_hyde = st.toggle(
        "🪄 HyDE Query Expansion",
        value=False,
        help="Generates a hypothetical answer & sub-queries before searching (adds ~2s LLM latency).",
    )
    use_corrective = st.toggle(
        "🛟 Corrective Retrieval Retry",
        value=True,
        help="Checks reranker relevance and retries once with a rewritten query; abstains if evidence is still weak.",
    )
    use_multilingual = st.toggle(
        "🌐 Sinhala/Tamil Retrieval",
        value=True,
        help="Detects Sinhala or Tamil questions, translates them to English for retrieval, and answers in the question's language.",
    )

    st.divider()

    st.markdown("#### 📥 Quick Data Sync")
    if st.button("🔄 Sync Local `data/` Folder", use_container_width=True):
        with st.spinner("Indexing PDFs & extracting Knowledge Graph..."):
            synced = sync_local_data_folder()
            if synced:
                for m in synced:
                    if "Knowledge Graph extraction failed:" in m:
                        st.warning(m)
                    else:
                        st.success(m)
                st.rerun()
            else:
                st.toast("All PDFs in data/ are already indexed!", icon="✅")

    if st.session_state.messages:
        chat_export = json.dumps(st.session_state.messages, indent=2)
        st.download_button(
            "📤 Export Chat Log (.json)",
            data=chat_export,
            file_name="rag_chat_session.json",
            mime="application/json",
            use_container_width=True,
        )

    st.caption(
        f"📦 **Vector DB:** `{COLLECTION}`  \n"
        f"🧩 **Indexed Chunks:** `{total_chunks}`  \n"
        f"🕸️ **KG Graph:** `{kg_nodes} nodes · {kg_edges} edges`  \n"
        f"🔢 **Embeddings:** `{EMBEDDING_MODEL}`"
    )


# -----------------------------------------------------------------------------
# 6. TOP HERO HEADER & NON-JUMPING VIEW SWITCHER
# -----------------------------------------------------------------------------
status_dot = "dot-online" if ollama_ok else "dot-offline"
status_text = (
    f"Ollama Online · {llm_model}"
    if ollama_ok
    else "Ollama Offline (Run `ollama serve`)"
)

st.markdown(
    f"""
    <div class="hero-header">
        <div>
            <div class="hero-title">📚 University Document AI Assistant</div>
            <div class="hero-subtitle">
                Hybrid RAG, Corrective Retrieval &amp; Sinhala/Tamil Query Support
            </div>
        </div>
        <div class="status-pill">
            <span class="{status_dot}"></span>
            <span>{status_text}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

selected_view = st.segmented_control(
    "Workspace View",
    options=[
        "💬 AI Chat",
        "📊 RAG Evaluation Lab",
        "📖 Document & Knowledge Graph Explorer",
        "📥 Data Ingestion Hub",
    ],
    default=st.session_state.active_view,
    label_visibility="collapsed",
)
if selected_view and selected_view != st.session_state.active_view:
    st.session_state.active_view = selected_view
    st.rerun()


# =============================================================================
# VIEW 1: AI CHAT WORKSPACE (DOCKED INPUT & ZERO-FLICKER STREAMING)
# =============================================================================
if st.session_state.active_view == "💬 AI Chat":
    if total_chunks == 0:
        unindexed_local = list_documents()
        if unindexed_local:
            st.info(
                f"Found **{len(unindexed_local)} PDF(s)** in your `data/` folder ready to be indexed. "
                "Click **🔄 Sync Local `data/` Folder** in the sidebar to index them."
            )
        else:
            st.warning(
                "Your Chroma vector database is currently empty! Switch to **📥 Data Ingestion Hub** to upload a university handbook PDF."
            )

    chat_feed_container = st.container()

    with chat_feed_container:
        st.markdown("##### ✨ Suggested Questions (click to ask)")
        starters = [
            "What five computing awards does the handbook offer, and how long is each program?",
            "For the BSc in Management Information Systems (Special), what are the main modules and project or internship requirements?",
            "What are the distinctive subject areas and award projects in Software Engineering, Computer Science, and Computer Networks?",
            "What subjects, internship, and final-project requirements are listed for the BSc in Multimedia?",
        ]
        for start in range(0, len(starters), 2):
            columns = st.columns(2)
            for col, text in zip(columns, starters[start : start + 2]):
                with col:
                    if st.button(text, use_container_width=True):
                        st.session_state.pending_prompt = text
                        st.rerun()

        # Render existing conversation history
        for message in st.session_state.messages:
            with st.chat_message(
                message["role"],
                avatar="🧑‍💻" if message["role"] == "user" else "📚",
            ):
                st.markdown(message["content"])

                if message["role"] == "assistant" and (
                    message.get("sources") or message.get("graph_facts")
                ):
                    tel = message.get("telemetry", {})
                    kg_count = len(message.get("graph_facts", []))
                    st.markdown(
                        f"""
                        <div class="telemetry-bar">
                            <span>⚡ Retrieval: <b>{tel.get('retrieval_s', 0):.2f}s</b></span>
                            <span>⏱️ Total: <b>{tel.get('total_s', 0):.2f}s</b></span>
                            <span>🎯 Vector Chunks: <b>{tel.get('candidates', 0)} → {len(message.get('sources', []))}</b></span>
                            <span>🕸️ KG Facts: <b>{kg_count}</b></span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    with st.expander("🔍 View Verified Source Passages & Knowledge Graph Links"):
                        if message.get("graph_facts"):
                            st.markdown("**🕸️ Matched Knowledge Graph Triplets:**")
                            kg_html = "".join(
                                f"<span class='kg-badge'>{fact}</span>"
                                for fact in message["graph_facts"]
                            )
                            st.markdown(
                                f"<div style='margin-bottom:10px;'>{kg_html}</div>",
                                unsafe_allow_html=True,
                            )

                        for idx, src in enumerate(message.get("sources", []), 1):
                            score_badge = (
                                f"<span class='citation-badge'>🎯 Score: {src['score']}</span>"
                                if src.get("score") not in (None, "N/A")
                                else ""
                            )
                            st.markdown(
                                f"""
                                <div class="glass-card">
                                    <span class="citation-badge">Source {idx}</span>
                                    <span class="citation-badge">📄 {src['filename']}</span>
                                    <span class="citation-badge">📍 Page {src['page']}</span>
                                    {score_badge}
                                    <p style="margin-top: 8px; font-size: 0.85rem; line-height: 1.55;">
                                        {src['snippet']}
                                    </p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    # DOCKED BOTTOM CHAT INPUT
    typed_query = st.chat_input("Ask about your uploaded university handbook...")
    user_query = typed_query or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        save_chat_history(st.session_state.messages)

        with chat_feed_container:
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(user_query)

            with st.chat_message("assistant", avatar="📚"):
                if not ollama_ok:
                    st.error(
                        "Cannot connect to Ollama at http://localhost:11434. Please ensure Ollama is running."
                    )
                else:
                    try:
                        t_start = time.perf_counter()
                        with st.status(
                            "🧠 Running Hybrid + Knowledge Graph RAG Pipeline...",
                            expanded=False,
                        ) as status_box:
                            stream_gen, retrieved_docs, ret_time, trace_info = (
                                run_advanced_rag_stream(
                                    query=user_query,
                                    model_name=llm_model,
                                    top_k=top_k_slider,
                                    temperature=temp_slider,
                                    selected_doc=selected_doc_scope,
                                    use_hyde=use_hyde,
                                    use_multihop=use_multihop,
                                    use_reranker=use_reranker,
                                    use_compression=use_compression,
                                    use_kg=use_kg,
                                    use_corrective=use_corrective,
                                    use_multilingual=use_multilingual,
                                    total_chunks_count=total_chunks,
                                    status_container=status_box,
                                )
                            )
                            kg_matched = trace_info.get("graph_facts", [])
                            status_box.update(
                                label=(
                                    f"✅ Retrieved {len(retrieved_docs)} chunks & "
                                    f"{len(kg_matched)} KG facts in {ret_time:.2f}s"
                                ),
                                state="complete",
                                expanded=False,
                            )

                        full_response = st.write_stream(stream_gen)
                        total_time = time.perf_counter() - t_start

                        serialized_sources = []
                        for d in retrieved_docs:
                            serialized_sources.append(
                                {
                                    "filename": d.metadata.get("filename", "Unknown PDF"),
                                    "page": d.metadata.get("page", 0) + 1,
                                    "score": d.metadata.get("rerank_score", "N/A"),
                                    "snippet": d.page_content[:500] + "..."
                                    if len(d.page_content) > 500
                                    else d.page_content,
                                }
                            )

                        telemetry_data = {
                            "retrieval_s": ret_time,
                            "total_s": total_time,
                            "candidates": trace_info.get(
                                "candidates_count", len(serialized_sources)
                            ),
                            "retry_count": trace_info.get("retry_count", 0),
                            "retrieval_quality": trace_info.get(
                                "retrieval_quality", "unknown"
                            ),
                            "retrieval_confidence": trace_info.get(
                                "retrieval_confidence"
                            ),
                            "translated_query": trace_info.get("translated_query"),
                        }
                        confidence_value = telemetry_data["retrieval_confidence"]
                        confidence_label = (
                            f"{confidence_value:.0%}"
                            if confidence_value is not None
                            else "N/A"
                        )

                        if telemetry_data["retrieval_quality"] == "low":
                            st.warning(
                                "The retrieved passages did not meet the relevance threshold. "
                                + (
                                    "The corrective retry was exhausted, so no document passages were sent to the model."
                                    if use_corrective
                                    else "Corrective retry is disabled, so retrieved passages were retained."
                                )
                            )

                        if telemetry_data["translated_query"]:
                            st.caption(
                                f"English retrieval query: {telemetry_data['translated_query']}"
                            )

                        st.markdown(
                            f"""
                            <div class="telemetry-bar">
                                <span>⚡ Retrieval: <b>{ret_time:.2f}s</b></span>
                                <span>⏱️ Total: <b>{total_time:.2f}s</b></span>
                                <span>🎯 Vector Chunks: <b>{telemetry_data['candidates']} → {len(serialized_sources)}</b></span>
                                <span>🕸️ KG Facts: <b>{len(kg_matched)}</b></span>
                                <span>🛟 Retry: <b>{telemetry_data['retry_count']}</b></span>
                                <span>🔎 Retrieval: <b>{telemetry_data['retrieval_quality']}</b></span>
                                <span>📊 Confidence: <b>{confidence_label}</b></span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        if serialized_sources or kg_matched:
                            with st.expander(
                                "🔍 View Verified Source Passages & Knowledge Graph Links"
                            ):
                                if kg_matched:
                                    st.markdown("**🕸️ Matched Knowledge Graph Triplets:**")
                                    kg_html = "".join(
                                        f"<span class='kg-badge'>{html.escape(fact)}</span>"
                                        for fact in kg_matched
                                    )
                                    st.markdown(
                                        f"<div style='margin-bottom:10px;'>{kg_html}</div>",
                                        unsafe_allow_html=True,
                                    )

                                for idx, src in enumerate(serialized_sources, 1):
                                    score_badge = (
                                        f"<span class='citation-badge'>🎯 Score: {src['score']}</span>"
                                        if src.get("score") not in (None, "N/A")
                                        else ""
                                    )
                                    st.markdown(
                                        f"""
                                        <div class="glass-card">
                                            <span class="citation-badge">Source {idx}</span>
                                            <span class="citation-badge">📄 {src['filename']}</span>
                                            <span class="citation-badge">📍 Page {src['page']}</span>
                                            {score_badge}
                                            <p style="margin-top: 8px; font-size: 0.85rem; line-height: 1.55;">
                                                {src['snippet']}
                                            </p>
                                        </div>
                                        """,
                                        unsafe_allow_html=True,
                                    )

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": full_response,
                                "sources": serialized_sources,
                                "graph_facts": kg_matched,
                                "telemetry": telemetry_data,
                            }
                        )
                        save_chat_history(st.session_state.messages)

                    except Exception as e:
                        st.error(
                            f"Generation Error: {e}\n\nVerify `ollama pull {llm_model}` and `ollama pull {EMBEDDING_MODEL}` have completed."
                        )


# =============================================================================
# VIEW 2: GROUP 1 & GROUP 3 EVALUATION WORKSPACE
# =============================================================================
def render_evaluation_workspace():
    st.markdown(
        """
        <div class="eval-banner">
            <h2>📊 RAG Evaluation Lab</h2>
            <p>Compare basic vector retrieval with BM25 + vector fusion, reranking, and corrective retry.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **Quick start**
        1. Prepare 5–20 questions from your indexed PDFs.
        2. Add the expected answer and the exact PDF filename(s) that contain it.
        3. Upload the CSV and run the comparison.
        """
    )

    template = (
        "question,reference_answer,supporting_documents,supporting_facts\r\n"
    )
    st.download_button(
        "⬇️ Download CSV template",
        data=template,
        file_name="rag_evaluation_template.csv",
        mime="text/csv",
    )
    st.caption(
        "Separate multiple supporting PDF filenames with `|`. "
        "Supporting-document labels are required for document Recall@5 and MRR. "
        "Optionally provide exact Knowledge Graph triplets in `supporting_facts`, "
        "separated by `|`, to measure graph-fact Recall@5 and MRR. "
        "Triplets use `[source] --(RELATION)--> [target]`."
    )
    try:
        saved_datasets = load_evaluation_datasets(EVALUATION_DATASET_DIR)
    except (OSError, ValueError) as exc:
        saved_datasets = []
        st.error(f"Could not load saved evaluation CSVs: {exc}")

    uploaded_datasets = st.file_uploader(
        "Add evaluation question CSV file(s)",
        type=["csv"],
        accept_multiple_files=True,
        key=f"rag_evaluation_dataset_{st.session_state.evaluation_upload_version}",
        help="Uploaded CSVs are saved on this computer and remain available after refresh.",
    )
    if uploaded_datasets:
        try:
            for uploaded_dataset in uploaded_datasets:
                save_evaluation_dataset(
                    EVALUATION_DATASET_DIR,
                    uploaded_dataset.name,
                    uploaded_dataset.getvalue(),
                )
        except (OSError, ValueError) as exc:
            st.error(f"Could not save an evaluation CSV: {exc}")
        else:
            st.session_state.evaluation_upload_version += 1
            st.rerun()

    if saved_datasets:
        st.markdown("#### Saved evaluation CSV files")
        st.caption("These files are stored locally and remain available after refreshing the app.")
        for dataset in saved_datasets:
            with st.container(border=True):
                name_column, remove_column = st.columns([4, 1])
                name_column.markdown(f"**📄 {dataset.filename}**")
                if remove_column.button(
                    "🗑️ Remove",
                    key=f"remove_evaluation_dataset_{dataset.dataset_id}",
                ):
                    try:
                        delete_evaluation_dataset(
                            EVALUATION_DATASET_DIR,
                            dataset.dataset_id,
                        )
                    except (OSError, ValueError) as exc:
                        st.error(f"Could not remove {dataset.filename}: {exc}")
                    else:
                        if (
                            st.session_state.get("evaluation_active_dataset_id")
                            == dataset.dataset_id
                        ):
                            st.session_state.evaluation_results = []
                            st.session_state.pop(
                                "evaluation_active_dataset_id",
                                None,
                            )
                        st.session_state.pop("evaluation_dataset_selection", None)
                        st.rerun()

        datasets_by_id = {
            dataset.dataset_id: dataset for dataset in saved_datasets
        }
        selected_dataset_id = st.selectbox(
            "Dataset to evaluate",
            options=list(datasets_by_id),
            format_func=lambda dataset_id: datasets_by_id[dataset_id].filename,
            key="evaluation_dataset_selection",
        )
        selected_dataset = datasets_by_id[selected_dataset_id]
        if (
            st.session_state.get("evaluation_active_dataset_id")
            != selected_dataset_id
        ):
            st.session_state.evaluation_results = []
            st.session_state.evaluation_active_dataset_id = selected_dataset_id
    else:
        selected_dataset = None
        st.info("Upload one or more evaluation CSVs to get started.")

    dataset_rows: List[Dict[str, str]] = []
    dataset_error = None
    if selected_dataset is not None:
        try:
            decoded_csv = selected_dataset.path.read_bytes().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(decoded_csv))
            headers = {
                (header or "").strip().casefold(): header
                for header in (reader.fieldnames or [])
            }
            required_columns = {
                "question",
                "reference_answer",
                "supporting_documents",
            }
            missing_columns = required_columns - headers.keys()
            if missing_columns:
                raise ValueError(
                    "CSV is missing columns: " + ", ".join(sorted(missing_columns))
                )

            for row in reader:
                question = (row.get(headers["question"]) or "").strip()
                if not question:
                    continue
                dataset_rows.append(
                    {
                        "question": question,
                        "reference_answer": (
                            row.get(headers["reference_answer"]) or ""
                        ).strip(),
                        "supporting_documents": (
                            row.get(headers["supporting_documents"]) or ""
                        ).strip(),
                        "supporting_facts": (
                            row.get(headers.get("supporting_facts", "")) or ""
                        ).strip(),
                    }
                )
            if not dataset_rows:
                raise ValueError("The uploaded CSV contains no questions.")
        except (OSError, UnicodeDecodeError, csv.Error, ValueError) as exc:
            dataset_error = str(exc)

    if dataset_error:
        st.error(
            f"Could not read {selected_dataset.filename}: {dataset_error}"
        )

    if dataset_rows:
        if len(dataset_rows) > 25:
            st.warning("To keep local evaluation responsive, only the first 25 questions will be run.")
            dataset_rows = dataset_rows[:25]
        st.success(
            f"Loaded {len(dataset_rows)} evaluation question(s) "
            f"from {selected_dataset.filename}."
        )
        st.dataframe(
            [
                {
                    "Question": row["question"],
                    "Reference answer": row["reference_answer"],
                    "Supporting documents": row["supporting_documents"],
                }
                for row in dataset_rows
            ],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Evaluation settings"):
            generate_answers = st.toggle(
                "Generate answers",
                value=False,
                key="eval_generate_answers",
                help="Off by default for faster retrieval-only evaluation. When enabled, generates one answer for each of the seven configurations per question.",
            )
            corrective_threshold = st.slider(
                "Corrective retry relevance threshold",
                min_value=0.1,
                max_value=0.9,
                value=0.5,
                step=0.05,
                key="eval_corrective_threshold",
                help="Cross-encoder relevance score below this value triggers one corrective retry.",
            )

        if not ollama_ok:
            st.warning(
                "Ollama is not reachable. Start it with `ollama serve`, then refresh this page."
            )
        if total_chunks == 0:
            st.warning(
                "No indexed chunks are available. Upload or sync a PDF in the Data Ingestion Hub."
            )

        if st.button(
            "🚀 Run baseline, hybrid, and multilingual evaluation",
            type="primary",
            use_container_width=True,
            disabled=not ollama_ok or total_chunks == 0,
        ):
            try:
                setup_progress = st.status(
                    "Preparing the vector index, BM25 index, and reranker...",
                    expanded=True,
                )
                vectorstore = get_cached_vectorstore()
                bm25_index, corpus_texts, corpus_metas = get_cached_lexical_index(
                    selected_doc_scope, total_chunks
                )
                with st.spinner("Loading the Cross-Encoder reranker if needed..."):
                    reranker = get_cached_reranker()
                llm = OllamaLLM(model=llm_model, temperature=0.0)
                setup_progress.update(
                    label="Evaluation setup complete.",
                    state="complete",
                    expanded=False,
                )
                if reranker is None:
                    st.warning(
                        "The cross-encoder could not be loaded. Hybrid results will use RRF order without reranking, "
                        "and corrective quality checks can only retry when retrieval returns no results."
                    )

                question_results: List[Dict[str, Any]] = []
                progress = st.progress(0)
                question_failed = False
                with st.status(
                    "Running baseline, hybrid, corrective, knowledge graph, and multilingual retrieval...",
                    expanded=True,
                ) as evaluation_status:
                    for row_index, row in enumerate(dataset_rows):
                        evaluation_status.update(
                            label=(
                                f"Evaluating question {row_index + 1} "
                                f"of {len(dataset_rows)}..."
                            ),
                            state="running",
                            expanded=True,
                        )
                        question = row["question"]
                        supporting_documents = [
                            filename.strip()
                            for filename in re.split(
                                r"[|;]", row["supporting_documents"]
                            )
                            if filename.strip()
                        ]
                        document_filter = (
                            {"filename": selected_doc_scope}
                            if selected_doc_scope != "All Indexed Documents"
                            else None
                        )

                        try:
                            baseline_start = time.perf_counter()
                            baseline_docs = vectorstore.similarity_search(
                                question,
                                k=5,
                                filter=document_filter,
                            )
                            baseline_retrieval_seconds = (
                                time.perf_counter() - baseline_start
                            )

                            hybrid_start = time.perf_counter()
                            hybrid_candidates = retrieve_hybrid_candidates(
                                queries=[question],
                                vectorstore=vectorstore,
                                bm25_index=bm25_index,
                                corpus_texts=corpus_texts,
                                corpus_metas=corpus_metas,
                                dense_k=10,
                                fetch_k=30,
                                selected_doc=selected_doc_scope,
                                candidate_limit=20,
                            )
                            hybrid_docs, hybrid_confidence = (
                                _rerank_evaluation_documents(
                                    question,
                                    hybrid_candidates,
                                    reranker,
                                    top_k=5,
                                )
                            )
                            hybrid_retrieval_seconds = (
                                time.perf_counter() - hybrid_start
                            )

                            corrective_start = time.perf_counter()
                            corrective_docs = list(hybrid_docs)
                            corrective_confidence = hybrid_confidence
                            retry_query = None
                            retry_count = 0
                            retry_needed = should_retry_retrieval(
                                len(corrective_docs),
                                corrective_confidence,
                                threshold=corrective_threshold,
                            )
                            if retry_needed:
                                rewrite_prompt = PromptTemplate.from_template(
                                    "Rewrite this question as one concise English search query "
                                    "for a university document. Preserve names, codes, and numbers. "
                                    "Return only the query.\n\nQuestion: {question}"
                                )
                                retry_query = str(
                                    llm.invoke(rewrite_prompt.format(question=question))
                                ).strip().strip('"')
                                if not retry_query:
                                    raise ValueError(
                                        "Corrective retry generated an empty query."
                                    )
                                retry_count = 1
                                retry_candidates = retrieve_hybrid_candidates(
                                    queries=[question, retry_query],
                                    vectorstore=vectorstore,
                                    bm25_index=bm25_index,
                                    corpus_texts=corpus_texts,
                                    corpus_metas=corpus_metas,
                                    dense_k=10,
                                    fetch_k=30,
                                    selected_doc=selected_doc_scope,
                                    candidate_limit=20,
                                )
                                corrective_docs, corrective_confidence = (
                                    _rerank_evaluation_documents(
                                        question,
                                        retry_candidates,
                                        reranker,
                                        top_k=5,
                                    )
                                )
                            corrective_quality = not should_retry_retrieval(
                                len(corrective_docs),
                                corrective_confidence,
                                threshold=corrective_threshold,
                            )
                            if not corrective_quality:
                                corrective_docs = []
                            corrective_retrieval_seconds = (
                                time.perf_counter() - corrective_start
                            )

                            knowledge_graph_start = time.perf_counter()
                            knowledge_graph_facts = retrieve_knowledge_graph_facts(
                                question
                            )
                            knowledge_graph_retrieval_seconds = (
                                time.perf_counter() - knowledge_graph_start
                            )
                            supporting_facts = [
                                fact.strip()
                                for fact in re.split(
                                    r"[|;\n]", row["supporting_facts"]
                                )
                                if fact.strip()
                            ]
                            graph_fact_recall, graph_fact_mrr = (
                                knowledge_graph_fact_metrics(
                                    knowledge_graph_facts,
                                    supporting_facts,
                                )
                            )

                            multilingual_start = time.perf_counter()
                            query_language = detect_query_language(question)
                            multilingual_query = question
                            if query_language:
                                translation_prompt = PromptTemplate.from_template(
                                    "Translate this {language} question into concise English search terms. "
                                    "Preserve module codes, names, and numbers exactly. "
                                    "Return only the English translation.\n\n"
                                    "Question: {question}"
                                )
                                multilingual_query = str(
                                    llm.invoke(
                                        translation_prompt.format(
                                            language=query_language,
                                            question=question,
                                        )
                                    )
                                ).strip().strip('"')

                            native_candidates = retrieve_hybrid_candidates(
                                queries=[question],
                                vectorstore=vectorstore,
                                bm25_index=bm25_index,
                                corpus_texts=corpus_texts,
                                corpus_metas=corpus_metas,
                                dense_k=10,
                                fetch_k=30,
                                selected_doc=selected_doc_scope,
                                candidate_limit=20,
                            )
                            native_multilingual_docs, _ = _rerank_evaluation_documents(
                                question,
                                native_candidates,
                                reranker,
                                top_k=5,
                            )

                            translated_candidates = retrieve_hybrid_candidates(
                                queries=[multilingual_query],
                                vectorstore=vectorstore,
                                bm25_index=bm25_index,
                                corpus_texts=corpus_texts,
                                corpus_metas=corpus_metas,
                                dense_k=10,
                                fetch_k=30,
                                selected_doc=selected_doc_scope,
                                candidate_limit=20,
                            )
                            translated_query_docs, _ = _rerank_evaluation_documents(
                                multilingual_query,
                                translated_candidates,
                                None,
                                top_k=5,
                            )

                            cross_lingual_candidates = retrieve_hybrid_candidates(
                                queries=list(dict.fromkeys([question, multilingual_query])),
                                vectorstore=vectorstore,
                                bm25_index=bm25_index,
                                corpus_texts=corpus_texts,
                                corpus_metas=corpus_metas,
                                dense_k=10,
                                fetch_k=30,
                                selected_doc=selected_doc_scope,
                                candidate_limit=20,
                            )
                            cross_lingual_docs, _ = _rerank_evaluation_documents(
                                multilingual_query,
                                cross_lingual_candidates,
                                None,
                                top_k=5,
                            )
                            multilingual_retrieval_seconds = (
                                time.perf_counter() - multilingual_start
                            )

                            methods = {
                                "baseline": baseline_docs,
                                "hybrid": hybrid_docs,
                                "corrective": corrective_docs,
                                "knowledge_graph": hybrid_docs,
                                "native_multilingual": native_multilingual_docs,
                                "translated_query": translated_query_docs,
                                "cross_lingual": cross_lingual_docs,
                            }
                            answers: Dict[str, str] = {}
                            answer_seconds: Dict[str, float] = {}
                            if generate_answers:
                                for method_name, documents in methods.items():
                                    answer_start = time.perf_counter()
                                    answers[method_name] = _generate_evaluation_answer(
                                        llm,
                                        question,
                                        documents,
                                        knowledge_graph_facts=(
                                            knowledge_graph_facts
                                            if method_name == "knowledge_graph"
                                            else []
                                        ),
                                    )
                                    answer_seconds[method_name] = (
                                        time.perf_counter() - answer_start
                                    )

                            method_metrics = {}
                            for method_name, documents in methods.items():
                                recall, mrr = retrieval_metrics(
                                    [
                                        str(document.metadata.get("filename", ""))
                                        for document in documents
                                    ],
                                    supporting_documents,
                                    k=5,
                                )
                                method_metrics[method_name] = {
                                    "recall_at_5": recall,
                                    "mrr": mrr,
                                    "documents": [
                                        {
                                            "filename": str(
                                                document.metadata.get(
                                                    "filename", "Unknown document"
                                                )
                                            ),
                                            "page": int(
                                                document.metadata.get("page", 0)
                                            )
                                            + 1,
                                            "text": document.page_content[:1200],
                                        }
                                        for document in documents
                                    ],
                                }

                            question_results.append(
                                {
                                    "question": question,
                                    "reference_answer": row["reference_answer"],
                                    "supporting_documents": supporting_documents,
                                    "methods": method_metrics,
                                    "answers": answers,
                                    "answer_seconds": answer_seconds,
                                    "baseline_retrieval_seconds": baseline_retrieval_seconds,
                                    "hybrid_retrieval_seconds": hybrid_retrieval_seconds,
                                    "corrective_retrieval_seconds": corrective_retrieval_seconds,
                                    "knowledge_graph_retrieval_seconds": knowledge_graph_retrieval_seconds,
                                    "knowledge_graph_facts": knowledge_graph_facts,
                                    "supporting_facts": supporting_facts,
                                    "knowledge_graph_fact_recall_at_5": graph_fact_recall,
                                    "knowledge_graph_fact_mrr": graph_fact_mrr,
                                    "multilingual_retrieval_seconds": multilingual_retrieval_seconds,
                                    "query_language": query_language,
                                    "translated_query": (
                                        multilingual_query
                                        if query_language
                                        else None
                                    ),
                                    "retry_count": retry_count,
                                    "retry_query": retry_query,
                                    "retrieval_confidence": corrective_confidence,
                                    "retrieval_quality": (
                                        "acceptable" if corrective_quality else "low"
                                    ),
                                }
                            )
                        except Exception as exc:
                            question_failed = True
                            st.error(
                                f"Question {row_index + 1} failed; "
                                f"later questions were not run: {exc}"
                            )
                            break

                        progress.progress((row_index + 1) / len(dataset_rows))
                        evaluation_status.write(
                            f"Finished question {row_index + 1} of {len(dataset_rows)}."
                        )

                st.session_state.evaluation_results = question_results
                st.session_state.evaluation_has_answers = generate_answers
                st.session_state.evaluation_threshold = corrective_threshold
                st.session_state.evaluation_model = llm_model
                if question_failed and question_results:
                    st.warning(
                        f"Partial results are available for {len(question_results)} "
                        f"of {len(dataset_rows)} questions."
                    )
                elif question_failed:
                    st.warning(
                        "No results were produced. See the question error above."
                    )
                elif question_results:
                    st.success(
                        f"Evaluation finished for {len(question_results)} question(s)."
                    )
            except Exception as exc:
                st.error(f"Evaluation could not start: {exc}")

    results = st.session_state.evaluation_results
    if results:
        st.divider()
        st.markdown("### Results")
        st.caption(
            f"Model: `{st.session_state.get('evaluation_model', 'unknown')}` · "
            f"Document Recall@5/MRR use supporting-document labels · "
            f"KG fact metrics use optional supporting_facts labels · "
            f"Corrective threshold: {st.session_state.get('evaluation_threshold', 0.5):.2f}"
        )

        method_names = {
            "baseline": "Basic vector",
            "hybrid": "BM25 + vector + RRF + reranking",
            "corrective": "Hybrid + corrective retry",
            "knowledge_graph": "Hybrid + Knowledge Graph",
            "native_multilingual": "Native-language embedding",
            "translated_query": "Translated-query retrieval",
            "cross_lingual": "Cross-lingual RRF",
        }

        def average_metric(method_name: str, metric_name: str) -> float | None:
            values = [
                result["methods"][method_name][metric_name]
                for result in results
                if result["methods"][method_name][metric_name] is not None
            ]
            return sum(values) / len(values) if values else None

        baseline_recall = average_metric("baseline", "recall_at_5")
        hybrid_recall = average_metric("hybrid", "recall_at_5")
        baseline_mrr = average_metric("baseline", "mrr")
        hybrid_mrr = average_metric("hybrid", "mrr")
        baseline_latency = sum(
            result["baseline_retrieval_seconds"] for result in results
        ) / len(results)
        hybrid_latency = sum(
            result["hybrid_retrieval_seconds"] for result in results
        ) / len(results)
        retries = sum(result["retry_count"] for result in results)
        low_quality = sum(
            result["retrieval_quality"] == "low" for result in results
        )
        graph_fact_recall_values = [
            result["knowledge_graph_fact_recall_at_5"]
            for result in results
            if result["knowledge_graph_fact_recall_at_5"] is not None
        ]
        graph_fact_mrr_values = [
            result["knowledge_graph_fact_mrr"]
            for result in results
            if result["knowledge_graph_fact_mrr"] is not None
        ]
        average_graph_fact_recall = (
            sum(graph_fact_recall_values) / len(graph_fact_recall_values)
            if graph_fact_recall_values
            else None
        )
        average_graph_fact_mrr = (
            sum(graph_fact_mrr_values) / len(graph_fact_mrr_values)
            if graph_fact_mrr_values
            else None
        )

        (
            metrics_col1,
            metrics_col2,
            metrics_col3,
            metrics_col4,
            metrics_col5,
        ) = st.columns(5)
        metrics_col1.metric(
            "Recall@5 · Basic → Hybrid",
            "N/A"
            if baseline_recall is None or hybrid_recall is None
            else f"{baseline_recall:.2f} → {hybrid_recall:.2f}",
        )
        metrics_col2.metric(
            "MRR · Basic → Hybrid",
            "N/A"
            if baseline_mrr is None or hybrid_mrr is None
            else f"{baseline_mrr:.2f} → {hybrid_mrr:.2f}",
        )
        metrics_col3.metric(
            "Avg retrieval latency · Basic → Hybrid",
            f"{baseline_latency:.2f}s → {hybrid_latency:.2f}s",
        )
        metrics_col4.metric(
            "Corrective retries · Low-evidence answers",
            f"{retries} · {low_quality}",
        )
        metrics_col5.metric(
            "KG fact Recall@5 · MRR",
            "N/A"
            if average_graph_fact_recall is None or average_graph_fact_mrr is None
            else f"{average_graph_fact_recall:.2f} · {average_graph_fact_mrr:.2f}",
        )

        if baseline_recall is not None and hybrid_recall is not None:
            st.bar_chart(
                {
                    "Metric": ["Recall@5", "MRR"],
                    "Basic vector": [baseline_recall, baseline_mrr],
                    "Hybrid + reranker": [hybrid_recall, hybrid_mrr],
                },
                x="Metric",
                y=["Basic vector", "Hybrid + reranker"],
                use_container_width=True,
            )

        if not st.session_state.get("evaluation_has_answers", False):
            st.info(
                "Answer generation was disabled. Retrieval metrics are available."
            )
        methods_to_review = [
            "baseline",
            "hybrid",
            "corrective",
            "knowledge_graph",
            "native_multilingual",
            "translated_query",
            "cross_lingual",
        ]
        for result_index, result in enumerate(results):
            with st.container(border=True):
                st.markdown(f"#### Question {result_index + 1}")
                st.markdown(result["question"])
                if result["reference_answer"]:
                    with st.expander("View reference answer and supporting documents"):
                        st.write(result["reference_answer"])
                        st.caption(
                            "Supporting PDFs: "
                            + (
                                ", ".join(result["supporting_documents"])
                                if result["supporting_documents"]
                                else "Not supplied"
                            )
                        )
                        if result["supporting_facts"]:
                            st.caption("Expected graph facts:")
                            st.write(
                                "\n".join(
                                    f"- {fact}"
                                    for fact in result["supporting_facts"]
                                )
                            )

                method_columns = st.columns(7)
                for method_index, method_name in enumerate(methods_to_review):
                    method_result = result["methods"][method_name]
                    with method_columns[method_index]:
                        st.markdown(f"**{method_names[method_name]}**")
                        st.caption(
                            f"Recall@5: {method_result['recall_at_5'] if method_result['recall_at_5'] is not None else 'N/A'} · "
                            f"MRR: {method_result['mrr'] if method_result['mrr'] is not None else 'N/A'}"
                        )
                        answer = result["answers"].get(method_name)
                        if answer:
                            st.write(answer)
                        else:
                            st.caption("Answer generation was disabled.")
                        if method_name == "knowledge_graph":
                            facts = result["knowledge_graph_facts"]
                            graph_recall = result[
                                "knowledge_graph_fact_recall_at_5"
                            ]
                            graph_mrr = result["knowledge_graph_fact_mrr"]
                            st.caption(
                                f"Graph facts: {len(facts)} · "
                                f"Fact Recall@5: {graph_recall if graph_recall is not None else 'N/A'} · "
                                f"Fact MRR: {graph_mrr if graph_mrr is not None else 'N/A'}"
                            )
                            if facts:
                                st.write("\n".join(f"- {fact}" for fact in facts[:4]))
                        if method_name in {"native_multilingual", "translated_query", "cross_lingual"} and result["query_language"]:
                            st.caption(
                                f"{result['query_language']} → English: "
                                f"{result['translated_query']}"
                            )
                        with st.expander("Retrieved passages"):
                            documents = method_result["documents"]
                            if not documents:
                                st.info("No passages retained.")
                            for document in documents:
                                st.markdown(
                                    f"**{document['filename']} · Page {document['page']}**"
                                )
                                st.write(document["text"])
                        if method_name == "corrective":
                            relevance_score = result["retrieval_confidence"]
                            relevance_label = (
                                f"{relevance_score:.2f}"
                                if relevance_score is not None
                                else "N/A"
                            )
                            st.caption(
                                f"Retries: {result['retry_count']} · "
                                f"Relevance score: {relevance_label}"
                            )
                            if result["retry_query"]:
                                st.caption(f"Retry query: {result['retry_query']}")

        export_buffer = io.StringIO()
        export_fields = [
            "question",
            "reference_answer",
            "supporting_documents",
            "supporting_facts",
            "baseline_recall_at_5",
            "baseline_mrr",
            "baseline_retrieval_seconds",
            "hybrid_recall_at_5",
            "hybrid_mrr",
            "hybrid_retrieval_seconds",
            "corrective_recall_at_5",
            "corrective_mrr",
            "corrective_retrieval_seconds",
            "knowledge_graph_recall_at_5",
            "knowledge_graph_mrr",
            "knowledge_graph_retrieval_seconds",
            "knowledge_graph_fact_count",
            "knowledge_graph_fact_recall_at_5",
            "knowledge_graph_fact_mrr",
            "multilingual_retrieval_seconds",
            "native_multilingual_recall_at_5",
            "native_multilingual_mrr",
            "translated_query_recall_at_5",
            "translated_query_mrr",
            "cross_lingual_recall_at_5",
            "cross_lingual_mrr",
            "query_language",
            "translated_query",
            "retry_count",
            "retry_query",
            "retrieval_confidence",
            "retrieval_quality",
        ]
        export_writer = csv.DictWriter(export_buffer, fieldnames=export_fields)
        export_writer.writeheader()
        for result in results:
            export_row: Dict[str, Any] = {
                "question": result["question"],
                "reference_answer": result["reference_answer"],
                "supporting_documents": "|".join(result["supporting_documents"]),
                "supporting_facts": "|".join(result["supporting_facts"]),
                "baseline_retrieval_seconds": result["baseline_retrieval_seconds"],
                "hybrid_retrieval_seconds": result["hybrid_retrieval_seconds"],
                "corrective_retrieval_seconds": result["corrective_retrieval_seconds"],
                "knowledge_graph_retrieval_seconds": result[
                    "knowledge_graph_retrieval_seconds"
                ],
                "knowledge_graph_fact_count": len(
                    result["knowledge_graph_facts"]
                ),
                "knowledge_graph_fact_recall_at_5": result[
                    "knowledge_graph_fact_recall_at_5"
                ],
                "knowledge_graph_fact_mrr": result[
                    "knowledge_graph_fact_mrr"
                ],
                "multilingual_retrieval_seconds": result[
                    "multilingual_retrieval_seconds"
                ],
                "query_language": result["query_language"] or "",
                "translated_query": result["translated_query"] or "",
                "retry_count": result["retry_count"],
                "retry_query": result["retry_query"] or "",
                "retrieval_confidence": result["retrieval_confidence"],
                "retrieval_quality": result["retrieval_quality"],
            }
            for method_name in methods_to_review:
                export_row[f"{method_name}_recall_at_5"] = result["methods"][
                    method_name
                ]["recall_at_5"]
                export_row[f"{method_name}_mrr"] = result["methods"][method_name][
                    "mrr"
                ]
            export_writer.writerow(export_row)

        st.download_button(
            "⬇️ Export evaluation results (.csv)",
            data=export_buffer.getvalue(),
            file_name="rag_evaluation_results.csv",
            mime="text/csv",
            use_container_width=True,
        )


def _rerank_evaluation_documents(
    query: str,
    documents: List[Document],
    reranker,
    top_k: int,
) -> tuple[List[Document], float | None]:
    if (
        reranker is None
        or not documents
        or detect_query_language(query) is not None
    ):
        return documents[:top_k], None

    pairs = [[query, document.page_content] for document in documents]
    scores = reranker.predict(pairs)
    confidence = retrieval_confidence([float(score) for score in scores])
    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    reranked_docs = []
    for document, score in ranked[:top_k]:
        document.metadata["rerank_score"] = round(float(score), 3)
        reranked_docs.append(document)
    return reranked_docs, confidence


def _generate_evaluation_answer(
    llm: OllamaLLM,
    question: str,
    documents: List[Document],
    knowledge_graph_facts: List[str] | None = None,
) -> str:
    if not documents:
        context = "No supporting passages were retrieved."
    else:
        context = "\n\n---\n\n".join(
            f"[{document.metadata.get('filename', 'Document')} · "
            f"Page {int(document.metadata.get('page', 0)) + 1}]\n"
            f"{document.page_content}"
            for document in documents
        )
    if knowledge_graph_facts:
        graph_context = "\n".join(
            f"- {fact}" for fact in knowledge_graph_facts
        )
        context = f"Knowledge Graph Facts:\n{graph_context}\n\nDocument Passages:\n{context}"
    prompt = PromptTemplate.from_template(
        "Answer the question using only the supplied document passages. "
        "If they do not contain the answer, clearly say that the documents do not provide it. "
        "Cite filenames and page numbers.\n\n"
        "Passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    return str(llm.invoke(prompt.format(context=context, question=question))).strip()


if st.session_state.active_view == "📊 RAG Evaluation Lab":
    render_evaluation_workspace()


# =============================================================================
# VIEW 3: DOCUMENT READER, CHUNK INSPECTOR & KNOWLEDGE GRAPH EXPLORER
# =============================================================================
@st.fragment
def render_document_reader():
    st.markdown("#### 📖 Document Reader, Vector Chunks & Knowledge Graph Explorer")
    pdf_files = list_documents()

    if not pdf_files:
        st.info("No PDF files found in the `data/` directory yet.")
        return

    reader_col1, reader_col2 = st.columns([1.6, 1.4])
    with reader_col1:
        selected_pdf_path = st.selectbox(
            "Select a Stored PDF from `data/`",
            options=pdf_files,
            format_func=lambda p: p.name,
        )
    with reader_col2:
        view_mode = st.radio(
            "Inspector Mode",
            options=[
                "📄 Visual Page",
                "🧩 Vector Chunks",
                "🕸️ Knowledge Graph Triplets",
            ],
            horizontal=True,
        )

    if view_mode == "🕸️ Knowledge Graph Triplets":
        n_nodes, n_edges, all_triplets = get_cached_knowledge_graph_stats()
        st.markdown(
            f"Showing **{n_edges}** extracted relationships across **{n_nodes}** entities in `knowledge_graph.graphml`:"
        )
        kg_filter = st.text_input(
            "🔎 Filter Knowledge Graph entities or relations",
            placeholder="e.g., Computing Award, REQUIRES, Module code...",
        )
        filtered_t = [
            t
            for t in all_triplets
            if not kg_filter.strip()
            or kg_filter.lower() in t["source_name"].lower()
            or kg_filter.lower() in t["source"].lower()
            or kg_filter.lower() in t["relation"].lower()
            or kg_filter.lower() in t["target_name"].lower()
            or kg_filter.lower() in t["target"].lower()
        ]
        if not filtered_t:
            st.info(
                "No Knowledge Graph triplets found yet. Upload or sync a PDF to extract entities."
            )
        else:
            for idx, t in enumerate(filtered_t[:60], 1):
                source_name = html.escape(t["source_name"])
                relation = html.escape(t["relation"])
                target_name = html.escape(t["target_name"])
                details = " · ".join(
                    html.escape(value)
                    for value in (
                        t["module_type"].title() if t["module_type"] else "",
                        f"{t['credits']} credits" if t["credits"] else "",
                    )
                    if value
                )
                details_badge = (
                    f"<span class='citation-badge'>{details}</span>"
                    if details
                    else ""
                )
                page_badge = (
                    f"<span class='citation-badge'>Page {html.escape(t['page'])}</span>"
                    if t["page"]
                    else ""
                )
                source_badge = (
                    f"<span class='citation-badge'>{html.escape(t['source_file'])}</span>"
                    if t["source_file"]
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding: 0.65rem 1rem;">
                        <span class="citation-badge">Triplet #{idx}</span>
                        <span class="kg-badge">{source_name}</span>
                        <span style="font-size:0.82rem; color:var(--text-sec); font-weight:600;">
                            ──[ {relation} ]──▶
                        </span>
                        <span class="kg-badge" style="margin-left:6px;">{target_name}</span>
                        {details_badge}
                        {source_badge}
                        {page_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        return

    if selected_pdf_path and selected_pdf_path.exists():
        doc_pdf = fitz.open(str(selected_pdf_path))
        num_pages = len(doc_pdf)

        if view_mode == "📄 Visual Page":
            ctrl_col1, ctrl_col2 = st.columns([1, 2])
            with ctrl_col1:
                page_num = st.number_input(
                    f"Page (1 to {num_pages})",
                    min_value=1,
                    max_value=max(1, num_pages),
                    value=1,
                )
            with ctrl_col2:
                keyword_search = st.text_input(
                    "🔎 Search keyword inside this PDF",
                    placeholder="Search award, module, requirement, or rule...",
                )

            if keyword_search.strip():
                matches = []
                for p_idx in range(num_pages):
                    txt = doc_pdf[p_idx].get_text("text")
                    if keyword_search.lower() in txt.lower():
                        matches.append(p_idx + 1)
                if matches:
                    st.success(
                        f"Found **'{keyword_search}'** on Page(s): {', '.join(map(str, matches[:25]))}"
                    )
                else:
                    st.warning(f"No exact match found for '{keyword_search}'.")

            page_obj = doc_pdf[page_num - 1]
            pix = page_obj.get_pixmap(dpi=130)
            img_bytes = pix.tobytes("png")
            extracted_text = page_obj.get_text("text")

            vis_col, txt_col = st.columns([1.15, 1])
            with vis_col:
                st.markdown(f"**Page {page_num} Visual Render**")
                st.image(img_bytes, use_container_width=True)
            with txt_col:
                st.markdown(f"**Page {page_num} Extracted Raw Text (PyMuPDF)**")
                text_to_display = extracted_text or "[No extractable text on this page]"
                highlighted_text = html_escape(text_to_display)
                if keyword_search.strip():
                    escaped_keyword = re.escape(html_escape(keyword_search.strip()))
                    highlighted_text = re.sub(
                        escaped_keyword,
                        lambda match: (
                            f'<mark class="pdf-search-highlight">{match.group(0)}</mark>'
                        ),
                        highlighted_text,
                        flags=re.IGNORECASE,
                    )
                st.markdown(
                    f'<div class="pdf-extracted-text">{highlighted_text}</div>',
                    unsafe_allow_html=True,
                )
        else:
            vs = get_cached_vectorstore()
            raw_bytes = selected_pdf_path.read_bytes()
            f_hash = hashlib.sha256(raw_bytes).hexdigest()
            chunk_data = vs.get(
                where={"file_hash": f_hash}, include=["documents", "metadatas"]
            )
            docs_list = chunk_data.get("documents", [])
            metas_list = chunk_data.get("metadatas", [])

            st.markdown(
                f"Showing **{len(docs_list)}** indexed chunks (2,500-char size) in ChromaDB for `{selected_pdf_path.name}`:"
            )
            for idx, (c_text, c_meta) in enumerate(
                zip(docs_list[:30], metas_list[:30]), 1
            ):
                p_no = c_meta.get("page", 0) + 1
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <span class="citation-badge">Chunk #{idx}</span>
                        <span class="citation-badge">Page {p_no}</span>
                        <span class="citation-badge">{len(c_text)} chars</span>
                        <p style="margin-top: 8px; font-size: 0.85rem; white-space: pre-wrap;">{c_text}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        doc_pdf.close()


if st.session_state.active_view == "📖 Document & Knowledge Graph Explorer":
    render_document_reader()


# =============================================================================
# VIEW 4: DATA INGESTION & KNOWLEDGE BASE MANAGEMENT
# =============================================================================
if st.session_state.active_view == "📥 Data Ingestion Hub":
    st.markdown("#### 📥 Feed University Documents into the RAG + Knowledge Graph Pipeline")
    st.write(
        "Upload university handbooks, syllabi, policies, or course guides. Each PDF is SHA-256 fingerprinted, "
        "split into **2,500-character chunks** for fast high-volume ingestion, embedded with `qwen3-embedding:0.6b`, "
        "and parsed for programme, module, faculty, duration, and explicitly stated prerequisite relationships "
        "to build the NetworkX Knowledge Graph."
    )

    if st.button(
        "🕸️ Rebuild Knowledge Graph from indexed PDFs",
        help="Rebuilds page-grounded academic entities and relationships from PDFs in the local data folder.",
    ):
        try:
            with st.spinner(
                "Rebuilding the Knowledge Graph from local PDFs..."
            ):
                graph_results, entity_count, relationship_count = (
                    rebuild_knowledge_graph()
                )
            clear_all_data_caches()
            for result in graph_results:
                if "graph extraction failed:" in result:
                    st.error(result)
                else:
                    st.write(result)
            if relationship_count:
                st.success(
                    f"Graph rebuilt: {relationship_count} relationships across "
                    f"{entity_count} entities."
                )
            else:
                st.warning(
                    "The PDFs were processed, but no supported relationships were found. "
                    "Check that the PDFs contain extractable programme or module information."
                )
        except (FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
            st.error(f"Could not rebuild the Knowledge Graph: {exc}")

    main_uploads = st.file_uploader(
        "Drag and drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        key="main_tab_uploader",
    )

    if main_uploads:
        if st.button("🚀 Start Ingestion & Knowledge Graph Pipeline", use_container_width=True):
            progress = st.progress(0)
            for idx, uploaded_pdf in enumerate(main_uploads, 1):
                try:
                    with st.spinner(
                        f"Indexing {uploaded_pdf.name} (2,500-char chunks + Knowledge Graph extraction)..."
                    ):
                        res_message = ingest_pdf(uploaded_pdf)
                        if "Knowledge Graph extraction failed:" in res_message:
                            st.warning(f"⚠️ {res_message}")
                        else:
                            st.success(f"✅ {res_message}")
                except Exception as exc:
                    st.error(f"❌ Failed on {uploaded_pdf.name}: {exc}")
                progress.progress(idx / len(main_uploads))
            clear_all_data_caches()
            time.sleep(0.4)
            st.rerun()

    st.divider()
    st.markdown("#### 🗂️ Indexed Knowledge Base Inventory")

    if not doc_chunk_map:
        st.info("No documents are currently indexed in ChromaDB.")
    else:
        for fname, count in sorted(doc_chunk_map.items()):
            col_info, col_action = st.columns([4, 1])
            with col_info:
                st.markdown(
                    f"""
                    <div class="glass-card" style="display:flex; justify-content:space-between; align-items:center;">
                        <div>
                            <b>📄 {fname}</b><br>
                            <span style="font-size:0.8rem; color:var(--text-sec);">Collection: {COLLECTION}</span>
                        </div>
                        <span class="citation-badge">{count} Vector Chunks</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_action:
                if st.button("🗑️ Remove", key=f"del_{fname}", use_container_width=True):
                    vs = get_cached_vectorstore()
                    existing = vs.get(where={"filename": fname}, include=["metadatas"])
                    if existing.get("ids"):
                        deleted_hashes = list(
                            {
                                m.get("file_hash", "")
                                for m in existing.get("metadatas", [])
                                if m and m.get("file_hash")
                            }
                        )
                        vs.delete(ids=existing["ids"])
                        remove_file_from_knowledge_graph(deleted_hashes)
                    for p in list_documents():
                        if p.name.endswith(fname):
                            p.unlink(missing_ok=True)
                    clear_all_data_caches()
                    st.rerun()







# import re
# import time
# import json
# import hashlib
# import requests
# import numpy as np
# import fitz  # PyMuPDF
# import streamlit as st
# from pathlib import Path
# from typing import List, Dict, Any, Tuple

# # Import core ingestion functions from your ingest.py
# from ingest import (
#     ingest_pdf,
#     list_documents,
#     DATA_DIR,
#     DB_PATH,
#     COLLECTION,
# )

# # pyrefly: ignore[missing-import]
# from langchain_chroma import Chroma
# # pyrefly: ignore[missing-import]
# from langchain_ollama import OllamaEmbeddings, OllamaLLM
# # pyrefly: ignore[missing-import]
# from langchain_core.prompts import PromptTemplate
# # pyrefly: ignore[missing-import]
# from langchain_core.documents import Document
# # pyrefly: ignore[missing-import]
# from sentence_transformers import CrossEncoder
# # pyrefly: ignore[missing-import]
# from sklearn.feature_extraction.text import TfidfVectorizer
# # pyrefly: ignore[missing-import]
# from sklearn.metrics.pairwise import cosine_similarity

# # -----------------------------------------------------------------------------
# # 1. PAGE CONFIGURATION & SESSION STATE INITIALIZATION
# # -----------------------------------------------------------------------------
# st.set_page_config(
#     page_title="University AI Assistant",
#     page_icon="🎓",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# EMBEDDING_MODEL = "qwen3-embedding:0.6b"
# RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# DEFAULT_LLMS = ["llama3.2:3b", "llama3.1:latest", "llama3:latest"]

# if "theme" not in st.session_state:
#     st.session_state.theme = "dark"

# if "messages" not in st.session_state:
#     st.session_state.messages = []

# if "pending_prompt" not in st.session_state:
#     st.session_state.pending_prompt = None

# if "active_view" not in st.session_state:
#     st.session_state.active_view = "💬 AI Chat"

# if "auto_synced" not in st.session_state:
#     st.session_state.auto_synced = False


# # -----------------------------------------------------------------------------
# # 2. CACHED RESOURCES (PREVENTS PAGE FREEZING & RELOADING ON FILTER CHANGES)
# # -----------------------------------------------------------------------------
# @st.cache_resource(show_spinner=False)
# def get_cached_vectorstore() -> Chroma:
#     """Load OllamaEmbeddings and ChromaDB once and keep in memory."""
#     DB_PATH.mkdir(parents=True, exist_ok=True)
#     embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
#     return Chroma(
#         collection_name=COLLECTION,
#         embedding_function=embeddings,
#         persist_directory=str(DB_PATH),
#     )


# @st.cache_resource(show_spinner=False)
# def get_cached_reranker():
#     """Load the Cross-Encoder model once into memory."""
#     try:
#         return CrossEncoder(RERANKER_MODEL)
#     except Exception:
#         return None


# @st.cache_data(ttl=8, show_spinner=False)
# def get_ollama_status_and_models() -> Tuple[bool, List[str]]:
#     """Non-blocking cached check for Ollama server and installed LLM tags."""
#     try:
#         res = requests.get("http://localhost:11434/api/tags", timeout=2)
#         if res.status_code == 200:
#             models = [
#                 m.get("name", "")
#                 for m in res.json().get("models", [])
#                 if "embed" not in m.get("name", "").lower()
#             ]
#             # Put preferred models first
#             ordered = [m for m in DEFAULT_LLMS if m in models] + [
#                 m for m in models if m not in DEFAULT_LLMS
#             ]
#             return True, ordered if ordered else DEFAULT_LLMS
#     except Exception:
#         pass
#     return False, DEFAULT_LLMS


# @st.cache_data(ttl=3, show_spinner=False)
# def get_indexed_stats_cached(refresh_Trigger: int = 0) -> Tuple[int, Dict[str, int]]:
#     """Fast cached lookup of indexed chunks and filenames."""
#     try:
#         vs = get_cached_vectorstore()
#         data = vs.get(include=["metadatas"])
#         ids = data.get("ids", [])
#         metadatas = data.get("metadatas", [])
#         file_counts: Dict[str, int] = {}
#         for meta in metadatas:
#             if meta and "filename" in meta:
#                 fname = meta["filename"]
#                 file_counts[fname] = file_counts.get(fname, 0) + 1
#         return len(ids), file_counts
#     except Exception:
#         return 0, {}


# class LocalPDFUploadAdapter:
#     """Wraps a local PDF Path object so it works with ingest.py's ingest_pdf()."""
#     def __init__(self, path: Path):
#         self.path = path
#         self.name = path.name
#         self._bytes = path.read_bytes()

#     def getvalue(self) -> bytes:
#         return self._bytes


# def sync_local_data_folder() -> List[str]:
#     """Index any PDF sitting in data/ that has not yet been indexed into Chroma."""
#     pdf_files = list_documents()
#     results = []
#     vs = get_cached_vectorstore()

#     for pdf_path in pdf_files:
#         try:
#             raw_bytes = pdf_path.read_bytes()
#             file_hash = hashlib.sha256(raw_bytes).hexdigest()
#             existing = vs.get(where={"file_hash": file_hash}, limit=1)
#             if not existing.get("ids"):
#                 adapter = LocalPDFUploadAdapter(pdf_path)
#                 msg = ingest_pdf(adapter)
#                 if not pdf_path.name.startswith(file_hash[:12]):
#                     pdf_path.unlink(missing_ok=True)
#                 results.append(msg)
#         except Exception as e:
#             results.append(f"Skipped {pdf_path.name}: {e}")

#     if results:
#         get_indexed_stats_cached.clear()
#     return results


# # Auto-sync local data/ folder once on startup if ChromaDB is empty
# if not st.session_state.auto_synced:
#     st.session_state.auto_synced = True
#     total_c, _ = get_indexed_stats_cached()
#     if total_c == 0 and list_documents():
#         sync_local_data_folder()


# # -----------------------------------------------------------------------------
# # 3. ZERO-FLICKER THEME ENGINE & FIXED CHATBOT LAYOUT CSS
# # -----------------------------------------------------------------------------
# def inject_custom_css(theme: str):
#     if theme == "dark":
#         p = {
#             "bg_main": "#0D0E12",
#             "bg_sec": "#13151C",
#             "bg_card": "#181B24",
#             "bg_hover": "#212532",
#             "text_pri": "#ECECEF",
#             "text_sec": "#9499A6",
#             "accent": "#D97757",
#             "accent_soft": "rgba(217, 119, 87, 0.14)",
#             "border": "#262A36",
#             "shadow": "0 6px 24px rgba(0, 0, 0, 0.35)",
#             "code_bg": "#101217",
#         }
#     else:
#         p = {
#             "bg_main": "#FAF9F5",
#             "bg_sec": "#F2EFE9",
#             "bg_card": "#FFFFFF",
#             "bg_hover": "#EAE6DF",
#             "text_pri": "#191918",
#             "text_sec": "#666560",
#             "accent": "#C6613F",
#             "accent_soft": "rgba(198, 97, 63, 0.12)",
#             "border": "#E4E1D8",
#             "shadow": "0 4px 20px rgba(25, 25, 24, 0.06)",
#             "code_bg": "#F4F2ED",
#         }

#     st.markdown(
#         f"""
#         <style>
#         @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

#         :root {{
#             --bg-main: {p["bg_main"]};
#             --bg-sec: {p["bg_sec"]};
#             --bg-card: {p["bg_card"]};
#             --bg-hover: {p["bg_hover"]};
#             --text-pri: {p["text_pri"]};
#             --text-sec: {p["text_sec"]};
#             --accent: {p["accent"]};
#             --accent-soft: {p["accent_soft"]};
#             --border: {p["border"]};
#             --shadow: {p["shadow"]};
#             --code-bg: {p["code_bg"]};
#         }}

#         /* CRITICAL FIX: Prevent Streamlit from dimming/blackening the screen during updates */
#         [data-stale="true"],
#         div[data-testid="stAppViewBlockContainer"] *,
#         .stApp [data-testid="stVerticalBlock"] {{
#             opacity: 1 !important;
#             transition: none !important;
#             filter: none !important;
#         }}

#         @keyframes fadeIn {{
#             from {{ opacity: 0; transform: translateY(6px); }}
#             to {{ opacity: 1; transform: translateY(0); }}
#         }}

#         @keyframes pulseDot {{
#             0%, 100% {{ transform: scale(1); opacity: 1; }}
#             50% {{ transform: scale(1.25); opacity: 0.65; }}
#         }}

#         .stApp {{
#             background-color: var(--bg-main) !important;
#             color: var(--text-pri) !important;
#             font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
#         }}

#         section[data-testid="stSidebar"] {{
#             background-color: var(--bg-sec) !important;
#             border-right: 1px solid var(--border) !important;
#         }}

#         section[data-testid="stSidebar"] * {{
#             color: var(--text-pri) !important;
#         }}

#         h1, h2, h3, h4, p, span, label, div {{
#             color: var(--text-pri);
#         }}

#         code, pre {{
#             font-family: 'JetBrains Mono', monospace !important;
#             background-color: var(--code-bg) !important;
#             border-radius: 6px;
#         }}

#         /* Compact Sticky Top Header */
#         .hero-header {{
#             background: var(--bg-card);
#             border: 1px solid var(--border);
#             border-radius: 12px;
#             padding: 0.9rem 1.35rem;
#             margin-bottom: 0.85rem;
#             box-shadow: var(--shadow);
#             display: flex;
#             align-items: center;
#             justify-content: space-between;
#         }}

#         .hero-title {{
#             font-size: 1.25rem;
#             font-weight: 700;
#             letter-spacing: -0.02em;
#             margin: 0;
#             display: flex;
#             align-items: center;
#             gap: 10px;
#         }}

#         .hero-subtitle {{
#             color: var(--text-sec) !important;
#             font-size: 0.82rem;
#             margin-top: 2px;
#         }}

#         .status-pill {{
#             display: inline-flex;
#             align-items: center;
#             gap: 8px;
#             padding: 5px 12px;
#             border-radius: 999px;
#             font-size: 0.76rem;
#             font-weight: 600;
#             background: var(--bg-sec);
#             border: 1px solid var(--border);
#         }}

#         .dot-online {{
#             width: 8px;
#             height: 8px;
#             border-radius: 50%;
#             background-color: #10B981;
#             animation: pulseDot 2s infinite ease-in-out;
#         }}

#         .dot-offline {{
#             width: 8px;
#             height: 8px;
#             border-radius: 50%;
#             background-color: #EF4444;
#         }}

#         /* Chat Message Bubbles */
#         div[data-testid="stChatMessage"] {{
#             background-color: var(--bg-card) !important;
#             border: 1px solid var(--border) !important;
#             border-radius: 12px !important;
#             padding: 0.95rem 1.2rem !important;
#             margin-bottom: 0.75rem !important;
#             box-shadow: var(--shadow);
#             animation: fadeIn 0.2s ease-out;
#         }}

#         /* Docked Bottom Chat Input Styling (Gemini / Claude Style) */
#         div[data-testid="stChatInput"] {{
#             background-color: var(--bg-card) !important;
#             border: 1px solid var(--border) !important;
#             border-radius: 14px !important;
#             box-shadow: var(--shadow) !important;
#         }}

#         div[data-testid="stChatInput"]:focus-within {{
#             border-color: var(--accent) !important;
#         }}

#         .glass-card {{
#             background: var(--bg-card);
#             border: 1px solid var(--border);
#             border-radius: 10px;
#             padding: 0.85rem 1.1rem;
#             margin-bottom: 0.65rem;
#             box-shadow: var(--shadow);
#         }}

#         .citation-badge {{
#             display: inline-block;
#             background: var(--accent-soft);
#             color: var(--accent) !important;
#             border: 1px solid var(--accent);
#             border-radius: 6px;
#             padding: 2px 8px;
#             font-size: 0.73rem;
#             font-weight: 600;
#             margin-right: 6px;
#             margin-bottom: 4px;
#         }}

#         .telemetry-bar {{
#             font-size: 0.76rem;
#             color: var(--text-sec) !important;
#             margin-top: 0.5rem;
#             padding-top: 0.45rem;
#             border-top: 1px dashed var(--border);
#             display: flex;
#             flex-wrap: wrap;
#             gap: 14px;
#         }}

#         .stButton > button {{
#             background-color: var(--bg-card) !important;
#             color: var(--text-pri) !important;
#             border: 1px solid var(--border) !important;
#             border-radius: 8px !important;
#             font-weight: 500 !important;
#         }}

#         .stButton > button:hover {{
#             border-color: var(--accent) !important;
#             background-color: var(--accent-soft) !important;
#         }}
#         </style>
#         """,
#         unsafe_allow_html=True,
#     )


# inject_custom_css(st.session_state.theme)


# # -----------------------------------------------------------------------------
# # 4. ADVANCED RAG RETRIEVAL & STREAMING PIPELINE (ALL 4 TECHNIQUES)
# # -----------------------------------------------------------------------------
# def run_advanced_rag_stream(
#     query: str,
#     model_name: str,
#     top_k: int,
#     temperature: float,
#     selected_doc: str,
#     use_hyde: bool,
#     use_multihop: bool,
#     use_reranker: bool,
#     use_compression: bool,
#     chat_history: list,
#     status_container=None,
# ):
#     """
#     Executes the 4-stage Advanced RAG Pipeline and returns a live token stream:
#       1. Query Expansion + HyDE (Hypothetical Document Embeddings)
#       2. Multi-Hop Hybrid Retrieval (Dense MMR + Lexical TF-IDF via RRF)
#       3. Cross-Encoder Reranking
#       4. Contextual Sentence Compression
#     """
#     t0 = time.perf_counter()
#     vectorstore = get_cached_vectorstore()
#     cross_encoder = get_cached_reranker() if use_reranker else None
#     llm = OllamaLLM(model=model_name, temperature=temperature)

#     trace_info: Dict[str, Any] = {
#         "expanded_queries": [query],
#         "hop2_codes": [],
#         "candidates_count": 0,
#         "final_count": 0,
#     }

#     # --- STAGE 1: QUERY EXPANSION & HyDE ---
#     search_queries = [query]
#     if use_hyde:
#         if status_container:
#             status_container.write("🪄 **Stage 1:** Generating HyDE hypothetical passage & sub-queries...")
#         hyde_prompt = (
#             "Given the university question below, write 2 short search queries for handbook lookup "
#             "and 1 concise hypothetical handbook sentence answering it.\n"
#             f"Question: {query}\n"
#             "Format:\nQ1: <query>\nQ2: <query>\nHYDE: <sentence>"
#         )
#         try:
#             fast_llm = OllamaLLM(model=model_name, temperature=0.1)
#             raw_exp = fast_llm.invoke(hyde_prompt)
#             for line in raw_exp.splitlines():
#                 line = line.strip()
#                 if line.upper().startswith(("Q1:", "Q2:", "HYDE:")):
#                     val = line.split(":", 1)[1].strip()
#                     if len(val) > 5:
#                         search_queries.append(val)
#         except Exception:
#             pass
#     trace_info["expanded_queries"] = search_queries[:4]

#     # --- STAGE 2: HYBRID + MULTI-HOP RETRIEVAL ---
#     if status_container:
#         status_container.write("🕸️ **Stage 2:** Executing Hybrid RRF (Dense MMR + Lexical TF-IDF) & Multi-Hop lookup...")

#     doc_map: Dict[str, Document] = {}
#     rrf_scores: Dict[str, float] = {}

#     search_kwargs: Dict[str, Any] = {"k": max(top_k + 2, 6), "fetch_k": max(top_k * 4, 16)}
#     if selected_doc != "All Indexed Documents":
#         search_kwargs["filter"] = {"filename": selected_doc}

#     mmr_retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs=search_kwargs)

#     for q in search_queries[:4]:
#         try:
#             dense_docs = mmr_retriever.invoke(q)
#             for rank, doc in enumerate(dense_docs):
#                 key = f"{doc.metadata.get('file_hash', '')}_{doc.metadata.get('page', 0)}_{hash(doc.page_content)}"
#                 doc_map[key] = doc
#                 rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)
#         except Exception:
#             continue

#     # Lexical TF-IDF Retrieval for exact course codes (e.g., CS303.3, MA301.3)
#     try:
#         where_filter = {"filename": selected_doc} if selected_doc != "All Indexed Documents" else None
#         all_data = vectorstore.get(where=where_filter, include=["documents", "metadatas"])
#         corpus_texts = all_data.get("documents", [])
#         corpus_metas = all_data.get("metadatas", [])

#         if corpus_texts:
#             vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
#             tfidf_mat = vec.fit_transform(corpus_texts)
#             q_vec = vec.transform([query])
#             sims = cosine_similarity(q_vec, tfidf_mat).flatten()
#             top_idx = np.argsort(sims)[::-1][:8]
#             for rank, idx in enumerate(top_idx):
#                 if sims[idx] > 0.04:
#                     doc = Document(page_content=corpus_texts[idx], metadata=corpus_metas[idx] or {})
#                     key = f"{doc.metadata.get('file_hash', '')}_{doc.metadata.get('page', 0)}_{hash(doc.page_content)}"
#                     doc_map[key] = doc
#                     rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (60 + rank + 1)
#     except Exception:
#         pass

#     sorted_keys = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
#     candidates = [doc_map[k] for k in sorted_keys[:10]]

#     # Multi-Hop (Hop 2): Follow up on discovered module codes
#     if use_multihop and candidates:
#         hop1_text = " ".join(d.page_content for d in candidates[:3])
#         found_codes = set(re.findall(r"\b[A-Z]{2}\d{3}(?:\.\d)?\b", hop1_text))
#         query_codes = set(re.findall(r"\b[A-Z]{2}\d{3}(?:\.\d)?\b", query.upper()))
#         new_codes = list(found_codes - query_codes)[:3]
#         if new_codes:
#             trace_info["hop2_codes"] = new_codes
#             hop2_q = f"{query} {' '.join(new_codes)}"
#             try:
#                 hop2_docs = vectorstore.similarity_search(hop2_q, k=3)
#                 for doc in hop2_docs:
#                     key = f"{doc.metadata.get('file_hash', '')}_{doc.metadata.get('page', 0)}_{hash(doc.page_content)}"
#                     if key not in doc_map:
#                         doc_map[key] = doc
#                         candidates.append(doc)
#             except Exception:
#                 pass

#     trace_info["candidates_count"] = len(candidates)

#     # --- STAGE 3: CROSS-ENCODER RERANKING ---
#     if use_reranker and cross_encoder is not None and candidates:
#         if status_container:
#             status_container.write(f"🎯 **Stage 3:** Reranking {len(candidates)} candidate chunks with Cross-Encoder...")
#         try:
#             pairs = [[query, d.page_content] for d in candidates]
#             scores = cross_encoder.predict(pairs)
#             scored = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
#             reranked_docs = []
#             for d, sc in scored[:top_k]:
#                 d.metadata["rerank_score"] = round(float(sc), 3)
#                 reranked_docs.append(d)
#         except Exception:
#             reranked_docs = candidates[:top_k]
#     else:
#         reranked_docs = candidates[:top_k]

#     # --- STAGE 4: CONTEXTUAL COMPRESSION ---
#     if use_compression and reranked_docs:
#         if status_container:
#             status_container.write("✂️ **Stage 4:** Applying contextual sentence compression...")
#         compressed_docs: List[Document] = []
#         for d in reranked_docs:
#             sentences = [
#                 s.strip()
#                 for s in re.split(r"(?<=[.!?])\s+|\n+", d.page_content)
#                 if len(s.strip()) > 15
#             ]
#             if len(sentences) <= 4 or cross_encoder is None:
#                 compressed_docs.append(d)
#                 continue
#             try:
#                 s_pairs = [[query, s] for s in sentences]
#                 s_scores = cross_encoder.predict(s_pairs)
#                 keep_n = max(3, int(len(sentences) * 0.65))
#                 keep_idx = sorted(np.argsort(s_scores)[::-1][:keep_n])
#                 compressed_text = " ".join(sentences[i] for i in keep_idx)
#                 compressed_docs.append(Document(page_content=compressed_text, metadata=dict(d.metadata)))
#             except Exception:
#                 compressed_docs.append(d)
#         final_docs = compressed_docs
#     else:
#         final_docs = reranked_docs

#     trace_info["final_count"] = len(final_docs)
#     retrieval_time = time.perf_counter() - t0

#     # --- STAGE 5: FORMAT PROMPT & STREAM RESPONSE ---
#     context_blocks = []
#     for idx, doc in enumerate(final_docs, 1):
#         fname = doc.metadata.get("filename", "University Document")
#         page = doc.metadata.get("page", 0) + 1
#         score = doc.metadata.get("rerank_score", "N/A")
#         context_blocks.append(
#             f"[Source {idx}: {fname} | Page {page} | Score: {score}]\n{doc.page_content.strip()}"
#         )

#     context_text = (
#         "\n\n---\n\n".join(context_blocks)
#         if context_blocks
#         else "No matching context found in the vector database."
#     )

#     recent_turns = ""
#     for msg in chat_history[-4:]:
#         role_label = "Student" if msg["role"] == "user" else "Assistant"
#         recent_turns += f"{role_label}: {msg['content']}\n"

#     prompt_template = PromptTemplate.from_template(
#         "You are the University AI Assistant, an academic advisor grounded strictly in official university handbooks.\n"
#         "Answer the student's question accurately using ONLY the provided Context below.\n"
#         "- Cite the source document and page number naturally when stating facts (e.g., [Page X]).\n"
#         "- Format lists, module codes, and degree requirements cleanly using Markdown bullet points.\n"
#         "- If the answer is not present in the context, state clearly that the uploaded university documents do not contain that information.\n\n"
#         "Recent Conversation:\n{history}\n\n"
#         "Retrieved University Context:\n{context}\n\n"
#         "Student Question: {question}\n\n"
#         "Grounded Answer:"
#     )

#     final_prompt = prompt_template.format(
#         history=recent_turns.strip() or "None",
#         context=context_text,
#         question=query,
#     )

#     stream_gen = llm.stream(final_prompt)
#     return stream_gen, final_docs, retrieval_time, trace_info


# # -----------------------------------------------------------------------------
# # 5. SIDEBAR: CONTROLS, ADVANCED RAG TOGGLES & DATA SYNC
# # -----------------------------------------------------------------------------
# ollama_ok, available_models = get_ollama_status_and_models()
# total_chunks, doc_chunk_map = get_indexed_stats_cached()

# with st.sidebar:
#     st.markdown("### ⚙️ Workspace Controls")

#     t_col1, t_col2 = st.columns(2)
#     with t_col1:
#         if st.button(
#             "☀️ Light" if st.session_state.theme == "dark" else "🌙 Dark",
#             use_container_width=True,
#         ):
#             st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
#             st.rerun()
#     with t_col2:
#         if st.button("🗑️ Clear Chat", use_container_width=True):
#             st.session_state.messages = []
#             st.rerun()

#     st.divider()

#     st.markdown("#### 🧠 Model & Scope")
#     llm_model = st.selectbox(
#         "Generation LLM (Ollama)",
#         options=available_models,
#         index=0,
#         help="Automatically lists your installed Ollama models.",
#     )

#     doc_options = ["All Indexed Documents"] + sorted(list(doc_chunk_map.keys()))
#     selected_doc_scope = st.selectbox(
#         "🎯 Document Scope Filter",
#         options=doc_options,
#         index=0,
#     )

#     top_k_slider = st.slider("Retrieved Chunks (k)", min_value=2, max_value=8, value=4)
#     temp_slider = st.slider("Model Temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.05)

#     st.divider()

#     st.markdown("#### 🚀 Advanced RAG Modules")
#     use_reranker = st.toggle("🎯 Cross-Encoder Reranking", value=True, help="Re-scores retrieved chunks using ms-marco-MiniLM CrossEncoder.")
#     use_multihop = st.toggle("🕸️ Multi-Hop + Hybrid RRF", value=True, help="Combines Dense MMR + Lexical TF-IDF and performs 2-hop course code lookup.")
#     use_compression = st.toggle("✂️ Contextual Compression", value=True, help="Strips irrelevant sentences from chunks before generation.")
#     use_hyde = st.toggle("🪄 HyDE Query Expansion", value=False, help="Generates a hypothetical answer & sub-queries before searching (adds ~2s latency).")

#     st.divider()

#     st.markdown("#### 📥 Quick Data Sync")
#     if st.button("🔄 Sync Local `data/` Folder", use_container_width=True):
#         with st.spinner("Indexing PDFs in data/..."):
#             synced = sync_local_data_folder()
#             if synced:
#                 for m in synced:
#                     st.success(m)
#                 st.rerun()
#             else:
#                 st.toast("All PDFs in data/ are already indexed!", icon="✅")

#     if st.session_state.messages:
#         chat_export = json.dumps(st.session_state.messages, indent=2)
#         st.download_button(
#             "📤 Export Chat Log (.json)",
#             data=chat_export,
#             file_name="rag_chat_session.json",
#             mime="application/json",
#             use_container_width=True,
#         )

#     st.caption(
#         f"📦 **Vector DB:** `{COLLECTION}`  \n"
#         f"🧩 **Indexed Chunks:** `{total_chunks}`  \n"
#         f"🔢 **Embeddings:** `{EMBEDDING_MODEL}`"
#     )


# # -----------------------------------------------------------------------------
# # 6. TOP HERO HEADER & NON-JUMPING VIEW SWITCHER
# # -----------------------------------------------------------------------------
# status_dot = "dot-online" if ollama_ok else "dot-offline"
# status_text = f"Ollama Online · {llm_model}" if ollama_ok else "Ollama Offline (Run `ollama serve`)"

# st.markdown(
#     f"""
#     <div class="hero-header">
#         <div>
#             <div class="hero-title">🎓 University AI Assistant</div>
#             <div class="hero-subtitle">
#                 Advanced Hybrid RAG · Reranking, Multi-Hop, HyDE &amp; Contextual Compression
#             </div>
#         </div>
#         <div class="status-pill">
#             <span class="{status_dot}"></span>
#             <span>{status_text}</span>
#         </div>
#     </div>
#     """,
#     unsafe_allow_html=True,
# )

# # Using segmented_control instead of st.tabs keeps st.chat_input docked to the bottom!
# selected_view = st.segmented_control(
#     "Workspace View",
#     options=[
#         "💬 AI Chat",
#         "📖 Document Reader & Chunks",
#         "📥 Data Ingestion Hub",
#     ],
#     default=st.session_state.active_view,
#     label_visibility="collapsed",
# )
# if selected_view and selected_view != st.session_state.active_view:
#     st.session_state.active_view = selected_view
#     st.rerun()


# # =============================================================================
# # VIEW 1: AI CHAT WORKSPACE (GEMINI / CHATGPT STABLE LAYOUT)
# # =============================================================================
# if st.session_state.active_view == "💬 AI Chat":
#     if total_chunks == 0:
#         st.warning(
#             "Your Chroma vector database is currently empty! Click **🔄 Sync Local `data/` Folder** in the sidebar or switch to **📥 Data Ingestion Hub** to upload a PDF."
#         )

#     # Dedicated container for all chat messages (always renders ABOVE the docked chat_input)
#     chat_feed_container = st.container()

#     with chat_feed_container:
#         # Show starter prompt chips when chat is empty
#         if not st.session_state.messages:
#             st.markdown("##### ✨ Suggested University Handbook Queries")
#             c1, c2, c3 = st.columns(3)
#             starters = [
#                 "What is computer science according to the handbook?",
#                 "In the computer science degree program, what are the main subjects?",
#                 "What are the core modules and credit requirements?",
#             ]
#             for col, text in zip([c1, c2, c3], starters):
#                 with col:
#                     if st.button(text, use_container_width=True):
#                         st.session_state.pending_prompt = text
#                         st.rerun()

#         # Render existing conversation history in order
#         for message in st.session_state.messages:
#             with st.chat_message(
#                 message["role"],
#                 avatar="🧑‍🎓" if message["role"] == "user" else "🎓",
#             ):
#                 st.markdown(message["content"])

#                 if message["role"] == "assistant" and message.get("sources"):
#                     tel = message.get("telemetry", {})
#                     st.markdown(
#                         f"""
#                         <div class="telemetry-bar">
#                             <span>⚡ Retrieval: <b>{tel.get('retrieval_s', 0):.2f}s</b></span>
#                             <span>⏱️ Total: <b>{tel.get('total_s', 0):.2f}s</b></span>
#                             <span>🎯 Candidates: <b>{tel.get('candidates', 0)} → {len(message['sources'])} chunks</b></span>
#                         </div>
#                         """,
#                         unsafe_allow_html=True,
#                     )
#                     with st.expander("🔍 View Verified Source Passages & Rerank Scores"):
#                         for idx, src in enumerate(message["sources"], 1):
#                             score_badge = (
#                                 f"<span class='citation-badge'>🎯 Score: {src['score']}</span>"
#                                 if src.get("score") not in (None, "N/A")
#                                 else ""
#                             )
#                             st.markdown(
#                                 f"""
#                                 <div class="glass-card">
#                                     <span class="citation-badge">Source {idx}</span>
#                                     <span class="citation-badge">📄 {src['filename']}</span>
#                                     <span class="citation-badge">📍 Page {src['page']}</span>
#                                     {score_badge}
#                                     <p style="margin-top: 8px; font-size: 0.85rem; line-height: 1.55;">
#                                         {src['snippet']}
#                                     </p>
#                                 </div>
#                                 """,
#                                 unsafe_allow_html=True,
#                             )

#     # DOCKED BOTTOM CHAT INPUT (Placed at root level so it NEVER jumps into the middle of messages)
#     typed_query = st.chat_input("Ask your university question...")
#     user_query = typed_query or st.session_state.pending_prompt
#     if st.session_state.pending_prompt:
#         st.session_state.pending_prompt = None

#     if user_query:
#         st.session_state.messages.append({"role": "user", "content": user_query})

#         # Render the new user message and assistant response INSIDE chat_feed_container (above input bar!)
#         with chat_feed_container:
#             with st.chat_message("user", avatar="🧑‍🎓"):
#                 st.markdown(user_query)

#             with st.chat_message("assistant", avatar="🎓"):
#                 if not ollama_ok:
#                     st.error("Cannot connect to Ollama at http://localhost:11434. Please ensure Ollama is running.")
#                 else:
#                     try:
#                         t_start = time.perf_counter()
#                         with st.status("🧠 Running Advanced RAG Pipeline...", expanded=False) as status_box:
#                             stream_gen, retrieved_docs, ret_time, trace_info = run_advanced_rag_stream(
#                                 query=user_query,
#                                 model_name=llm_model,
#                                 top_k=top_k_slider,
#                                 temperature=temp_slider,
#                                 selected_doc=selected_doc_scope,
#                                 use_hyde=use_hyde,
#                                 use_multihop=use_multihop,
#                                 use_reranker=use_reranker,
#                                 use_compression=use_compression,
#                                 chat_history=st.session_state.messages[:-1],
#                                 status_container=status_box,
#                             )
#                             status_box.update(
#                                 label=f"✅ Retrieved & reranked {len(retrieved_docs)} chunks in {ret_time:.2f}s",
#                                 state="complete",
#                                 expanded=False,
#                             )

#                         full_response = st.write_stream(stream_gen)
#                         total_time = time.perf_counter() - t_start

#                         serialized_sources = []
#                         for d in retrieved_docs:
#                             serialized_sources.append(
#                                 {
#                                     "filename": d.metadata.get("filename", "Unknown PDF"),
#                                     "page": d.metadata.get("page", 0) + 1,
#                                     "score": d.metadata.get("rerank_score", "N/A"),
#                                     "snippet": d.page_content[:500] + "..."
#                                     if len(d.page_content) > 500
#                                     else d.page_content,
#                                 }
#                             )

#                         telemetry_data = {
#                             "retrieval_s": ret_time,
#                             "total_s": total_time,
#                             "candidates": trace_info.get("candidates_count", len(serialized_sources)),
#                         }

#                         st.markdown(
#                             f"""
#                             <div class="telemetry-bar">
#                                 <span>⚡ Retrieval: <b>{ret_time:.2f}s</b></span>
#                                 <span>⏱️ Total: <b>{total_time:.2f}s</b></span>
#                                 <span>🎯 Candidates: <b>{telemetry_data['candidates']} → {len(serialized_sources)} chunks</b></span>
#                             </div>
#                             """,
#                             unsafe_allow_html=True,
#                         )

#                         if serialized_sources:
#                             with st.expander("🔍 View Verified Source Passages & Rerank Scores"):
#                                 for idx, src in enumerate(serialized_sources, 1):
#                                     score_badge = (
#                                         f"<span class='citation-badge'>🎯 Score: {src['score']}</span>"
#                                         if src.get("score") not in (None, "N/A")
#                                         else ""
#                                     )
#                                     st.markdown(
#                                         f"""
#                                         <div class="glass-card">
#                                             <span class="citation-badge">Source {idx}</span>
#                                             <span class="citation-badge">📄 {src['filename']}</span>
#                                             <span class="citation-badge">📍 Page {src['page']}</span>
#                                             {score_badge}
#                                             <p style="margin-top: 8px; font-size: 0.85rem; line-height: 1.55;">
#                                                 {src['snippet']}
#                                             </p>
#                                         </div>
#                                         """,
#                                         unsafe_allow_html=True,
#                                     )

#                         st.session_state.messages.append(
#                             {
#                                 "role": "assistant",
#                                 "content": full_response,
#                                 "sources": serialized_sources,
#                                 "telemetry": telemetry_data,
#                             }
#                         )

#                     except Exception as e:
#                         st.error(
#                             f"Generation Error: {e}\n\nVerify `ollama pull {llm_model}` and `ollama pull {EMBEDDING_MODEL}` have completed."
#                         )


# # =============================================================================
# # VIEW 2: DOCUMENT READER & CHUNK EXPLORER (ISOLATED FRAGMENT - NO FULL RELOAD)
# # =============================================================================
# @st.fragment
# def render_document_reader():
#     st.markdown("#### 📖 Interactive Document Reader & Vector Chunk Inspector")
#     pdf_files = list_documents()

#     if not pdf_files:
#         st.info("No PDF files found in the `data/` directory yet.")
#         return

#     reader_col1, reader_col2 = st.columns([2, 1])
#     with reader_col1:
#         selected_pdf_path = st.selectbox(
#             "Select a Stored PDF from `data/`",
#             options=pdf_files,
#             format_func=lambda p: p.name,
#         )
#     with reader_col2:
#         view_mode = st.radio(
#             "View Mode",
#             options=["📄 Visual Page + Text", "🧩 ChromaDB Vector Chunks"],
#             horizontal=True,
#         )

#     if selected_pdf_path and selected_pdf_path.exists():
#         doc_pdf = fitz.open(str(selected_pdf_path))
#         num_pages = len(doc_pdf)

#         if view_mode == "📄 Visual Page + Text":
#             ctrl_col1, ctrl_col2 = st.columns([1, 2])
#             with ctrl_col1:
#                 page_num = st.number_input(
#                     f"Page (1 to {num_pages})",
#                     min_value=1,
#                     max_value=max(1, num_pages),
#                     value=1,
#                 )
#             with ctrl_col2:
#                 keyword_search = st.text_input(
#                     "🔎 Search keyword inside this PDF",
#                     placeholder="e.g., CS303.3, Cryptography, Honours...",
#                 )

#             if keyword_search.strip():
#                 matches = []
#                 for p_idx in range(num_pages):
#                     txt = doc_pdf[p_idx].get_text("text")
#                     if keyword_search.lower() in txt.lower():
#                         matches.append(p_idx + 1)
#                 if matches:
#                     st.success(
#                         f"Found **'{keyword_search}'** on Page(s): {', '.join(map(str, matches[:20]))}"
#                     )
#                 else:
#                     st.warning(f"No exact match found for '{keyword_search}'.")

#             page_obj = doc_pdf[page_num - 1]
#             pix = page_obj.get_pixmap(dpi=150)
#             img_bytes = pix.tobytes("png")
#             extracted_text = page_obj.get_text("text")

#             vis_col, txt_col = st.columns([1.15, 1])
#             with vis_col:
#                 st.markdown(f"**Page {page_num} Visual Render**")
#                 st.image(img_bytes, use_container_width=True)
#             with txt_col:
#                 st.markdown(f"**Page {page_num} Extracted Raw Text (PyMuPDF)**")
#                 st.text_area(
#                     "Extracted Text",
#                     value=extracted_text
#                     if extracted_text.strip()
#                     else "[No extractable text on this page]",
#                     height=600,
#                     label_visibility="collapsed",
#                 )
#         else:
#             vs = get_cached_vectorstore()
#             raw_bytes = selected_pdf_path.read_bytes()
#             f_hash = hashlib.sha256(raw_bytes).hexdigest()
#             chunk_data = vs.get(
#                 where={"file_hash": f_hash}, include=["documents", "metadatas"]
#             )
#             docs_list = chunk_data.get("documents", [])
#             metas_list = chunk_data.get("metadatas", [])

#             st.markdown(
#                 f"Showing **{len(docs_list)}** indexed chunks in ChromaDB for `{selected_pdf_path.name}` (SHA-256 prefix: `{f_hash[:12]}`):"
#             )
#             for idx, (c_text, c_meta) in enumerate(
#                 zip(docs_list[:30], metas_list[:30]), 1
#             ):
#                 p_no = c_meta.get("page", 0) + 1
#                 st.markdown(
#                     f"""
#                     <div class="glass-card">
#                         <span class="citation-badge">Chunk #{idx}</span>
#                         <span class="citation-badge">Page {p_no}</span>
#                         <span class="citation-badge">{len(c_text)} chars</span>
#                         <p style="margin-top: 8px; font-size: 0.85rem; white-space: pre-wrap;">{c_text}</p>
#                     </div>
#                     """,
#                     unsafe_allow_html=True,
#                 )
#         doc_pdf.close()


# if st.session_state.active_view == "📖 Document Reader & Chunks":
#     render_document_reader()


# # =============================================================================
# # VIEW 3: DATA INGESTION & KNOWLEDGE BASE MANAGEMENT
# # =============================================================================
# if st.session_state.active_view == "📥 Data Ingestion Hub":
#     st.markdown("#### 📥 Feed Documents into the RAG Pipeline")
#     st.write(
#         "Upload university handbooks, syllabus PDFs, or module guides. Each document is validated, SHA-256 fingerprinted to prevent duplicates, split into 1,000-character overlapping chunks, and embedded with `qwen3-embedding:0.6b`."
#     )

#     main_uploads = st.file_uploader(
#         "Drag and drop PDF files here",
#         type=["pdf"],
#         accept_multiple_files=True,
#         key="main_tab_uploader",
#     )

#     if main_uploads:
#         if st.button("🚀 Start Ingestion Pipeline", use_container_width=True):
#             progress = st.progress(0)
#             for idx, uploaded_pdf in enumerate(main_uploads, 1):
#                 try:
#                     with st.spinner(f"Indexing {uploaded_pdf.name}..."):
#                         res_message = ingest_pdf(uploaded_pdf)
#                         st.success(f"✅ {res_message}")
#                 except Exception as exc:
#                     st.error(f"❌ Failed on {uploaded_pdf.name}: {exc}")
#                 progress.progress(idx / len(main_uploads))
#             get_indexed_stats_cached.clear()
#             time.sleep(0.5)
#             st.rerun()

#     st.divider()
#     st.markdown("#### 🗂️ Indexed Knowledge Base Inventory")

#     if not doc_chunk_map:
#         st.info("No documents are currently indexed in ChromaDB.")
#     else:
#         for fname, count in sorted(doc_chunk_map.items()):
#             col_info, col_action = st.columns([4, 1])
#             with col_info:
#                 st.markdown(
#                     f"""
#                     <div class="glass-card" style="display:flex; justify-content:space-between; align-items:center;">
#                         <div>
#                             <b>📄 {fname}</b><br>
#                             <span style="font-size:0.8rem; color:var(--text-sec);">Collection: {COLLECTION}</span>
#                         </div>
#                         <span class="citation-badge">{count} Vector Chunks</span>
#                     </div>
#                     """,
#                     unsafe_allow_html=True,
#                 )
#             with col_action:
#                 if st.button("🗑️ Remove", key=f"del_{fname}", use_container_width=True):
#                     vs = get_cached_vectorstore()
#                     existing = vs.get(where={"filename": fname})
#                     if existing.get("ids"):
#                         vs.delete(ids=existing["ids"])
#                     for p in list_documents():
#                         if p.name.endswith(fname):
#                             p.unlink(missing_ok=True)
#                     get_indexed_stats_cached.clear()
#                     st.rerun()


















# ###Lecture give code:
# # import streamlit as st

# # from ingest import ingest_pdf, list_documents
# # from rag_pipeline import ask_university

# # st.set_page_config(
# #     page_title="University AI Assistant",
# #     page_icon="🎓",
# #     layout="wide"
# # )

# # st.title("🎓 University AI Assistant")
# # st.caption("Document-based University Knowledge System")

# # # Sidebar: Document management
# # with st.sidebar:
# #     st.header("📚 Knowledge Base")

# #     uploaded_files = st.file_uploader(
# #         "Upload university PDF documents",
# #         type=["pdf"],
# #         accept_multiple_files=True
# #     )

# #     if st.button("Process Documents", type="primary"):
# #         if uploaded_files:
# #             progress = st.progress(0)

# #             for i, uploaded_file in enumerate(uploaded_files):
# #                 try:
# #                     with st.spinner(
# #                         f"Processing {uploaded_file.name}..."
# #                     ):
# #                         message = ingest_pdf(uploaded_file)
# #                     st.success(message)

# #                 except Exception as e:
# #                     st.error(
# #                         f"Failed: {uploaded_file.name} - {e}"
# #                     )

# #                 progress.progress(
# #                     (i + 1) / len(uploaded_files)
# #                 )
# #         else:
# #             st.warning("Please select PDF files first.")

# #     st.divider()
# #     st.subheader("Stored Documents")

# #     documents = list_documents()

# #     if documents:
# #         st.write(f"PDF files: {len(documents)}")
# #         for doc in documents:
# #             st.write(f"📄 {doc.name}")
# #     else:
# #         st.info("No PDFs stored yet.")


# # # Chat interface
# # st.header("💬 Ask the University Assistant")

# # if "messages" not in st.session_state:
# #     st.session_state.messages = []

# # # Display conversation history
# # for message in st.session_state.messages:
# #     with st.chat_message(message["role"]):
# #         st.markdown(message["content"])

# #         if message.get("sources"):
# #             with st.expander("View Retrieved Sources"):
# #                 for i, source in enumerate(
# #                     message["sources"], start=1
# #                 ):
# #                     st.write(
# #                         f"[Source {i}] "
# #                         f"{source['document']} "
# #                         f"— Page {source['page']}"
# #                     )

# # question = st.chat_input(
# #     "Ask a question about the university..."
# # )

# # if question:
# #     st.session_state.messages.append({
# #         "role": "user",
# #         "content": question
# #     })

# #     with st.chat_message("user"):
# #         st.write(question)

# #     with st.chat_message("assistant"):
# #         with st.spinner("Searching university documents..."):
# #             try:
# #                 result = ask_university(question)

# #                 st.markdown(result["answer"])

# #                 if result["sources"]:
# #                     with st.expander("View Retrieved Sources"):
# #                         for i, source in enumerate(
# #                             result["sources"], start=1
# #                         ):
# #                             st.write(
# #                                 f"[Source {i}] "
# #                                 f"{source['document']} "
# #                                 f"— Page {source['page']}"
# #                             )

# #                 st.session_state.messages.append({
# #                     "role": "assistant",
# #                     "content": result["answer"],
# #                     "sources": result["sources"]
# #                 })

# #             except Exception as e:
# #                 st.error(f"Error: {e}")
