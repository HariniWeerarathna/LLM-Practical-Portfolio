from pathlib import Path
import hashlib
import re
import logging
import networkx as nx

# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import PyMuPDFLoader
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings
# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma

# Setup basic logging for the ingestion pipeline
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION = "university_knowledge"

# Ensure directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH.mkdir(parents=True, exist_ok=True)


_PROGRAM_ALIASES = {
    "bsc in management information systems special":
        "Bachelor of Science in Management Information Systems (Special)",
    "bsc hons in software engineering":
        "Bachelor of Science (Honours) in Software Engineering",
    "bsc honours in software engineering":
        "Bachelor of Science (Honours) in Software Engineering",
    "bsc hons in computer science":
        "Bachelor of Science (Honours) in Computer Science",
    "bsc honours in computer science":
        "Bachelor of Science (Honours) in Computer Science",
    "bsc hons in computer networks":
        "Bachelor of Science (Honours) in Computer Networks",
    "bsc honours in computer networks":
        "Bachelor of Science (Honours) in Computer Networks",
    "bsc in multimedia": "Bachelor of Science in Multimedia",
}
_PROGRAM_SHORT_NAMES = {
    "Bachelor of Science in Management Information Systems (Special)":
        "BSc in Management Information Systems (Special)|BSc MIS (Special)",
    "Bachelor of Science (Honours) in Software Engineering":
        "BSc (Honours) in Software Engineering|BSc (Hons) in Software Engineering",
    "Bachelor of Science (Honours) in Computer Science":
        "BSc (Honours) in Computer Science|BSc (Hons) in Computer Science",
    "Bachelor of Science (Honours) in Computer Networks":
        "BSc (Honours) in Computer Networks|BSc (Hons) in Computer Networks",
    "Bachelor of Science in Multimedia": "BSc in Multimedia",
}
_PROGRAM_HEADING_RE = re.compile(
    r"^(?:Bachelor of Science(?:\s*\(Honours\))?\s+in\s+.+|"
    r"BSc(?:\s*\((?:Hons|Honours)\))?\s+in\s+.+)$",
    re.IGNORECASE,
)
_MODULE_CODE_RE = re.compile(r"^([A-Z]{2}\s*\d{3,4}(?:\.\d)?)$", re.IGNORECASE)
_PREREQUISITE_RE = re.compile(
    r"\b(?:pre[- ]?requisites?|must have|prior to|required before|requires)\b",
    re.IGNORECASE,
)


def get_vectorstore():
    """Initialize and return the Chroma vector store."""
    try:
        embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
        return Chroma(
            collection_name=COLLECTION,
            embedding_function=embeddings,
            persist_directory=str(DB_PATH)
        )
    except Exception as e:
        logger.error(f"Failed to initialize vector store: {e}")
        raise RuntimeError(f"Vector store initialization failed: {e}")


def update_knowledge_graph(documents, file_hash: str) -> tuple[int, int]:
    """
    Extract academic entities and relationships from page-level PDF text.
    """
    graph_path = DB_PATH / "knowledge_graph.graphml"
    logger.info("Extracting Knowledge Graph facts from %s PDF pages...", len(documents))
    if graph_path.exists():
        try:
            graph = nx.read_graphml(str(graph_path))
        except Exception as exc:
            raise RuntimeError(f"Could not read existing knowledge graph: {exc}") from exc
    else:
        graph = nx.DiGraph()

    graph.remove_edges_from(
        [
            (source, target)
            for source, target, data in graph.edges(data=True)
            if data.get("label") == "RELATED_TO"
        ]
    )
    nodes_added, edges_added = extract_university_facts(
        documents,
        file_hash,
        graph,
    )

    nx.write_graphml(graph, str(graph_path))
    logger.info(
        "Knowledge Graph updated: added %s nodes and %s edges.",
        nodes_added,
        edges_added,
    )
    return nodes_added, edges_added


def _canonical_program_name(name: str) -> str:
    normalized = " ".join(re.findall(r"[a-z0-9]+", name.casefold()))
    return _PROGRAM_ALIASES.get(normalized, name)


def _program_heading(line: str) -> str | None:
    cleaned = re.sub(r"\s*\.{2,}\s*\d+\s*$", "", line).strip()
    if not _PROGRAM_HEADING_RE.fullmatch(cleaned):
        return None
    if re.search(r"\b(?:program|programme|aims|designed|offers)\b", cleaned, re.I):
        return None
    return _canonical_program_name(cleaned)


def _graph_node_id(prefix: str, value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return f"{prefix}::{slug}"


def _add_graph_node(graph, node_id: str, **attributes) -> bool:
    is_new = not graph.has_node(node_id)
    if is_new:
        graph.add_node(node_id, **attributes)
    else:
        for key, value in attributes.items():
            if value and not graph.nodes[node_id].get(key):
                graph.nodes[node_id][key] = value
    return is_new


def _add_graph_edge(graph, source: str, target: str, **attributes) -> bool:
    edge_key = (source, target)
    is_new = not graph.has_edge(*edge_key)
    if is_new:
        graph.add_edge(source, target, **attributes)
    else:
        edge = graph.edges[edge_key]
        for key, value in attributes.items():
            if value and not edge.get(key):
                edge[key] = value
    return is_new


def extract_university_facts(
    documents, file_hash: str, graph
) -> tuple[int, int]:
    """Extract programme, module, faculty, requirement, and explicit prerequisite facts."""
    node_count = 0
    edge_count = 0
    current_program_id = None
    filename = ""

    def add_node(node_id: str, **attributes) -> None:
        nonlocal node_count
        if _add_graph_node(graph, node_id, **attributes):
            node_count += 1

    def add_edge(source: str, target: str, **attributes) -> None:
        nonlocal edge_count
        if _add_graph_edge(graph, source, target, **attributes):
            edge_count += 1

    for document in documents:
        text = str(document.page_content)
        metadata = getattr(document, "metadata", {})
        filename = str(metadata.get("filename") or filename or "")
        page_number = int(metadata.get("page", 0)) + 1
        lines = [line.strip() for line in text.splitlines() if line.strip()]

        for index, line in enumerate(lines):
            program_name = _program_heading(line)
            if program_name:
                current_program_id = _graph_node_id("PROGRAMME", program_name)
                add_node(
                    current_program_id,
                    type="Programme",
                    name=program_name,
                    aliases=_PROGRAM_SHORT_NAMES.get(program_name, ""),
                    source_file=file_hash,
                )

            if current_program_id:
                duration_text = line
                if "duration" in line.casefold() and index + 1 < len(lines):
                    duration_text = f"{line} {lines[index + 1]}"
                duration_match = re.search(
                    r"\b(\d+)\s*(?:years?|yrs?)\b", duration_text, re.IGNORECASE
                )
                if duration_match and "duration" in duration_text.casefold():
                    duration_name = f"{duration_match.group(1)} years"
                    graph.nodes[current_program_id]["duration"] = duration_name
                    duration_id = _graph_node_id("DURATION", duration_name)
                    add_node(
                        duration_id,
                        type="Duration",
                        name=duration_name,
                        source_file=file_hash,
                    )
                    add_edge(
                        current_program_id,
                        duration_id,
                        label="HAS_DURATION",
                        file_hash=file_hash,
                        source_file=filename,
                        page=page_number,
                    )

            faculty_match = re.search(
                r"\b(Faculty|Department)\s+of\s+"
                r"((?:[A-Z][A-Za-z&-]*|and|of)(?:\s+(?:[A-Z][A-Za-z&-]*|and|of))*)",
                line,
            )
            if current_program_id and faculty_match:
                department_subject = re.split(
                    r"\s+(?:NSBM|University|is|at)\b",
                    faculty_match.group(2),
                )[0].strip()
                department_name = (
                    f"{faculty_match.group(1)} of {department_subject}"
                )
                department_id = _graph_node_id("DEPARTMENT", department_name)
                add_node(
                    department_id,
                    type="Department",
                    name=department_name,
                    source_file=file_hash,
                )
                add_edge(
                    current_program_id,
                    department_id,
                    label="OFFERED_BY",
                    file_hash=file_hash,
                    source_file=filename,
                    page=page_number,
                )

            code_match = _MODULE_CODE_RE.fullmatch(line)
            if code_match and current_program_id and index + 1 < len(lines):
                code = re.sub(r"\s+", " ", code_match.group(1)).upper()
                following_lines = lines[index + 1:index + 5]
                module_name = next(
                    (
                        candidate
                        for candidate in following_lines
                        if candidate.casefold()
                        not in {"module name", "credit", "value", "type", "core", "elective"}
                        and not re.fullmatch(r"\d+", candidate)
                    ),
                    "",
                )
                if not module_name:
                    continue
                module_key = re.sub(r"\s+", "", code)
                module_id = f"MODULE::{module_key}"
                add_node(
                    module_id,
                    type="Module",
                    name=module_name,
                    code=code,
                    source_file=file_hash,
                )
                credit = next(
                    (
                        candidate
                        for candidate in following_lines
                        if re.fullmatch(r"\d+", candidate)
                    ),
                    "",
                )
                module_type = next(
                    (
                        candidate
                        for candidate in following_lines
                        if candidate.casefold() in {"core", "elective"}
                    ),
                    "",
                )
                add_edge(
                    current_program_id,
                    module_id,
                    label="OFFERS",
                    module_type=module_type,
                    credits=credit,
                    file_hash=file_hash,
                    source_file=filename,
                    page=page_number,
                )
                if credit:
                    credit_name = f"{credit} credits"
                    credit_id = _graph_node_id("CREDIT_VALUE", credit_name)
                    add_node(
                        credit_id,
                        type="CreditValue",
                        name=credit_name,
                        source_file=file_hash,
                    )
                    add_edge(
                        module_id,
                        credit_id,
                        label="HAS_CREDITS",
                        file_hash=file_hash,
                        source_file=filename,
                        page=page_number,
                    )

            requirement_terms = (
                "internship",
                "dissertation",
                "award project",
                "final project",
                "industry placement",
            )
            if current_program_id and len(line) <= 240 and any(
                term in line.casefold() for term in requirement_terms
            ):
                requirement_id = _graph_node_id("REQUIREMENT", line)
                add_node(
                    requirement_id,
                    type="Requirement",
                    name=line,
                    source_file=file_hash,
                )
                add_edge(
                    current_program_id,
                    requirement_id,
                    label="HAS_REQUIREMENT",
                    file_hash=file_hash,
                    source_file=filename,
                    page=page_number,
                )

            if _PREREQUISITE_RE.search(line):
                codes = list(dict.fromkeys(
                    re.findall(r"\b[A-Z]{2}\s*\d{3,4}(?:\.\d)?\b", line, re.I)
                ))
                if len(codes) < 2:
                    continue
                normalized_codes = [
                    re.sub(r"\s+", "", code).upper() for code in codes
                ]
                code_pattern = r"[A-Z]{2}\s*\d{3,4}(?:\.\d)?"
                prerequisite_for = re.search(
                    rf"\bpre[- ]?requisites?\s+for\s+({code_pattern})",
                    line,
                    re.I,
                )
                prerequisite_relation = re.search(
                    rf"({code_pattern})\s+(?:is\s+)?pre[- ]?requisites?\s+for\s+"
                    rf"({code_pattern})",
                    line,
                    re.I,
                )
                if prerequisite_relation:
                    prerequisite_codes = [
                        re.sub(r"\s+", "", prerequisite_relation.group(1)).upper()
                    ]
                    dependent_code = re.sub(
                        r"\s+", "", prerequisite_relation.group(2)
                    ).upper()
                elif prerequisite_for:
                    dependent_code = re.sub(
                        r"\s+", "", prerequisite_for.group(1)
                    ).upper()
                    prerequisite_codes = [
                        code
                        for code in normalized_codes
                        if code != dependent_code
                    ]
                elif re.search(r"\bprior to\b|\brequired before\b", line, re.I):
                    prerequisite_codes = [normalized_codes[0]]
                    dependent_code = normalized_codes[-1]
                elif re.search(r"\brequires\b|\bmust have\b", line, re.I):
                    dependent_code = normalized_codes[0]
                    prerequisite_codes = normalized_codes[1:]
                else:
                    continue
                dependent_id = f"MODULE::{dependent_code}"
                add_node(
                    dependent_id,
                    type="Module",
                    code=dependent_code,
                    name=dependent_code,
                    source_file=file_hash,
                )
                for prerequisite_code in prerequisite_codes:
                    prerequisite_id = f"MODULE::{prerequisite_code}"
                    add_node(
                        prerequisite_id,
                        type="Module",
                        code=prerequisite_code,
                        name=prerequisite_code,
                        source_file=file_hash,
                    )
                    add_edge(
                        dependent_id,
                        prerequisite_id,
                        label="REQUIRES",
                        file_hash=file_hash,
                        source_file=filename,
                        page=page_number,
                    )

    return node_count, edge_count


def rebuild_knowledge_graph() -> tuple[list[str], int, int]:
    """Re-extract graph facts from every PDF already stored in data/."""
    pdf_files = list_documents()
    if not pdf_files:
        raise FileNotFoundError("No PDFs were found in the local data folder.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=2500,
        chunk_overlap=250,
    )
    graph = nx.DiGraph()
    results = []
    successful_files = 0

    for pdf_path in pdf_files:
        try:
            pdf_bytes = pdf_path.read_bytes()
            file_hash = hashlib.sha256(pdf_bytes).hexdigest()
            filename = re.sub(
                r"^[a-f0-9]{12}_",
                "",
                pdf_path.name,
                flags=re.IGNORECASE,
            )
            documents = PyMuPDFLoader(str(pdf_path)).load()
            chunks = splitter.split_documents(documents)
            for document in documents:
                document.metadata.update(
                    {
                        "file_hash": file_hash,
                        "filename": filename,
                    }
                )
            for chunk in chunks:
                chunk.metadata.update(
                    {
                        "file_hash": file_hash,
                        "filename": filename,
                    }
                )

            if not chunks:
                raise ValueError("No extractable text found in this PDF.")

            node_count = 0
            edge_count = 0
            fallback_nodes, fallback_edges = extract_university_facts(
                documents,
                file_hash,
                graph,
            )
            node_count += fallback_nodes
            edge_count += fallback_edges

            successful_files += 1
            results.append(
                f"{filename}: extracted {node_count} entities and {edge_count} relationships."
            )
        except Exception as exc:
            results.append(f"{pdf_path.name}: graph extraction failed: {exc}")

    if successful_files == 0:
        details = "; ".join(results)
        raise RuntimeError(f"Knowledge Graph rebuild failed. {details}")

    graph_path = DB_PATH / "knowledge_graph.graphml"
    nx.write_graphml(graph, str(graph_path))
    return results, graph.number_of_nodes(), graph.number_of_edges()


def ingest_pdf(uploaded_file) -> str:
    """
    Save and index a PDF uploaded through Streamlit or the local sync function.
    Optimized for university documents and handbooks.
    """
    try:
        pdf_bytes = uploaded_file.getvalue()
    except AttributeError:
        raise ValueError("Uploaded file must have a .getvalue() method.")

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    # Use a content hash to identify duplicate documents accurately
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Clean the original filename
    filename = Path(getattr(uploaded_file, "name", "unknown.pdf")).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    # Unique filename avoids overwriting other PDFs in the data directory
    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    # Check whether this exact PDF has already been indexed
    try:
        existing = vectorstore.get(
            where={"file_hash": file_hash},
            limit=1
        )
        if existing and existing.get("ids"):
            pdf_path.write_bytes(pdf_bytes)
            documents = PyMuPDFLoader(str(pdf_path)).load()
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=2500,
                chunk_overlap=250,
            )
            chunks = splitter.split_documents(documents)
            for document in documents:
                document.metadata.update(
                    {
                        "file_hash": file_hash,
                        "filename": filename,
                    }
                )
            try:
                nodes_added, edges_added = update_knowledge_graph(
                    documents,
                    file_hash,
                )
                return (
                    f"Already indexed: {filename}; Knowledge Graph added "
                    f"{nodes_added} entities and {edges_added} relationships"
                )
            except Exception as exc:
                logger.exception(
                    "Knowledge Graph rebuild failed for already-indexed %s",
                    filename,
                )
                return (
                    f"Already indexed: {filename}; Knowledge Graph rebuild failed: {exc}"
                )
    except Exception as e:
        logger.warning(f"Could not verify existing documents for {filename}: {e}")

    # Save PDF to data folder
    pdf_path.write_bytes(pdf_bytes)

    try:
        # Load PDF using PyMuPDF (fastest loader)
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        # Split university PDFs into larger chunks for efficient indexing
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2500,
            chunk_overlap=250
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError(f"No extractable text found in PDF: {filename}.")

        # Attach source metadata to every chunk for precise filtering
        for chunk in chunks:
            # Safely extract the page number, defaulting to 0 if missing
            page_num = chunk.metadata.get("page", 0)
            chunk.metadata = {
                "file_hash": file_hash,
                "filename": filename,
                "source": saved_name,
                "page": page_num
            }

        for document in documents:
            document.metadata.update(
                {
                    "file_hash": file_hash,
                    "filename": filename,
                    "source": saved_name,
                }
            )

        # Stable IDs prevent duplicate entries in ChromaDB
        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        logger.info(f"Adding {len(chunks)} chunks for {filename} to ChromaDB...")
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        try:
            nodes_added, edges_added = update_knowledge_graph(documents, file_hash)
        except Exception as exc:
            logger.exception("Knowledge Graph extraction failed for %s", filename)
            return (
                f"Successfully indexed {filename} ({len(chunks)} chunks), "
                f"but Knowledge Graph extraction failed: {exc}"
            )

        graph_message = (
            f"; Knowledge Graph added {nodes_added} entities and {edges_added} relationships"
        )
        if edges_added == 0:
            graph_message += " (no relationships were extracted)"
        return f"Successfully indexed {filename} ({len(chunks)} chunks){graph_message}"

    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")
        # Rollback: Remove any partially indexed chunks from ChromaDB
        try:
            partial = vectorstore.get(where={"file_hash": file_hash})
            if partial and partial.get("ids"):
                vectorstore.delete(ids=partial["ids"])
        except Exception as cleanup_error:
            logger.error(f"Failed to cleanup partial vectors: {cleanup_error}")

        # Rollback: Remove the raw PDF file if ingestion failed
        pdf_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to index {filename}: {str(e)}")


def list_documents() -> list[Path]:
    """Return the PDFs currently stored in the data folder."""
    if not DATA_DIR.exists():
        return []
    return sorted(DATA_DIR.glob("*.pdf"))






# from pathlib import Path
# import hashlib
# import re

# # pyrefly: ignore[missing-import]
# from langchain_community.document_loaders import PyMuPDFLoader
# # pyrefly: ignore[missing-import]
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# # pyrefly: ignore[missing-import]
# from langchain_ollama import OllamaEmbeddings
# # pyrefly: ignore[missing-import]
# from langchain_chroma import Chroma

# BASE_DIR = Path(__file__).resolve().parent
# DATA_DIR = BASE_DIR / "data"
# DB_PATH = BASE_DIR / "chroma_db"
# COLLECTION = "university_knowledge"

# DATA_DIR.mkdir(parents=True, exist_ok=True)


# def get_vectorstore():
#     embeddings = OllamaEmbeddings(
#         model="qwen3-embedding:0.6b"
#     )

#     return Chroma(
#         collection_name=COLLECTION,
#         embedding_function=embeddings,
#         persist_directory=str(DB_PATH)
#     )


# def ingest_pdf(uploaded_file):
#     """Save and index a PDF uploaded through Streamlit."""

#     pdf_bytes = uploaded_file.getvalue()

#     if not pdf_bytes.startswith(b"%PDF-"):
#         raise ValueError("The uploaded file is not a valid PDF.")

#     # Use a content hash to identify duplicate documents
#     file_hash = hashlib.sha256(pdf_bytes).hexdigest()

#     # Clean the original filename
#     filename = Path(uploaded_file.name).name
#     filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

#     # Unique filename avoids overwriting other PDFs
#     saved_name = f"{file_hash[:12]}_{filename}"
#     pdf_path = DATA_DIR / saved_name

#     vectorstore = get_vectorstore()

#     # Check whether this exact PDF has already been indexed
#     existing = vectorstore.get(
#         where={"file_hash": file_hash},
#         limit=1
#     )

#     if existing["ids"]:
#         return f"Already indexed: {filename}"

#     # Save PDF to data folder
#     pdf_path.write_bytes(pdf_bytes)

#     try:
#         # Load PDF
#         loader = PyMuPDFLoader(str(pdf_path))
#         documents = loader.load()

#         # Split into chunks
#         splitter = RecursiveCharacterTextSplitter(
#             chunk_size=1000,
#             chunk_overlap=150
#         )

#         chunks = splitter.split_documents(documents)

#         if not chunks:
#             raise ValueError("No extractable text found in PDF.")

#         # Attach source information to every chunk
#         for chunk in chunks:
#             chunk.metadata["file_hash"] = file_hash
#             chunk.metadata["filename"] = filename
#             chunk.metadata["source"] = saved_name

#         # Stable IDs prevent duplicate entries
#         chunk_ids = [
#             f"{file_hash}_{i}"
#             for i in range(len(chunks))
#         ]

#         vectorstore.add_documents(
#             documents=chunks,
#             ids=chunk_ids
#         )

#         return (
#             f"Successfully indexed {filename} "
#             f"({len(chunks)} chunks)"
#         )

#     except Exception:
#         # Remove any partially indexed chunks
#         partial = vectorstore.get(
#             where={"file_hash": file_hash}
#         )
#         if partial["ids"]:
#             vectorstore.delete(ids=partial["ids"])

#         # Remove PDF if ingestion failed
#         pdf_path.unlink(missing_ok=True)
#         raise


# def list_documents():
#     """Return the PDFs stored in the data folder."""
#     return sorted(DATA_DIR.glob("*.pdf"))