from pathlib import Path
import hashlib
import io
import re
import logging
import networkx as nx

# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import PyMuPDFLoader
# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import TextLoader
# pyrefly: ignore[missing-import]
from docx import Document as WordDocument
# pyrefly: ignore[missing-import]
from langchain_core.documents import Document
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings, OllamaLLM
# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma
# pyrefly: ignore[missing-import]
from langchain_experimental.graph_transformers import LLMGraphTransformer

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


def update_knowledge_graph(chunks, file_hash: str):
    """
    Extracts entities and relationships using the LLM and saves to NetworkX.
    Capped at 10 chunks per document to prevent local LLM timeout/freezing.
    """
    graph_path = DB_PATH / "knowledge_graph.graphml"
    
    logger.info("Extracting Knowledge Graph triplets (Limited to first 10 chunks for speed)...")
    
    try:
        llm = OllamaLLM(model="llama3.2:3b", temperature=0)
        
        # Define what the LLM should extract for both academic and narrative texts
        transformer = LLMGraphTransformer(
            llm=llm,
            allowed_nodes=["Character", "Location", "Concept", "Module", "Prerequisite", "Event"],
            allowed_relationships=["LOCATED_IN", "REQUIRES", "INTERACTS_WITH", "PART_OF", "CAUSES"]
        )
        
        # Limit to 10 chunks to avoid massive processing delays on novels
        graph_docs = transformer.convert_to_graph_documents(chunks[:10])
        
        # Load existing graph or create a new one
        if graph_path.exists():
            try:
                G = nx.read_graphml(str(graph_path))
            except Exception:
                logger.warning("Corrupted .graphml found. Creating a new Knowledge Graph.")
                G = nx.DiGraph()
        else:
            G = nx.DiGraph()
            
        # Add nodes and edges to the graph
        nodes_added = 0
        edges_added = 0
        
        for doc in graph_docs:
            for node in doc.nodes:
                existing_sources = set(
                    G.nodes[node.id].get("source_files", "").split("|")
                ) if node.id in G else set()
                legacy_source = G.nodes[node.id].get("source_file", "") if node.id in G else ""
                if legacy_source:
                    existing_sources.add(legacy_source)
                existing_sources.discard("")
                existing_sources.add(file_hash)
                G.add_node(
                    node.id,
                    type=node.type,
                    source_files="|".join(sorted(existing_sources)),
                )
                nodes_added += 1
            for rel in doc.relationships:
                existing_sources = set(
                    G.get_edge_data(rel.source.id, rel.target.id, {}).get(
                        "source_files", ""
                    ).split("|")
                )
                legacy_source = G.get_edge_data(
                    rel.source.id, rel.target.id, {}
                ).get("source_file", "")
                if legacy_source:
                    existing_sources.add(legacy_source)
                existing_sources.discard("")
                existing_sources.add(file_hash)
                G.add_edge(
                    rel.source.id,
                    rel.target.id,
                    label=rel.type,
                    source_files="|".join(sorted(existing_sources)),
                )
                edges_added += 1
                
        # Save to disk
        nx.write_graphml(G, str(graph_path))
        logger.info(f"Knowledge Graph updated: added {nodes_added} nodes and {edges_added} edges.")
        
    except Exception as e:
        logger.error(f"Knowledge Graph extraction failed: {e}. Proceeding without graph update.")


def ingest_document(uploaded_file) -> str:
    """Save and index a PDF, DOCX, CSV or UTF-8 text document."""
    try:
        document_bytes = uploaded_file.getvalue()
    except AttributeError:
        raise ValueError("Uploaded document must provide a .getvalue() method.")

    # Use a content hash to identify duplicate documents accurately
    file_hash = hashlib.sha256(document_bytes).hexdigest()

    # Clean the original filename
    filename = Path(getattr(uploaded_file, "name", "unknown.txt")).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".docx", ".txt"}:
        raise ValueError("Supported document formats are PDF, DOCX and TXT.")
    if extension == ".pdf" and not document_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")
    if extension == ".docx" and not document_bytes.startswith(b"PK"):
        raise ValueError("The uploaded file is not a valid DOCX document.")

    # Unique filename avoids overwriting another uploaded document.
    saved_name = f"{file_hash[:12]}_{filename}"
    document_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore()

    # Check whether this exact PDF has already been indexed
    try:
        existing = vectorstore.get(
            where={"file_hash": file_hash},
            limit=1
        )
        if existing and existing.get("ids"):
            return f"Already indexed: {filename}"
    except Exception as e:
        logger.warning(f"Could not verify existing documents for {filename}: {e}")

    # Keep uploaded source documents in the existing data directory.
    document_path.write_bytes(document_bytes)

    try:
        if extension == ".pdf":
            documents = PyMuPDFLoader(str(document_path)).load()
        elif extension == ".docx":
            word_document = WordDocument(io.BytesIO(document_bytes))
            text_parts = [
                paragraph.text
                for paragraph in word_document.paragraphs
                if paragraph.text.strip()
            ]
            text_parts.extend(
                "\n".join(
                    cell.text.strip()
                    for row in table.rows
                    for cell in row.cells
                    if cell.text.strip()
                )
                for table in word_document.tables
            )
            documents = [
                Document(page_content="\n".join(text_parts), metadata={"page": 0})
            ]
        else:
            documents = TextLoader(
                str(document_path), encoding="utf-8"
            ).load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=2500,
            chunk_overlap=250
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError(f"No extractable text found in document: {filename}.")

        for chunk in chunks:
            page_num = chunk.metadata.get("page", 0)
            chunk.metadata = {
                "file_hash": file_hash,
                "filename": filename,
                "source": saved_name,
                "page": page_num
            }

        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        logger.info(f"Adding {len(chunks)} chunks for {filename} to ChromaDB...")
        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        update_knowledge_graph(chunks, file_hash)

        return f"Successfully indexed {filename} ({len(chunks)} chunks)"

    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")
        try:
            partial = vectorstore.get(where={"file_hash": file_hash})
            if partial and partial.get("ids"):
                vectorstore.delete(ids=partial["ids"])
        except Exception as cleanup_error:
            logger.error(f"Failed to cleanup partial vectors: {cleanup_error}")

        document_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to index {filename}: {str(e)}")


def ingest_pdf(uploaded_file) -> str:
    """Backward-compatible PDF ingestion entry point."""
    filename = getattr(uploaded_file, "name", "")
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("ingest_pdf only accepts PDF documents.")
    return ingest_document(uploaded_file)


def list_documents() -> list[Path]:
    """Return supported documents currently stored in the data folder."""
    if not DATA_DIR.exists():
        return []
    return sorted(
        path
        for extension in ("*.pdf", "*.docx", "*.txt")
        for path in DATA_DIR.glob(extension)
    )


def list_indexed_documents() -> list[dict[str, str | int]]:
    """Return indexed file names and chunk counts from the existing vector store."""
    vectorstore = get_vectorstore()
    indexed = vectorstore.get(include=["metadatas"])
    documents: dict[str, dict[str, str | int]] = {}
    for metadata in indexed.get("metadatas") or []:
        file_hash = metadata.get("file_hash")
        filename = metadata.get("filename")
        if not file_hash or not filename:
            continue
        entry = documents.setdefault(
            file_hash,
            {
                "file_hash": file_hash,
                "filename": filename,
                "source": metadata.get("source", ""),
                "chunks": 0,
            },
        )
        entry["chunks"] = int(entry["chunks"]) + 1
    return sorted(documents.values(), key=lambda document: str(document["filename"]).lower())


def remove_indexed_document(file_hash: str) -> str:
    """Remove a document's vectors, local source file and graph facts."""
    vectorstore = get_vectorstore()
    indexed = vectorstore.get(
        where={"file_hash": file_hash},
        include=["metadatas"],
    )
    ids = indexed.get("ids") or []
    if not ids:
        return "That document is not indexed."

    metadatas = indexed.get("metadatas") or []
    filename = next(
        (metadata.get("filename") for metadata in metadatas if metadata.get("filename")),
        "document",
    )
    source = next(
        (metadata.get("source") for metadata in metadatas if metadata.get("source")),
        "",
    )
    vectorstore.delete(ids=ids)

    if source:
        source_path = (DATA_DIR / source).resolve()
        if source_path.parent == DATA_DIR.resolve() and source_path.is_file():
            source_path.unlink()

    graph_path = DB_PATH / "knowledge_graph.graphml"
    if graph_path.exists():
        graph = nx.read_graphml(str(graph_path))
        for node, attributes in list(graph.nodes(data=True)):
            sources = set(attributes.get("source_files", "").split("|"))
            legacy_source = attributes.pop("source_file", "")
            if legacy_source:
                sources.add(legacy_source)
            sources.discard("")
            sources.discard(file_hash)
            if sources:
                attributes["source_files"] = "|".join(sorted(sources))
            else:
                attributes.pop("source_files", None)
                graph.remove_node(node)

        for source_node, target_node, attributes in list(graph.edges(data=True)):
            sources = set(attributes.get("source_files", "").split("|"))
            legacy_source = attributes.pop("source_file", "")
            if legacy_source:
                sources.add(legacy_source)
            sources.discard("")
            sources.discard(file_hash)
            if sources:
                attributes["source_files"] = "|".join(sorted(sources))
            else:
                graph.remove_edge(source_node, target_node)
        nx.write_graphml(graph, str(graph_path))

    return f"Removed {filename} from the knowledge base."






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