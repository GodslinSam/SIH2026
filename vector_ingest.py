"""Index NCERT PDFs using deterministic chunk IDs in persistent ChromaDB."""
import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()


def stable_chunk_ids(chunks, document_digest: str) -> list[str]:
    ids = []
    for index, chunk in enumerate(chunks):
        page = chunk.metadata.get("page")
        chunk.metadata["document_sha256"] = document_digest
        chunk.metadata["chunk_index"] = index
        key = f"{document_digest}:{page}:{index}:{chunk.page_content}"
        ids.append(hashlib.sha256(key.encode("utf-8")).hexdigest())
    return ids


def ingest_ncert_pdf(pdf_path: str):
    """Repeated ingestion of the same PDF and splitter configuration upserts IDs."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"NCERT PDF not found: {path}")
    documents = PyPDFLoader(str(path)).load()
    if not documents:
        raise ValueError("The PDF contained no readable pages.")
    for doc in documents:
        doc.metadata.update(
            source_type="NCERT", curriculum="NCERT", subject="Physics",
            source_file=path.name,
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = [chunk for chunk in splitter.split_documents(documents) if chunk.page_content.strip()]
    if not chunks:
        raise ValueError("The PDF contained no nonempty chunks.")
    ids = stable_chunk_ids(chunks, hashlib.sha256(path.read_bytes()).hexdigest())
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    collection_name = os.getenv("CHROMA_COLLECTION", "ncert_physics")
    db = Chroma(
        collection_name=collection_name, embedding_function=embeddings,
        persist_directory=(os.getenv("CHROMA_PERSIST_DIRECTORY")
                           or str(Path(__file__).resolve().parent / "chroma_db")),
    )
    db.add_documents(chunks, ids=ids)
    print(f"Indexed {len(chunks)} NCERT chunks into '{collection_name}'.")


if __name__ == "__main__":
    ingest_ncert_pdf("ncert_physics_chapter.pdf")
