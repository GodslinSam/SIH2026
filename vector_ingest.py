import os

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()


COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION",
    "ncert_physics"
)


def ingest_ncert_pdf(pdf_path: str):
    """
    Ingest verified NCERT PDF into Chroma Cloud.

    This file should be run when the curriculum PDF changes.
    It does NOT need to run every time the Streamlit app starts.
    """

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"NCERT PDF not found: {pdf_path}"
        )

    print(f"--> Loading NCERT PDF: {pdf_path}")

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    if not documents:
        raise ValueError(
            "The PDF contained no readable pages."
        )

    # ---------------------------------------------------------
    # Add provenance metadata
    # ---------------------------------------------------------

    for doc in documents:

        doc.metadata["source_type"] = "NCERT"
        doc.metadata["curriculum"] = "NCERT"
        doc.metadata["subject"] = "Physics"
        doc.metadata["source_file"] = os.path.basename(
            pdf_path
        )

    # ---------------------------------------------------------
    # Split document
    # ---------------------------------------------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
    )

    chunks = splitter.split_documents(
        documents
    )

    print(
        f"--> Created {len(chunks)} NCERT chunks."
    )

    # ---------------------------------------------------------
    # Embeddings
    # ---------------------------------------------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # ---------------------------------------------------------
    # Chroma Cloud
    # ---------------------------------------------------------

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        tenant=os.getenv("CHROMA_TENANT"),
        database=os.getenv("CHROMA_DATABASE"),
        chroma_cloud_api_key=os.getenv(
            "CHROMA_API_KEY"
        ),
    )

    print(
        f"--> Successfully indexed NCERT into "
        f"Chroma collection '{COLLECTION_NAME}'."
    )


if __name__ == "__main__":

    ingest_ncert_pdf(
        "ncert_physics_chapter.pdf"
    )