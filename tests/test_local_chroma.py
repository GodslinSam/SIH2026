"""Real local Chroma integration using a deterministic embedding test double."""
import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4


@unittest.skipUnless(importlib.util.find_spec("langchain_chroma"), "Chroma integration packages not installed")
class LocalChromaTests(unittest.TestCase):
    def test_real_index_upsert_filter_retrieve(self):
        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings
        from rag_engine import NCERTRetriever
        from vector_ingest import stable_chunk_ids

        class TestEmbeddings(Embeddings):
            def embed_query(self, text):
                return [1.0, 0.0] if "force" in text.lower() else [0.0, 1.0]
            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

        embeddings = TestEmbeddings()
        db = Chroma(collection_name="test-" + uuid4().hex, embedding_function=embeddings)
        metadata = {"source_type":"NCERT", "curriculum":"NCERT", "subject":"Physics",
                    "source_file":"chapter.pdf", "page":0}
        docs = [Document(page_content="Force is mass times acceleration.", metadata=metadata),
                Document(page_content="Unrelated material.", metadata={**metadata, "page":1})]
        ids = stable_chunk_ids(docs, "test-document")
        try:
            db.add_documents(docs, ids=ids)
            db.add_documents(docs, ids=ids)
            self.assertEqual(len(db.get()["ids"]), 2)
            result = NCERTRetriever(db=db, embeddings=embeddings, min_similarity=0.5).retrieve("force")
            self.assertEqual(len(result["sources"]), 1)
            self.assertIn("Force is mass times acceleration.", result["context"])
            self.assertEqual(result["sources"][0]["page"], 0)
        finally:
            db.delete_collection()

    def test_ingest_and_reopen_persistent_collection(self):
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings
        from rag_engine import NCERTRetriever
        from vector_ingest import ingest_ncert_pdf

        class TestEmbeddings(Embeddings):
            def embed_query(self, text):
                return [1.0, 0.0] if "force" in text.lower() else [0.0, 1.0]
            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "chapter.pdf"
            pdf.write_bytes(b"Test PDF placeholder; loader is mocked.")
            directory = str(Path(tmp) / "persistent-index")
            embeddings = TestEmbeddings()
            with patch.dict("os.environ", {"CHROMA_PERSIST_DIRECTORY": directory,
                                           "CHROMA_COLLECTION": "persistent_test"}), \
                 patch("vector_ingest.PyPDFLoader") as loader, \
                 patch("vector_ingest.HuggingFaceEmbeddings", return_value=embeddings):
                loader.return_value.load.return_value = [Document(
                    page_content="Force is mass times acceleration.", metadata={"page": 0})]
                ingest_ncert_pdf(str(pdf))
                ingest_ncert_pdf(str(pdf))
                retriever = NCERTRetriever(embeddings=embeddings, min_similarity=0.5)
                self.assertEqual(len(retriever.db.get()["ids"]), 1)
                self.assertIn("Force is mass times acceleration.", retriever.retrieve("force")["context"])
                self.assertTrue((Path(directory) / "chroma.sqlite3").is_file())
