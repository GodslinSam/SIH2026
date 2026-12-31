import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


def load_module(name):
    services = {}
    for module, name_ in [
        ("langchain_chroma", "Chroma"), ("langchain_community.embeddings", "HuggingFaceEmbeddings"),
        ("langchain_community.document_loaders", "PyPDFLoader"),
        ("langchain_text_splitters", "RecursiveCharacterTextSplitter"),
    ]:
        services[module] = ModuleType(module)
        setattr(services[module], name_, Mock)
    spec = importlib.util.spec_from_file_location(
        "offline_" + name, Path(__file__).resolve().parents[1] / (name + ".py")
    )
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, services):
        spec.loader.exec_module(mod)
    return mod


def doc(text, **extra):
    return SimpleNamespace(page_content=text, metadata={
        "source_type": "NCERT", "curriculum": "NCERT", "subject": "Physics",
        "source_file": "chapter.pdf", "page": 0, **extra
    })


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.module = load_module("rag_engine")
        self.db, self.embeddings = Mock(), Mock()
        self.retriever = self.module.NCERTRetriever(self.db, self.embeddings, 0.5)

    def test_reranking_filters_irrelevant_duplicates_and_non_ncert(self):
        relevant = doc("Relevant force explanation.")
        self.db.similarity_search.return_value = [
            doc("Unrelated content", page=1), relevant, relevant,
            doc("Third-party content", source_type="web"),
        ]
        self.embeddings.embed_query.return_value = [1, 0]
        self.embeddings.embed_documents.return_value = [[0, 1], [1, 0]]
        result = self.retriever.retrieve("force")
        self.assertEqual(len(result["sources"]), 1)
        self.assertIn("Relevant force explanation", result["context"])
        self.assertIn("PDF page 1", result["context"])
        self.assertNotIn("Unrelated", result["context"])
        self.db.similarity_search.assert_called_once_with("force", k=15, filter={"source_type":"NCERT"})

    def test_missing_provenance_or_weak_results_return_empty(self):
        self.db.similarity_search.return_value = [doc("Missing page", page=None), doc("Weak")]
        self.embeddings.embed_query.return_value = [1, 0]
        self.embeddings.embed_documents.return_value = [[0, 1]]
        self.assertEqual(self.retriever.retrieve("force"), {"context":"", "sources":[]})

    def test_backend_failure_returns_empty(self):
        self.db.similarity_search.side_effect = RuntimeError()
        with self.assertLogs("offline_rag_engine", level="WARNING"):
            self.assertEqual(self.retriever.retrieve("force"), {"context":"", "sources":[]})

    def test_repeat_ingestion_ids_stable(self):
        ingest = load_module("vector_ingest")
        chunks = [doc("A"), doc("B")]
        first = ingest.stable_chunk_ids(chunks, "document-digest")
        self.assertEqual(first, ingest.stable_chunk_ids(chunks, "document-digest"))
        self.assertNotEqual(first, ingest.stable_chunk_ids(chunks, "revised-digest"))
        self.assertEqual(len(set(first)), 2)
