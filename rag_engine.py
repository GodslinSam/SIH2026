"""NCERT retrieval with provenance checks and local cosine relevance filtering."""
import logging
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()
logger = logging.getLogger(__name__)


def cosine_similarity(a, b) -> float:
    if not a or len(a) != len(b):
        return -1.0
    aa = math.fsum(x * x for x in a)
    bb = math.fsum(x * x for x in b)
    if aa <= 0 or bb <= 0:
        return -1.0
    score = math.fsum(x * y for x, y in zip(a, b)) / math.sqrt(aa * bb)
    return max(-1.0, min(1.0, score)) if math.isfinite(score) else -1.0


class NCERTRetriever:
    def __init__(self, db=None, embeddings=None, min_similarity=None):
        self.min_similarity = (
            float(os.getenv("CHROMA_MIN_SIMILARITY", "0.30"))
            if min_similarity is None else float(min_similarity)
        )
        if not 0 <= self.min_similarity <= 1:
            raise ValueError("CHROMA_MIN_SIMILARITY must be between 0 and 1")
        self.embeddings = embeddings if embeddings is not None else HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        self.db = db if db is not None else Chroma(
            collection_name=os.getenv("CHROMA_COLLECTION", "ncert_physics"),
            embedding_function=self.embeddings,
            persist_directory=(os.getenv("CHROMA_PERSIST_DIRECTORY")
                               or str(Path(__file__).resolve().parent / "chroma_db")),
        )

    def retrieve(self, query: str, k: int = 5) -> dict:
        empty = {"context": "", "sources": []}
        if not query.strip() or k <= 0:
            return empty
        k = min(k, 10)
        try:
            # Fetch more candidates than needed. Locally compute cosine scores
            # so the threshold is independent of Chroma collection distance metric.
            documents = self.db.similarity_search(
                query, k=min(k * 3, 30), filter={"source_type": "NCERT"}
            )
            candidates = []
            seen = set()
            for doc in documents:
                metadata = dict(doc.metadata or {})
                text = doc.page_content.strip()
                page = metadata.get("page")
                name = metadata.get("source_file")
                if (
                    not text or metadata.get("source_type") != "NCERT"
                    or metadata.get("curriculum") != "NCERT"
                    or metadata.get("subject") != "Physics"
                    or not isinstance(name, str) or not name.strip()
                    or type(page) is not int or page < 0
                ):
                    continue
                key = (name, page, text)
                if key not in seen:
                    seen.add(key)
                    candidates.append((text, metadata))
            if not candidates:
                return empty
            query_vector = self.embeddings.embed_query(query)
            vectors = self.embeddings.embed_documents([text for text, _ in candidates])
            if len(vectors) != len(candidates):
                return empty
            scored = [
                (cosine_similarity(query_vector, vector), text, meta)
                for vector, (text, meta) in zip(vectors, candidates)
            ]
            scored = sorted(scored, key=lambda item: item[0], reverse=True)
            accepted = [item for item in scored if item[0] >= self.min_similarity][:k]
        except Exception as exc:
            # Do not expose credentials, queries, or internal service errors.
            logger.warning("NCERT retrieval failed: %s", type(exc).__name__)
            return empty

        context_parts, sources = [], []
        for index, (score, text, meta) in enumerate(accepted, start=1):
            filename, page = meta["source_file"], meta["page"] + 1
            context_parts.append(f"[NCERT SOURCE {index} | {filename} | PDF page {page}]\n\n{text}")
            sources.append({**meta, "relevance": round(score, 3), "source_index": index})
        return {"context": "\n\n".join(context_parts), "sources": sources}
