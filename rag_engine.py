import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()


class NCERTRetriever:
    """
    Retrieves context ONLY from the verified NCERT Chroma collection.
    """

    def __init__(self):

        self.embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        self.db = Chroma(
            collection_name=os.getenv(
                "CHROMA_COLLECTION",
                "ncert_physics"
            ),
            embedding_function=self.embeddings,
            tenant=os.getenv(
                "CHROMA_TENANT"
            ),
            database=os.getenv(
                "CHROMA_DATABASE"
            ),
            chroma_cloud_api_key=os.getenv(
                "CHROMA_API_KEY"
            ),
        )

    def retrieve(
        self,
        query: str,
        k: int = 5
    ) -> dict:

        if not query.strip():
            return {
                "context": "",
                "sources": []
            }

        try:

            documents = (
                self.db.similarity_search(
                    query,
                    k=k
                )
            )

        except Exception as exc:

            print(
                f"RAG retrieval error: {exc}"
            )

            # IMPORTANT:
            # Never replace failed retrieval with
            # invented Physics knowledge.
            return {
                "context": "",
                "sources": []
            }

        if not documents:

            return {
                "context": "",
                "sources": []
            }

        context_parts = []
        sources = []

        for index, document in enumerate(
            documents,
            start=1
        ):

            context_parts.append(
                f"""
[NCERT SOURCE {index}]

{document.page_content}
""".strip()
            )

            metadata = dict(
                document.metadata or {}
            )

            sources.append(
                metadata
            )

        return {
            "context": "\n\n".join(
                context_parts
            ),
            "sources": sources
        }