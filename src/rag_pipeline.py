"""Haystack 2.x + Qdrant RAG indexing and query pipelines with a Self-RAG retrieval gate."""

import logging
from typing import Optional

from haystack import Pipeline
from haystack.components.builders import PromptBuilder
from haystack.components.embedders import OpenAIDocumentEmbedder, OpenAITextEmbedder
from haystack.components.generators import OpenAIGenerator
from haystack.components.preprocessors import DocumentCleaner, DocumentSplitter
from haystack.components.writers import DocumentWriter
from haystack.utils import Secret
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from src.config import settings

logger = logging.getLogger(__name__)

_RAG_PROMPT = """You are a helpful assistant answering questions ONLY from the context documents below.
Do NOT use any outside knowledge. If the answer is not in the context, say so clearly.
IMPORTANT: Always reply in the SAME LANGUAGE as the question. If the question is in Arabic, reply in Arabic. If Turkish, reply in Turkish. If English, reply in English.

Keep your reply concise and suitable for WhatsApp (no markdown, no bullet points unless natural).

{{ history }}

Context documents:
{% for doc in documents %}
---
{{ doc.content }}
{% endfor %}

Question: {{ query }}

Answer:"""

_DIRECT_PROMPT = """You are a helpful assistant. Answer the following question using your general knowledge.
Keep your reply concise and suitable for WhatsApp.
IMPORTANT: Always reply in the SAME LANGUAGE as the question. If the question is in Arabic, reply in Arabic. If Turkish, reply in Turkish. If English, reply in English.

{history}

Question: {question}

Answer:"""


def _build_document_store() -> QdrantDocumentStore:
    return QdrantDocumentStore(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
        index=settings.qdrant_kb_collection,
        embedding_dim=1536,
        recreate_index=False,
    )


def build_indexing_pipeline() -> Pipeline:
    """Clean, chunk (200 words, 30-word overlap), embed, and write documents to Qdrant."""
    document_store = _build_document_store()

    pipeline = Pipeline()
    pipeline.add_component("cleaner", DocumentCleaner())
    pipeline.add_component(
        "splitter",
        DocumentSplitter(split_by="word", split_length=200, split_overlap=30),
    )
    pipeline.add_component(
        "embedder",
        OpenAIDocumentEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.openai_embedding_model,
        ),
    )
    pipeline.add_component("writer", DocumentWriter(document_store=document_store))

    pipeline.connect("cleaner", "splitter")
    pipeline.connect("splitter", "embedder")
    pipeline.connect("embedder", "writer")

    return pipeline


def build_query_pipeline() -> Pipeline:
    """Embed a query, retrieve top-k chunks from Qdrant, and generate a grounded reply."""
    document_store = _build_document_store()

    pipeline = Pipeline()
    pipeline.add_component(
        "embedder",
        OpenAITextEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.openai_embedding_model,
        ),
    )
    pipeline.add_component(
        "retriever",
        QdrantEmbeddingRetriever(
            document_store=document_store,
            top_k=settings.rag_top_k,
        ),
    )
    pipeline.add_component("prompt_builder", PromptBuilder(template=_RAG_PROMPT))
    pipeline.add_component(
        "llm",
        OpenAIGenerator(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.openai_model,
            generation_kwargs={"temperature": 0.2, "max_tokens": 400},
        ),
    )

    pipeline.connect("embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "prompt_builder.documents")
    pipeline.connect("prompt_builder", "llm")

    return pipeline


class RAGService:
    """Lazy-initialized wrapper around the Haystack query pipeline with a Self-RAG gate."""

    def __init__(self):
        self._pipeline: Optional[Pipeline] = None
        self._openai_client = None

    def _get_pipeline(self) -> Pipeline:
        if self._pipeline is None:
            self._pipeline = build_query_pipeline()
        return self._pipeline

    def _get_openai_client(self):
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(api_key=settings.openai_api_key)
        return self._openai_client

    def _direct_answer(self, question: str, history: str) -> dict:
        """Answer directly without vector retrieval when the Self-RAG gate skips lookup."""
        client = self._get_openai_client()
        prompt = _DIRECT_PROMPT.format(
            history=history if history else "",
            question=question,
        )
        response = client.chat.completions.create(
            model=settings.openai_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=300,
        )
        return {
            "answer": response.choices[0].message.content.strip(),
            "grounded": False,
            "sources": 0,
            "retrieval_skipped": True,
        }

    def query(self, question: str, sender: str = "unknown") -> dict:
        """Run the Self-RAG gate and either answer directly or retrieve from Qdrant."""
        from src.conversation_memory import format_history_for_prompt
        from src.self_rag import retrieval_needed

        history = format_history_for_prompt(sender)

        try:
            if not retrieval_needed(question, history):
                return self._direct_answer(question, history)

            pipeline = self._get_pipeline()
            result = pipeline.run(
                {
                    "embedder": {"text": question},
                    "prompt_builder": {
                        "query": question,
                        "history": history,
                    },
                }
            )

            replies = result.get("llm", {}).get("replies", [])

            if not replies or not replies[0].strip():
                logger.warning(f"No answer generated for: {question[:60]}")
                return {
                    "answer": (
                        "I don't have specific information about that in my knowledge base. "
                        "Please contact us directly for assistance."
                    ),
                    "grounded": False,
                    "sources": 0,
                    "retrieval_skipped": False,
                }

            return {
                "answer": replies[0].strip(),
                "grounded": True,
                "sources": 1,
                "retrieval_skipped": False,
            }

        except Exception as e:
            logger.error(f"RAG pipeline failed: {e}")
            return {
                "answer": "I'm having trouble retrieving that information right now. Please try again shortly.",
                "grounded": False,
                "sources": 0,
                "retrieval_skipped": False,
            }


rag_service = RAGService()
