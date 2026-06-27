"""Mémoire des appelants : indexation et récupération de souvenirs.

Stack : LlamaIndex (orchestration RAG) + sentence-transformers (embeddings
locaux, multilingues) + pgvector (stockage). Conçu pour basculer local ↔ cloud
(Supabase) en changeant la seule variable ``DATABASE_URL``.

Les imports LlamaIndex/torch sont **paresseux** (dans les méthodes) pour que le
package ``callme`` reste importable sans la stack RAG installée.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

from callme.rag.memory_model import MemoryRecord

log = logging.getLogger("rag")

# Modèle d'embedding local par défaut (384 dimensions, multilingue, ~120 Mo).
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_EMBED_DIM = 384
DEFAULT_TABLE = "caller_memory"
# Cross-encoder multilingue pour le re-ranking (optionnel).
DEFAULT_RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
# Nb de candidats récupérés AVANT re-ranking (rappel large puis tri fin).
DEFAULT_RETRIEVE_N = 20


class CallerMemory:
    """Indexe les conversations et récupère le contexte d'un appelant connu."""

    def __init__(
        self, index, embed_model, reranker=None, retrieve_n=DEFAULT_RETRIEVE_N
    ) -> None:
        self._index = index
        self._embed_model = embed_model
        self._reranker = reranker
        self._retrieve_n = retrieve_n

    # -- Construction -------------------------------------------------------

    @classmethod
    def from_env(cls) -> CallerMemory:
        """Construit depuis l'environnement (``DATABASE_URL``, ``EMBEDDING_MODEL``).

        Re-ranking **désactivé par défaut** (mesuré inutile à petite échelle et
        coûteux en VRAM) ; activable avec ``RERANK=1``. On peut forcer un modèle
        précis avec ``RERANK_MODEL`` (ce qui l'active aussi).
        """
        database_url = os.environ["DATABASE_URL"]
        embed_name = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBED_MODEL)
        rerank_model = os.environ.get("RERANK_MODEL")
        if not rerank_model and os.environ.get("RERANK") == "1":
            rerank_model = DEFAULT_RERANK_MODEL
        return cls.create(database_url, embed_name, rerank_model=rerank_model)

    @classmethod
    def create(
        cls,
        database_url: str,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        embed_dim: int = DEFAULT_EMBED_DIM,
        table: str = DEFAULT_TABLE,
        rerank_model: str | None = None,
        retrieve_n: int = DEFAULT_RETRIEVE_N,
    ) -> CallerMemory:
        """Initialise embeddings, magasin pgvector, index et (option) reranker."""
        from llama_index.core import StorageContext, VectorStoreIndex
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.vector_stores.postgres import PGVectorStore
        from sqlalchemy.engine import make_url

        url = make_url(database_url)
        embed_model = HuggingFaceEmbedding(model_name=embed_model_name)

        vector_store = PGVectorStore.from_params(
            host=url.host,
            port=str(url.port or 5432),
            database=url.database,
            user=url.username,
            password=url.password,
            table_name=table,
            embed_dim=embed_dim,
        )
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model,
            storage_context=storage_context,
        )

        reranker = None
        if rerank_model:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(rerank_model)
            log.info("Re-ranking activé (modèle=%s)", rerank_model)

        log.info(
            "Mémoire appelants prête (table=%s, modèle=%s)", table, embed_model_name
        )
        return cls(index, embed_model, reranker=reranker, retrieve_n=retrieve_n)

    # -- Indexation ---------------------------------------------------------

    def index_records(self, records: Sequence[MemoryRecord]) -> int:
        """Encode et stocke des souvenirs. Renvoie le nombre indexé."""
        from llama_index.core.schema import TextNode

        nodes = [
            TextNode(text=r.text, metadata=r.metadata())
            for r in records
            if r.text.strip()
        ]
        if not nodes:
            return 0
        for node in nodes:
            node.embedding = self._embed_model.get_text_embedding(node.text)
        self._index.insert_nodes(nodes)
        return len(nodes)

    # -- Récupération -------------------------------------------------------

    def _retrieve_nodes(self, caller_id: str, query: str, top_k: int = 3):
        """Récupère les nœuds (texte + métadonnées) du même appelant.

        Si un reranker est actif : on récupère large (``retrieve_n``) puis on
        re-classe finement et on garde ``top_k``. Sinon, récupération directe.
        """
        from llama_index.core.vector_stores import (
            FilterOperator,
            MetadataFilter,
            MetadataFilters,
        )

        filters = MetadataFilters(
            filters=[
                MetadataFilter(
                    key="caller_id", value=caller_id, operator=FilterOperator.EQ
                )
            ]
        )
        n = self._retrieve_n if self._reranker else top_k
        retriever = self._index.as_retriever(similarity_top_k=n, filters=filters)
        nodes = retriever.retrieve(query)

        if self._reranker and nodes:
            from callme.rag.rerank import rerank

            passages = [node.get_content() for node in nodes]
            keep = rerank(self._reranker.predict, query, passages, top_k)
            nodes = [nodes[i] for i in keep]

        return nodes

    def retrieve(self, caller_id: str, query: str, top_k: int = 3) -> list[str]:
        """Récupère les souvenirs les plus pertinents pour CET appelant.

        Filtre strict sur ``caller_id`` (on ne mélange jamais deux appelants),
        puis similarité sémantique avec la requête.
        """
        return [n.get_content() for n in self._retrieve_nodes(caller_id, query, top_k)]

    def recall(self, caller_id: str, query: str, top_k: int = 2) -> dict | None:
        """Récupère contexte + profil de l'appelant, ou ``None`` si rien.

        Le **profil** (nom, type d'appel, objet) est lu dans les *métadonnées*
        des souvenirs — donc fiable, sans dépendre de l'extraction par le LLM.
        """
        nodes = self._retrieve_nodes(caller_id, query, top_k)
        if not nodes:
            return None

        passages = [n.get_content() for n in nodes]
        context = "Souvenirs pertinents de cet appelant :\n" + "\n---\n".join(passages)

        # Profil : premier souvenir dont le nom est réellement connu
        nom, call_type, objet = None, "inconnu", "inconnu"
        for node in nodes:
            meta = node.metadata or {}
            candidate = meta.get("interlocuteur", "inconnu")
            if candidate and candidate not in ("inconnu", "[nom de l'appelant]"):
                nom = candidate
                call_type = meta.get("call_type", "inconnu")
                objet = meta.get("objet", "inconnu")
                break

        return {"context": context, "nom": nom, "call_type": call_type, "objet": objet}

    def context_for_prompt(self, caller_id: str, query: str, top_k: int = 2) -> str:
        """Bloc de contexte prêt à injecter dans le prompt, ou chaîne vide."""
        recalled = self.recall(caller_id, query, top_k=top_k)
        return recalled["context"] if recalled else ""
