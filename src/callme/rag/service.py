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


class CallerMemory:
    """Indexe les conversations et récupère le contexte d'un appelant connu."""

    def __init__(self, index, embed_model) -> None:
        self._index = index
        self._embed_model = embed_model

    # -- Construction -------------------------------------------------------

    @classmethod
    def from_env(cls) -> CallerMemory:
        """Construit depuis l'environnement (``DATABASE_URL``, ``EMBEDDING_MODEL``)."""
        database_url = os.environ["DATABASE_URL"]
        embed_name = os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBED_MODEL)
        return cls.create(database_url, embed_name)

    @classmethod
    def create(
        cls,
        database_url: str,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        embed_dim: int = DEFAULT_EMBED_DIM,
        table: str = DEFAULT_TABLE,
    ) -> CallerMemory:
        """Initialise les embeddings, le magasin pgvector et l'index."""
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
        log.info(
            "Mémoire appelants prête (table=%s, modèle=%s)", table, embed_model_name
        )
        return cls(index, embed_model)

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
        """Récupère les nœuds (texte + métadonnées) du même appelant."""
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
        retriever = self._index.as_retriever(similarity_top_k=top_k, filters=filters)
        return retriever.retrieve(query)

    def retrieve(self, caller_id: str, query: str, top_k: int = 3) -> list[str]:
        """Récupère les souvenirs les plus pertinents pour CET appelant.

        Filtre strict sur ``caller_id`` (on ne mélange jamais deux appelants),
        puis similarité sémantique avec la requête.
        """
        return [n.get_content() for n in self._retrieve_nodes(caller_id, query, top_k)]

    def recall(self, caller_id: str, query: str, top_k: int = 3) -> dict | None:
        """Récupère contexte + profil de l'appelant, ou ``None`` si rien.

        Le **profil** (nom, type d'appel, objet) est lu dans les *métadonnées*
        des souvenirs — donc fiable, sans dépendre de l'extraction par le LLM.
        """
        nodes = self._retrieve_nodes(caller_id, query, top_k)
        if not nodes:
            return None

        passages = [n.get_content() for n in nodes]
        context = (
            "MÉMOIRE DE CET APPELANT — tu as DÉJÀ parlé à cette personne lors "
            "d'appels précédents. Voici des extraits de vos échanges :\n"
            + "\n---\n".join(passages)
            + "\nSers-toi de ces souvenirs : montre que tu te souviens d'elle et "
            "NE redemande PAS son identité ni l'objet si tu les connais déjà.\n"
        )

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

    def context_for_prompt(self, caller_id: str, query: str, top_k: int = 3) -> str:
        """Bloc de contexte prêt à injecter dans le prompt, ou chaîne vide."""
        recalled = self.recall(caller_id, query, top_k=top_k)
        return recalled["context"] if recalled else ""
