"""Serveur MCP exposant les outils Callme via le protocole Model Context Protocol.

Découple les outils du petit modèle local : n'importe quel client MCP (Claude,
un orchestrateur…) peut piloter Callme. Les implémentations sont partagées avec
l'agent in-process (:mod:`callme.agent.tools`) — une seule source de vérité.

La mémoire RAG est construite paresseusement (à la première recherche) pour que
le serveur démarre sans dépendre de torch/LlamaIndex tant qu'on n'en a pas besoin.

Lancement :
    python -m callme.agent.mcp_server          # transport stdio
Dépendance : pip install -e ".[agent]"
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP

from callme.agent.tools import CallSession, dispatch

mcp = FastMCP("callme")

# Mémoire chargée à la demande (évite de charger les embeddings au démarrage).
_memory = None


def _get_memory():
    global _memory
    if _memory is None and os.environ.get("DATABASE_URL"):
        from callme.rag.service import CallerMemory

        _memory = CallerMemory.from_env()
    return _memory


def _session(caller_id: str | None) -> CallSession:
    memory = _get_memory()
    search = None
    if memory is not None and caller_id:
        search = lambda q: memory.retrieve(caller_id, q, top_k=3)  # noqa: E731
    return CallSession(caller_id=caller_id, memory_search=search)


@mcp.tool()
def classifier(call_type: str, raison: str = "") -> str:
    """Classe l'appel (demarchage/frauduleux/legitime/inconnu) et décide.

    démarchage/frauduleux -> raccrocher ; legitime -> transmettre ; inconnu -> continuer.
    """
    s = _session(None)
    return dispatch(s, "classifier", {"call_type": call_type, "raison": raison}).content


@mcp.tool()
def raccrocher(raison: str = "") -> str:
    """Met fin à l'appel."""
    s = _session(None)
    return dispatch(s, "raccrocher", {"raison": raison}).content


@mcp.tool()
def chercher_souvenir(requete: str, caller_id: str) -> str:
    """Cherche un souvenir pertinent dans la mémoire de l'appelant (RAG)."""
    s = _session(caller_id)
    return dispatch(s, "chercher_souvenir", {"requete": requete}).content


@mcp.tool()
def prendre_message(texte: str) -> str:
    """Note un message à transmettre à l'utilisateur."""
    s = _session(None)
    return dispatch(s, "prendre_message", {"texte": texte}).content


@mcp.tool()
def proposer_rendez_vous(details: str) -> str:
    """Note une demande de rendez-vous (créneau + objet) à transmettre à l'utilisateur."""
    s = _session(None)
    return dispatch(s, "proposer_rendez_vous", {"details": details}).content


@mcp.tool()
def demander_precision(question: str) -> str:
    """Renvoie une question à poser à l'appelant pour lever un doute."""
    s = _session(None)
    res = dispatch(s, "demander_precision", {"question": question})
    return res.spoken


def main() -> None:
    """Lance le serveur MCP.

    Transport choisi par la variable d'environnement ``MCP_TRANSPORT`` :
      - ``stdio`` (défaut) : pour un client local (ex. Claude Desktop) ;
      - ``sse`` : serveur HTTP/SSE, pour un client distant (ex. Claude.ai via une
        URL exposée par ngrok/Tailscale). Hôte/port via ``MCP_HOST``/``MCP_PORT``.
    """
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "sse":
        mcp.settings.host = os.environ.get("MCP_HOST", "0.0.0.0")
        mcp.settings.port = int(os.environ.get("MCP_PORT", "8090"))
        mcp.run(transport="sse")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
