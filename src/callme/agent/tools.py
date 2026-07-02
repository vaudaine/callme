"""Outils de l'agent et état de décision de l'appel.

Modèle : l'agent dispose d'**outils** qu'il invoque tour après tour. Une
:class:`CallSession` porte l'état — notamment la décision de classification.
L'agent « classifie en continu et s'arrête dès qu'il a tranché » : c'est le
drapeau ``decided`` de la session.

Tout ici est pur et testable. La recherche de souvenirs est une dépendance
**injectée** (``memory_search``), donc on teste sans base ni modèle.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

# Types de classification terminaux qui mènent à raccrocher.
_HANGUP_TYPES = {"demarchage", "frauduleux"}
_VALID_TYPES = {"demarchage", "frauduleux", "legitime", "inconnu"}


@dataclass
class CallSession:
    """État d'un appel piloté par l'agent."""

    caller_id: str | None = None
    # Fonction injectée : requête -> liste de souvenirs (RAG). None si pas de mémoire.
    memory_search: Callable[[str], list[str]] | None = None

    # État de décision
    call_type: str = "inconnu"
    reason: str = ""
    decided: bool = False
    should_hangup: bool = False
    message: str | None = None
    rendezvous: str | None = None
    # Trace des outils appelés (utile pour l'éval et le debug)
    trace: list[str] = field(default_factory=list)

    def is_decided(self) -> bool:
        """L'agent a-t-il tranché ? (signal d'arrêt de la classification)."""
        return self.decided


@dataclass
class ToolResult:
    """Résultat d'un outil : message pour le modèle + effets sur la session."""

    content: str
    spoken: str = ""  # ce que l'assistant dit à voix haute, le cas échéant


# ---------------------------------------------------------------------------
#  Implémentations des outils (agissent sur la session)
# ---------------------------------------------------------------------------
def classifier(session: CallSession, call_type: str, raison: str = "") -> ToolResult:
    """Enregistre une décision de classification. Arrête la classification.

    démarchage / frauduleux -> on raccroche. legitime -> on continue (transmet).
    """
    call_type = call_type.strip().lower()
    if call_type not in _VALID_TYPES:
        call_type = "inconnu"

    session.call_type = call_type
    session.reason = raison
    session.trace.append(f"classifier:{call_type}")

    if call_type in _HANGUP_TYPES:
        session.decided = True
        session.should_hangup = True
        return ToolResult(content=f"Classé {call_type}. Raccrochage.")
    if call_type == "legitime":
        session.decided = True
        return ToolResult(content="Classé légitime. Poursuite pour transmettre.")
    # inconnu : on n'a pas tranché, on continue
    return ToolResult(content="Encore indéterminé, continue à questionner.")


def raccrocher(session: CallSession, raison: str = "") -> ToolResult:
    """Met fin à l'appel."""
    session.should_hangup = True
    session.decided = True
    session.reason = raison or session.reason
    session.trace.append("raccrocher")
    return ToolResult(content="Appel terminé.")


def chercher_souvenir(session: CallSession, requete: str) -> ToolResult:
    """Cherche dans la mémoire de l'appelant (RAG). Vide si pas de mémoire."""
    session.trace.append("chercher_souvenir")
    if session.memory_search is None:
        return ToolResult(content="(aucune mémoire disponible)")
    passages = session.memory_search(requete)
    if not passages:
        return ToolResult(content="(aucun souvenir pertinent)")
    return ToolResult(content="\n---\n".join(passages))


def prendre_message(session: CallSession, texte: str) -> ToolResult:
    """Note un message à transmettre à l'utilisateur."""
    session.message = texte.strip()
    session.trace.append("prendre_message")
    return ToolResult(content="Message noté.", spoken="C'est noté, je transmettrai.")


def proposer_rendez_vous(session: CallSession, details: str) -> ToolResult:
    """Note un rendez-vous demandé par l'appelant (créneau + objet).

    ``details`` est du texte libre décrivant le créneau et l'objet, tel que
    formulé par l'appelant (ex. « mardi 15 juillet 14h — consultation »). Le
    créneau n'est PAS réservé automatiquement ici : il est transmis à
    l'utilisateur, qui confirmera. (La réservation réelle sur un calendrier via
    un client MCP est une évolution ultérieure.)
    """
    session.rendezvous = details.strip()
    session.trace.append("proposer_rendez_vous")
    return ToolResult(
        content="Rendez-vous noté.",
        spoken="C'est noté, je transmets votre demande de rendez-vous.",
    )


def demander_precision(session: CallSession, question: str) -> ToolResult:
    """Pose une question pour lever un doute (l'appel continue)."""
    session.trace.append("demander_precision")
    return ToolResult(content="Question posée.", spoken=question.strip())


# ---------------------------------------------------------------------------
#  Schémas (pour exposer les outils au modèle ET en MCP)
# ---------------------------------------------------------------------------
def _param(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required}


TOOL_SCHEMAS: list[dict] = [
    {
        "name": "classifier",
        "description": "Enregistre la classification de l'appel et arrête la "
        "décision. Utilise démarchage/frauduleux pour raccrocher, legitime pour "
        "transmettre, inconnu si tu n'as pas assez d'informations.",
        "parameters": _param(
            {
                "call_type": {
                    "type": "string",
                    "enum": ["demarchage", "frauduleux", "legitime", "inconnu"],
                },
                "raison": {"type": "string"},
            },
            ["call_type"],
        ),
    },
    {
        "name": "raccrocher",
        "description": "Met fin à l'appel (démarchage ou fraude avérés).",
        "parameters": _param({"raison": {"type": "string"}}, []),
    },
    {
        "name": "chercher_souvenir",
        "description": "Cherche dans la mémoire de l'appelant un souvenir "
        "pertinent pour ce qu'il demande.",
        "parameters": _param({"requete": {"type": "string"}}, ["requete"]),
    },
    {
        "name": "prendre_message",
        "description": "Note un message à transmettre à l'utilisateur.",
        "parameters": _param({"texte": {"type": "string"}}, ["texte"]),
    },
    {
        "name": "proposer_rendez_vous",
        "description": "Note une demande de rendez-vous de l'appelant (créneau et "
        "objet en texte libre). Ne réserve pas : transmet la demande à "
        "l'utilisateur pour confirmation.",
        "parameters": _param({"details": {"type": "string"}}, ["details"]),
    },
    {
        "name": "demander_precision",
        "description": "Pose une question à l'appelant pour lever un doute.",
        "parameters": _param({"question": {"type": "string"}}, ["question"]),
    },
]

# Table nom -> implémentation, pour le dispatch.
_HANDLERS: dict[str, Callable[..., ToolResult]] = {
    "classifier": classifier,
    "raccrocher": raccrocher,
    "chercher_souvenir": chercher_souvenir,
    "prendre_message": prendre_message,
    "proposer_rendez_vous": proposer_rendez_vous,
    "demander_precision": demander_precision,
}


def dispatch(session: CallSession, name: str, arguments: dict) -> ToolResult:
    """Exécute un outil par son nom avec ses arguments, sur la session.

    Inconnu ou arguments invalides -> ToolResult d'erreur (jamais d'exception
    qui ferait planter l'appel : garde-fou).
    """
    handler = _HANDLERS.get(name)
    if handler is None:
        return ToolResult(content=f"(outil inconnu : {name})")
    try:
        return handler(session, **arguments)
    except TypeError as e:
        return ToolResult(content=f"(arguments invalides pour {name} : {e})")


def drive_decision(
    session: CallSession, call_type: str, end_call: bool, objet: str = ""
) -> bool:
    """Pont serveur <-> agent : pilote la session depuis la sortie structurée.

    La sortie structurée du LLM (type d'appel + signal de fin) transite par les
    outils de l'agent : ``classifier`` décide selon le type (démarchage/fraude
    -> raccrocher), et un signal de fin explicite déclenche ``raccrocher``. La
    session devient l'autorité unique de décision. Renvoie ``should_hangup``.
    """
    dispatch(session, "classifier", {"call_type": call_type, "raison": objet})
    if end_call:
        dispatch(session, "raccrocher", {"raison": objet})
    return session.should_hangup
