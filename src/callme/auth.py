"""Authentification par token — vérification via un CACHE mémoire des hashes.

Le chemin chaud (chaque requête app) ne touche JAMAIS la base : il lit le cache
mémoire des hashes de tokens actifs. Le cache est rechargé périodiquement
(refresh_loop) et après chaque enrôlement local. Conséquences voulues :
  - un hoquet de Postgres ne coupe PAS l'authentification (on garde le cache) ;
  - prêt pour le multi-nœuds : chaque instance a son cache, rafraîchi sur timer.

Seuls l'enrôlement (POST /enroll) et l'admin (manage_tokens.py) écrivent en base.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import threading
import time

from fastapi import Header, HTTPException, WebSocket, status

from callme.auth_store import RedeemError, store

# Délai max de prise en compte d'une révocation (le cache est rechargé si souvent).
REFRESH_INTERVAL = 30

# Rate-limit de /enroll, par IP (défense principale contre le brute-force de codes).
_ENROLL_WINDOW = 300  # secondes
_ENROLL_MAX = 10  # tentatives par IP et par fenêtre

_lock = threading.Lock()
_hashes: dict[str, str] = {}  # token_sha256 -> phone
_enroll_hits: dict[str, list[float]] = {}


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# -- Cache -------------------------------------------------------------------


def refresh() -> None:
    """Recharge le cache depuis la base (bloquant : a appeler hors boucle async)."""
    data = store.active_token_hashes()
    with _lock:
        _hashes.clear()
        _hashes.update(data)


def setup() -> None:
    """Demarrage : cree les tables + premier chargement du cache (bloquant)."""
    store.ensure_table()
    refresh()


async def refresh_loop() -> None:
    """Tache de fond : recharge le cache toutes les REFRESH_INTERVAL secondes."""
    while True:
        await asyncio.sleep(REFRESH_INTERVAL)
        # blip DB : on conserve le cache precedent (dispo > fraicheur)
        with contextlib.suppress(Exception):
            await asyncio.to_thread(refresh)


# -- Verification (chemin chaud, memoire pure) -------------------------------


def verify(raw_token: str | None) -> str | None:
    """Numero si le token est valide et actif, sinon None."""
    if not raw_token:
        return None
    with _lock:
        return _hashes.get(_sha(raw_token))


def _extract_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


async def require_token(authorization: str | None = Header(default=None)) -> str:
    """Dependance FastAPI pour les routes HTTP. 401 si token absent/invalide."""
    phone = verify(_extract_bearer(authorization))
    if phone is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="token invalide ou manquant",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return phone


async def authorize_ws(ws: WebSocket) -> str | None:
    """Verifie le token au handshake WebSocket (en-tete, ou ?token= en repli)."""
    raw = _extract_bearer(ws.headers.get("authorization"))
    if raw is None:
        raw = ws.query_params.get("token")
    return verify(raw)


# -- Enrolement --------------------------------------------------------------


def enroll_allowed(ip: str) -> bool:
    """Rate-limit fenetre glissante par IP pour /enroll."""
    now = time.monotonic()
    with _lock:
        hits = [t for t in _enroll_hits.get(ip, []) if now - t < _ENROLL_WINDOW]
        if len(hits) >= _ENROLL_MAX:
            _enroll_hits[ip] = hits
            return False
        hits.append(now)
        _enroll_hits[ip] = hits
        return True


async def redeem(code: str) -> str:
    """Echange un code contre un token (en threadpool) puis rafraichit le cache."""
    token = await asyncio.to_thread(store.redeem, code)
    await asyncio.to_thread(refresh)
    return token


__all__ = [
    "RedeemError",
    "authorize_ws",
    "enroll_allowed",
    "redeem",
    "refresh_loop",
    "require_token",
    "setup",
    "verify",
]
