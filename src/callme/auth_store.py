"""Magasin d'authentification (Postgres) — deux tables, hash uniquement.

  app_users        : numéro -> HASH du token (durable, révocable)
  enrollment_codes : HASH d'un code court à usage unique (éphémère, 15 min)

On ne stocke JAMAIS le token ni le code en clair, seulement leur SHA-256.
Le token en clair n'existe qu'un instant : généré au `redeem`, renvoyé une fois
à l'app, puis seul son hash persiste.

Connexions psycopg courtes (une par opération) : robuste aux coupures, et les
écritures sont rares (le chemin chaud de vérification passe par le cache mémoire
de callme.auth, pas par ce module).
"""

from __future__ import annotations

import hashlib
import os
import secrets
from datetime import UTC, datetime, timedelta


def _database_url() -> str:
    """URL de la base, lue au moment de la connexion (pas à l'import).

    Le serveur charge .env au démarrage, APRÈS l'import de ce module : lire la
    variable à l'import figeait l'ancienne valeur par défaut. Pas de mot de
    passe par défaut dans le code : il vit uniquement dans .env.
    """
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL manquante : la définir dans .env")
    return url


# Alphabet lisible : sans caractères ambigus (pas de 0/O/1/I/L).
_CODE_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
CODE_LEN = 8
CODE_TTL_MIN = 15


class RedeemError(Exception):
    """Code d'enrôlement invalide, expiré ou déjà utilisé."""


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _norm(code: str) -> str:
    """Normalise un code saisi par un humain (tirets/espaces, casse)."""
    return code.replace("-", "").replace(" ", "").strip().upper()


def _gen_code() -> str:
    raw = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(CODE_LEN))
    return f"{raw[:4]}-{raw[4:]}"


class AuthStore:
    def __init__(self, dsn: str | None = None):
        self.dsn = dsn  # None : DATABASE_URL lue à chaque connexion

    def _connect(self):
        # Import paresseux (convention du projet, cf. rag/profile_store.py) :
        # importer ce module ne doit pas exiger psycopg — la CI et les tests
        # tournent sans l'extra [rag].
        import psycopg

        return psycopg.connect(self.dsn or _database_url())

    def ensure_table(self) -> None:
        """Crée les tables si besoin (idempotent)."""
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS app_users (
                        phone        TEXT PRIMARY KEY,
                        token_sha256 TEXT NOT NULL UNIQUE,
                        active       BOOLEAN NOT NULL DEFAULT TRUE,
                        created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
                        revoked_at   TIMESTAMPTZ
                    );
                    CREATE TABLE IF NOT EXISTS enrollment_codes (
                        code_sha256 TEXT PRIMARY KEY,
                        phone       TEXT NOT NULL,
                        expires_at  TIMESTAMPTZ NOT NULL,
                        used_at     TIMESTAMPTZ,
                        created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                    );
                    """
                )
        finally:
            conn.close()

    def active_token_hashes(self) -> dict[str, str]:
        """{token_sha256: phone} pour tous les tokens actifs (chargement du cache)."""
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute("SELECT token_sha256, phone FROM app_users WHERE active")
                return {row[0]: row[1] for row in cur.fetchall()}
        finally:
            conn.close()

    def issue(self, phone: str) -> str:
        """Crée un code d'enrôlement à usage unique pour ce numéro. Renvoie le code brut."""
        code = _gen_code()
        expires = datetime.now(UTC) + timedelta(minutes=CODE_TTL_MIN)
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO enrollment_codes (code_sha256, phone, expires_at) "
                    "VALUES (%s, %s, %s)",
                    (_sha(_norm(code)), phone, expires),
                )
        finally:
            conn.close()
        return code

    def redeem(self, code: str) -> str:
        """Échange un code contre un token brut (généré ici, stocké haché).

        Lève RedeemError si le code est inconnu/expiré/déjà utilisé.
        """
        code_hash = _sha(_norm(code))
        token = secrets.token_urlsafe(32)
        token_hash = _sha(token)
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT phone, expires_at, used_at FROM enrollment_codes "
                    "WHERE code_sha256 = %s FOR UPDATE",
                    (code_hash,),
                )
                row = cur.fetchone()
                if row is None:
                    raise RedeemError("code inconnu")
                phone, expires_at, used_at = row
                if used_at is not None:
                    raise RedeemError("code déjà utilisé")
                if expires_at < datetime.now(UTC):
                    raise RedeemError("code expiré")
                cur.execute(
                    "UPDATE enrollment_codes SET used_at = now() WHERE code_sha256 = %s",
                    (code_hash,),
                )
                cur.execute(
                    """
                    INSERT INTO app_users (phone, token_sha256, active, revoked_at)
                    VALUES (%s, %s, TRUE, NULL)
                    ON CONFLICT (phone) DO UPDATE
                        SET token_sha256 = EXCLUDED.token_sha256,
                            active = TRUE, revoked_at = NULL
                    """,
                    (phone, token_hash),
                )
        finally:
            conn.close()
        return token

    def revoke(self, phone: str) -> bool:
        """Désactive le token d'un numéro. Effet au plus tard au prochain refresh du cache."""
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "UPDATE app_users SET active = FALSE, revoked_at = now() "
                    "WHERE phone = %s AND active",
                    (phone,),
                )
                return cur.rowcount > 0
        finally:
            conn.close()

    def list_users(self) -> list:
        conn = self._connect()
        try:
            with conn, conn.cursor() as cur:
                cur.execute(
                    "SELECT phone, active, created_at FROM app_users ORDER BY created_at"
                )
                return cur.fetchall()
        finally:
            conn.close()


# Instance partagée (callme.auth et manage_tokens.py s'en servent).
store = AuthStore()
