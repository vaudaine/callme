"""Stockage du profil appelant : une table SQL simple (clé = caller_id).

Volontairement séparé de la recherche vectorielle : le profil est une donnée
mutable et unique par appelant, pas un vecteur. Une table relationnelle ordinaire
est l'outil adapté (lecture/écriture par clé primaire, pas de similarité).

psycopg est importé paresseusement pour ne pas alourdir l'import du package.
"""

from __future__ import annotations

import os

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS caller_profiles (
    caller_id  TEXT PRIMARY KEY,
    summary    TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

_UPSERT = """
INSERT INTO caller_profiles (caller_id, summary, updated_at)
VALUES (%s, %s, now())
ON CONFLICT (caller_id)
DO UPDATE SET summary = EXCLUDED.summary, updated_at = now();
"""

_SELECT = "SELECT summary FROM caller_profiles WHERE caller_id = %s;"


class CallerProfileStore:
    """Lit et met à jour la fiche d'un appelant dans Postgres."""

    def __init__(self, conninfo: str) -> None:
        self._conninfo = conninfo

    @classmethod
    def from_env(cls) -> CallerProfileStore:
        """Construit depuis ``DATABASE_URL`` et garantit la table."""
        store = cls(os.environ["DATABASE_URL"])
        store.ensure_table()
        return store

    def _connect(self):
        import psycopg

        return psycopg.connect(self._conninfo)

    def ensure_table(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE)
            conn.commit()

    def get(self, caller_id: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(_SELECT, (caller_id,)).fetchone()
            return row[0] if row else None

    def upsert(self, caller_id: str, summary: str) -> None:
        with self._connect() as conn:
            conn.execute(_UPSERT, (caller_id, summary))
            conn.commit()
