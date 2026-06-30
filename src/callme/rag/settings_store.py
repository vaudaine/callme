"""Persistance SQL des réglages utilisateur (table ``user_settings``).

Une ligne par ``owner_id``. Repli sur des valeurs par défaut si l'utilisateur
n'a pas encore de réglage enregistré.
"""

from __future__ import annotations

from callme.rag.settings_model import DEFAULT_OWNER, UserSettings


class UserSettingsStore:
    """Réglages par utilisateur, persistés en SQL."""

    def __init__(self, database_url: str, table: str = "user_settings") -> None:
        self.database_url = database_url
        self.table = table

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url)

    def ensure_table(self) -> None:
        sql = (
            f"CREATE TABLE IF NOT EXISTS {self.table} (\n"
            f"            owner_id TEXT PRIMARY KEY,\n"
            f"            auto_filter BOOLEAN NOT NULL DEFAULT FALSE\n        )"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            conn.commit()

    def get(self, owner_id: str = DEFAULT_OWNER) -> UserSettings:
        """Lit les réglages d'un utilisateur (défauts si absent)."""
        sql = f"SELECT auto_filter FROM {self.table} WHERE owner_id = %s"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (owner_id,))
            row = cur.fetchone()
        if row is None:
            return UserSettings(owner_id=owner_id)
        return UserSettings(owner_id=owner_id, auto_filter=bool(row[0]))

    def set_auto_filter(
        self, auto_filter: bool, owner_id: str = DEFAULT_OWNER
    ) -> UserSettings:
        """Active/désactive le filtrage auto pour un utilisateur (upsert)."""
        sql = (
            f"INSERT INTO {self.table} (owner_id, auto_filter) VALUES (%s, %s) "
            f"ON CONFLICT (owner_id) DO UPDATE SET auto_filter = EXCLUDED.auto_filter"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (owner_id, auto_filter))
            conn.commit()
        return UserSettings(owner_id=owner_id, auto_filter=auto_filter)
