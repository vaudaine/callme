"""Persistance SQL de la réputation des numéros (table ``phone_reputation``).

Une ligne par numéro normalisé, avec deux jeux de compteurs (auto/manuel), un
par classe. Séparée des souvenirs vectoriels et des profils. Postgres via psycopg.
"""

from __future__ import annotations

from callme.rag.identity import normalize_phone
from callme.rag.reputation import CLASSES, Reputation


class PhoneReputationStore:
    """Compteurs de classification par numéro, persistés en SQL."""

    def __init__(self, database_url: str, table: str = "phone_reputation") -> None:
        self.database_url = database_url
        self.table = table

    def _connect(self):
        import psycopg

        return psycopg.connect(self.database_url)

    def ensure_table(self) -> None:
        # Deux colonnes de compteur par classe : auto_<classe> et manual_<classe>.
        cols = ",\n".join(
            f"            auto_{c} INTEGER NOT NULL DEFAULT 0,\n"
            f"            manual_{c} INTEGER NOT NULL DEFAULT 0"
            for c in CLASSES
        )
        sql = (
            f"CREATE TABLE IF NOT EXISTS {self.table} (\n"
            f"            phone TEXT PRIMARY KEY,\n{cols}\n        )"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql)
            conn.commit()

    def bump(self, phone: str, call_type: str, manual: bool = False) -> None:
        """Incrémente (upsert) le compteur de la classe pour ce numéro."""
        phone = normalize_phone(phone)
        if not phone:
            return
        if call_type not in CLASSES:
            call_type = "inconnu"
        prefix = "manual" if manual else "auto"
        col = f"{prefix}_{call_type}"
        # Upsert : crée la ligne si absente, sinon incrémente la bonne colonne.
        sql = (
            f"INSERT INTO {self.table} (phone, {col}) VALUES (%s, 1) "
            f"ON CONFLICT (phone) DO UPDATE SET {col} = {self.table}.{col} + 1"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (phone,))
            conn.commit()

    def set_manual(self, phone: str, call_type: str) -> None:
        """Fixe le classement MANUEL du numéro à une seule classe (idempotent).

        Contrairement à :meth:`bump`, n'incrémente pas : met la classe choisie à
        1 et remet les autres classes manuelles à 0. Recliquer la même classe ne
        change rien ; choisir une autre classe bascule le vote. Les compteurs
        automatiques (``auto_*``) ne sont pas touchés.
        """
        phone = normalize_phone(phone)
        if not phone:
            return
        if call_type not in CLASSES:
            call_type = "inconnu"
        manual_cols = [f"manual_{c}" for c in CLASSES]
        values = [1 if c == call_type else 0 for c in CLASSES]
        col_list = ", ".join(manual_cols)
        placeholders = ", ".join(["%s"] * len(CLASSES))
        updates = ", ".join(f"{col} = EXCLUDED.{col}" for col in manual_cols)
        sql = (
            f"INSERT INTO {self.table} (phone, {col_list}) "
            f"VALUES (%s, {placeholders}) "
            f"ON CONFLICT (phone) DO UPDATE SET {updates}"
        )
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (phone, *values))
            conn.commit()

    def get(self, phone: str) -> Reputation:
        """Lit la réputation d'un numéro (compteurs à zéro si inconnu)."""
        phone = normalize_phone(phone)
        rep = Reputation(phone=phone)
        if not phone:
            return rep
        auto_cols = [f"auto_{c}" for c in CLASSES]
        manual_cols = [f"manual_{c}" for c in CLASSES]
        cols = ", ".join(auto_cols + manual_cols)
        sql = f"SELECT {cols} FROM {self.table} WHERE phone = %s"
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (phone,))
            row = cur.fetchone()
        if row:
            n = len(CLASSES)
            for i, c in enumerate(CLASSES):
                rep.auto[c] = row[i]
                rep.manual[c] = row[n + i]
        return rep
