#!/usr/bin/env python3
"""Gestion des acces — codes d'enrolement a usage unique, par numero.

Usage (venv, depuis ~/Callme2) :
    python manage_tokens.py issue  +33612345678   # cree un code, l'affiche
    python manage_tokens.py list                   # liste les utilisateurs
    python manage_tokens.py revoke +33612345678    # revoque

Le code (8 caracteres, valide 15 min, usage unique) est a envoyer a la personne
par le canal de ton choix (mail / SMS / Signal...). Elle le saisit UNE fois dans
l'app (ecran d'enrolement) : l'app l'echange contre son token via POST /enroll.

On ne stocke jamais le token ni le code en clair (seulement leur hash SHA-256).
Une revocation prend effet au plus tard apres ~30 s (rafraichissement du cache).
"""

import os
import sys

from callme.auth_store import store


def _load_dotenv(path: str = ".env") -> None:
    """Charge .env (DATABASE_URL) sans écraser l'environnement existant."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())


def main() -> None:
    _load_dotenv()
    store.ensure_table()
    args = sys.argv
    if len(args) == 3 and args[1] == "issue":
        code = store.issue(args[2])
        print(f"\nCode d'enrolement pour {args[2]} (valide 15 min, usage unique) :\n")
        print(f"    {code}\n")
        print("Envoie-le a la personne : elle le saisit dans l'app -> enrolee.\n")
    elif len(args) == 2 and args[1] == "list":
        rows = store.list_users()
        if not rows:
            print("(aucun utilisateur)")
            return
        for phone, active, created in rows:
            state = "actif  " if active else "revoque"
            print(f"  [{state}] {phone}  (depuis {created:%Y-%m-%d %H:%M:%S})")
    elif len(args) == 3 and args[1] == "revoke":
        ok = store.revoke(args[2])
        print(
            f"{args[2]} -> revoque."
            if ok
            else f"{args[2]} introuvable ou deja revoque."
        )
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
