"""
Petit client de TEST pour voir le flux texte de transcription en direct.

But : prouver que le serveur diffuse bien la transcription en texte léger,
sans avoir à rebuilder l'app Android.

Usage :
  1. Lance le serveur VoIP :   python voip_server.py
  2. Dans un autre terminal :   python watch_transcript.py
  3. Appelle ton numéro 09 et parle.
  4. Les lignes de transcription s'affichent ici en direct.

Dépendance :  pip install websockets
"""

import asyncio
import json
import sys

import websockets

SERVER = sys.argv[1] if len(sys.argv) > 1 else "ws://localhost:8080/app-stream"


async def main():
    print(f"Connexion à {SERVER} ...")
    async with websockets.connect(SERVER) as ws:
        print("Connecté. En attente de transcription (Ctrl+C pour quitter)\n")
        async for raw in ws:
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "transcript":
                who = "🎤 Appelant " if msg["speaker"] == "caller" else "🤖 Assistant"
                print(f"{who} : {msg['text']}")
            elif t == "call_info":
                print(f"   ── [{msg['call_type']}] {msg['interlocuteur']} — {msg['objet']}")
            elif t == "status":
                print(f"   (statut : {msg['value']})")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nArrêt.")
