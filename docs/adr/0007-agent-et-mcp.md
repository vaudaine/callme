# 7. Couche agentique et serveur MCP

Date : 2026-06-27

## Statut
Accepté

## Contexte
Jusqu'ici, l'action de l'assistant (raccrocher, transmettre) était **devinée**
en parsant du texte libre produit par le LLM — fragile (cf. durcissement du
parseur). On veut une décision **structurée**, et exposer les capacités de
Callme à des clients externes (objectif « agentique + MCP » du projet).

## Décision
Une **session d'appel** (`CallSession`) porte l'état de décision. L'agent
« classifie en continu et s'arrête dès qu'il a tranché » : c'est le drapeau
`decided`. Des **outils** agissent sur la session :
`classifier` (décide + arrête), `raccrocher`, `chercher_souvenir` (RAG injecté),
`prendre_message`, `demander_precision`.

Les implémentations sont **pures et testées** ; la recherche de souvenirs est une
dépendance injectée (testable sans base ni modèle). Le `dispatch` est défensif :
outil inconnu ou arguments invalides -> résultat d'erreur, jamais d'exception.

Un **serveur MCP** (`mcp_server.py`, `FastMCP`) expose les mêmes outils via le
protocole, pour tout client compatible. Une seule source de vérité partagée entre
l'agent in-process et le serveur MCP.

## Conséquences
- Décision structurée plutôt que parsing fragile.
- Outils réutilisables (agent local ET clients MCP externes).
- `mcp` est un extra optionnel (`.[agent]`) ; le paquet s'importe sans lui.
- Reste à câbler : faire émettre des appels d'outils par Mistral (sortie
  structurée parsée, même philosophie que le bloc métadonnées), et brancher la
  session dans le serveur VoIP. Évalué via le harnais existant.
- Pistes d'outils : `consulter_agenda` (vrai MCP Google Calendar), `signaler_numero`.
