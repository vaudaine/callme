# 2. Twilio comme fournisseur VoIP initial

Date : 2026-06-07

## Statut
Accepté (réévaluation prévue : migration Telnyx)

## Contexte
Le pipeline a besoin de streaming audio bidirectionnel temps réel via WebSocket.
Twilio (Media Streams), Telnyx, SignalWire et OVH SIP ont été évalués.

## Décision
Démarrer sur **Twilio** : déjà intégré et validé de bout en bout, Media Streams
mûr, numéros FR disponibles. Telnyx est noté comme cible (API quasi identique,
~50 % moins cher) pour une migration ultérieure une fois le produit validé.

## Conséquences
- Time-to-market minimal : aucune réécriture pour avancer.
- Coût supérieur à Telnyx -> migration planifiée quand le volume le justifiera.
- OVH (SIP brut + Asterisk) réservé à la mutualisation de numéro, plus tard.
