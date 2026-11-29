# V7 — relecture (VR)

État : en cours.

## Corrections faites
- **B3.27** : la pente MATH de 2,59 est revenue sur machine calme (7,8 → 74,9 ms entre 1 024 et 2 048 tokens : la matrice de 64 Mio sort des caches, effet physique, pas la charge). Tolérance 1,5–2,5 → 1,5–3,0 (`chB3_code2.py`, commentaire), message de succès qui explique le dépassement de 2, `05_solutions.md` (fourchette 1,8–2,6 et la raison du cache).
