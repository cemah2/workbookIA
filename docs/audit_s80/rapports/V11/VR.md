# V11 · VR — relecteur de la vague 11

*Rapport tenu au fil de l'eau (2026-12-01).*

## 0. Échecs de `tests/infra` réglés en premier
- `test_order_2026_is_the_historical_order_up_to_cp5` : le test attend désormais `29 → B10 → B9 → B1 → B7` et `B4 < B11 < 25`.
- `test_order_2026_lines_of_the_fiches_agree_with_the_order` : lignes « Dans l'ordre 2026 » réécrites pour B10 (le second « ch. 29 » tombait après « avant »), B9 (« B10 (le tabulaire moderne) » → « SQL et la table d'entraînement »), B1 (vient après B9), B4 (le chapitre suivant est B11, puis 25), ch. 29 (prépare B10, puis B9 et B1).
- `test_recall_headers_…` : titres des 🔁 B9.R1-R3 en minuscule (contrat `chB9.json`, `build_chB9.py`, les deux notebooks, `06_mes_reponses.md`).
- `syllabus.py build` relancé ; `pytest tests/infra` : 1 487 verts, 16 ignorés.

## 1. Justesse
