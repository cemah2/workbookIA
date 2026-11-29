# Vague 8 (ordre 2026, checkpoints, projet final, bilan) — cadre commun

Tu fais **une part** de la vague V8 du plan `docs/AMELIORATIONS.md` (§3 V8, §4) du workbook `/home/claude/workbookia`. Les sept vagues précédentes ont converti toutes les fiches (`CONVERTED` dans `tests/infra/test_fiche_conventions.py`) ; cette vague remet d'équerre ce qui est transversal. Invariants : ID d'exercices stables ; stubs `mylearn` et MANIFEST inchangés (il ne grandit que pour un stub indispensable) ; jamais d'écriture dans `mon_travail/` ; un exercice peut devenir `optional`, jamais disparaître.

## Lis d'abord
`CLAUDE.md` ; `docs/AMELIORATIONS.md` §2, §3 V8, §4, §5, §6 ; `docs/BIBLE.md` §12, §14, §17 (checkpoints), §22 (les trente dernières lignes : les leçons de la passe) ; `docs/audit_s80/A6.md` §3 n° 1 et §5 T1 (ordre 2026), `docs/audit_s80/A0.md` (A0-16, A0-17, A0-23, A0-44) ; les rapports `docs/audit_s80/rapports/V7/*.md` (sections « reste à faire » et « écarts ») et `docs/audit_s80/rapports/V6/VR.md` §7 ; `tools/syllabus.py` en entier ; `docs/VISUELS.md`.

## Règles
- Environnement : `cd /home/claude/workbookia && export PATH=/root/venv313/bin:$PATH PYTHONPATH=src:tools:tools/chapters:solutions`.
- **Mémoire** : 7 Go, le conteneur redémarre si on dépasse ; toute commande lourde : `flock /tmp/claude-0/-home-claude/d0ad1154-96ff-53e5-aebd-0edf604016be/scratchpad/s62/heavy.lock nice -n 10 timeout N env OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=1 ARROW_DEFAULT_MEMORY_POOL=system bash docs/audit_s80/briefs/guard.sh <cmd>`, au premier plan, une à la fois. D'autres constructeurs travaillent en parallèle : sur les fichiers partagés, remplacement exact après relecture ; ne touche qu'à ton périmètre.
- Ne commite rien. `syllabus.py build` : **seul le constructeur V8a y touche et le lance** ; les autres ne le lancent pas.
- Pas de jargon de fabrication (« audit », « vague », « A6-xx », « session NN », « storyboard »…) dans un texte lu par l'apprenant (test infra) ; vocabulaire du §5 ; tutoiement ; code en anglais.
- Chaîne : `syllabus.py check`, `pytest tests/infra`, et pour tout notebook touché `run_all_notebooks.py … --inplace` puis `build_answers.py <ce notebook>` (jamais `--accept` sans raison écrite) et « Tout exécuter » à vide du notebook de l'apprenant.
- Coche tes lignes dans le tableau V8 de `docs/AMELIORATIONS.md` ; rapport au fur et à mesure dans `docs/audit_s80/rapports/V8/<part>.md` (fait / choix / écarts pour PROGRESS / reste à faire / ligne proposée pour le §22). Réponse finale en 10 lignes.
