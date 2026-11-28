# Journal d'apprentissage

> **Modèle.** Ta copie personnelle est `mon_travail/suivi/journal.md`, créée par `python tools/start_chapter.py --init` : c'est elle que tu remplis.

Une entrée par séance, **trois champs, cinq minutes**, à la fin : ce que tu as fait, ce que tu as compris (une phrase, avec tes mots), la question qui reste. Le journal est un acte de rappel, pas un compte rendu : la phrase « compris » se rédige **sans** relire la fiche.

Dans ta copie d'un notebook, `wb.journal()` prépare l'entrée du jour (les exercices ✅ de la séance, le temps estimé) et y ajoute un **rappel du jour** : une question tirée des flashcards du chapitre en cours. Écris ta réponse, puis `wb.progress.recall_answer()` montre celle de la carte. Relis les « question à poser » avant la séance suivante ; apporte-les au tuteur (prompt P8) ou dans ton retour (prompt P7). Les temps réels qui s'écartent de plus de moitié du temps annoncé (« 13.24 : 2 h 40, annoncé 100 min ») servent à recaler les durées des chapitres suivants.

---

## Modèle (`wb.journal()` l'écrit pour toi ; sinon, copie-le)

### AAAA-MM-JJ · ch. X · … min
**Fait :** (les exercices, avec le temps réel s'il s'écarte ; la lecture ; les révisions Anki)
**Compris (une phrase, avec mes mots) :**
**Question à poser (ou à me poser) :**
**Rappel du jour :** (la question de `wb.journal()`)
→ ma réponse :

---

## Mes séances

<!-- Nouvelle entrée ci-dessous, la plus récente en haut -->
