# Audit pédagogique du workbook — cadre commun (session 80)

Le workbook `/home/claude/workbookia` est terminé : 29 chapitres (+ 0A, 0B), six checkpoints avec mini-projets, huit chapitres bonus, un projet final. Il a été généré pour accompagner le livre de Glassner (*Deep Learning: From Basics to Practice*, 2018). **L'utilisateur veut maintenant une passe d'amélioration affranchie du livre : le seul critère est la qualité de l'apprentissage.** Il a donné carte blanche : ajouter, supprimer, modifier, et surtout des **schémas, animations, images, widgets interactifs**, tout ce qui rend l'apprentissage fluide.

Tu es un **auditeur** : tu ne modifies rien, tu diagnostiques et tu proposes. D'autres agents appliqueront.

## L'apprenant (BIBLE §1)
Reconversion vers les métiers de l'IA ; maths de lycée ; Python appris dans le workbook (0A) ; Colab + PC sans GPU ; temps illimité, mais il doit **rester motivé** sur ≈ 900 h ; français, code en anglais.

## Ce que tu lis d'abord
- `CLAUDE.md`, `docs/BIBLE.md` §1, §2, §11, §12, §14, §15 (règles pédagogiques), `docs/METHODE.md` §4 (comment l'apprenant travaille un chapitre).
- Puis **ton périmètre** (fichier de périmètre à côté de celui-ci) : pour chaque chapitre, lis `01_fiche.md` en entier, feuillette `02_exercices.md`, ouvre `03_notebook.ipynb` (lis les cellules Markdown et quelques cellules de code, dans l'ordre), regarde chaque figure de `figures/` (outil Read sur le PNG), jette un œil à `04_indices.md` et `05_solutions.md`, et au `flashcards.csv`.

## Les lentilles de l'audit
Lis **comme l'apprenant**, pas comme un relecteur de conformité. Pour chaque chapitre, demande-toi :

1. **Charge cognitive.** La fiche fait 7 000 à 15 000 mots (1 à 2 h de lecture). Où est-ce dense pour rien ? Quelles sections de 500 mots seraient remplacées avec profit par **un schéma** (statique), **une animation** (GIF de quelques secondes : une descente de gradient, un noyau de convolution qui glisse, une porte de LSTM qui s'ouvre, l'attention qui se focalise, un VAE qui échantillonne…) ou **un widget interactif** (un slider dans le notebook : learning rate, température de la softmax, λ de régularisation, nombre de voisins…) ? Donne pour chacun : l'emplacement exact (section), ce que montre le visuel, les paramètres à faire varier, et l'intuition qu'il doit déclencher. Sois concret : décris le visuel comme un storyboard.
2. **Intuition avant formalisme.** Chaque concept arrive-t-il par une image mentale concrète (un exemple chiffré, une analogie juste, une figure) avant la formule ? Repère les sections qui commencent par la formule.
3. **Apprentissage actif.** Ratio lire / faire. Y a-t-il des « arrêts actifs » dans la fiche (« avant de lire la suite, devine… », « calcule sur ce cas minuscule ») ? Les notebooks font-ils manipuler ou surtout exécuter ? Les 🔮 prédictions sont-elles bien placées ?
4. **Boucle de retour.** Les messages de `wb.check` et les indices enseignent-ils, ou jugent-ils ? Un apprenant bloqué sait-il quoi faire ?
5. **Progression et motivation.** Chaque chapitre dit-il *pourquoi* on l'apprend et où on va s'en servir (le fil vers le portfolio, l'entretien, le métier) ? Y a-t-il des victoires visibles tôt dans le chapitre ? Des paliers trop raides ? Des longueurs décourageantes ?
6. **Navigation.** L'apprenant sait-il en moins d'une minute quoi faire ensuite ? Les renvois sont-ils utiles ou envahissants ?
7. **Redondance et obsolescence hors livre.** Puisqu'on sort du contexte du livre : quelles sections n'existent que parce que le livre les traite (notions désuètes, détours) et pourraient être coupées, résumées ou passées en annexe ? Quels sujets manquent à un apprenant de 2026 ? Attention : les **ID d'exercices sont stables** et les stubs `mylearn` ne changent jamais ; on peut retirer un exercice du parcours ou le marquer facultatif, pas le renuméroter.
8. **Rétention.** Les flashcards sont-elles actives et bien choisies ? Y a-t-il des rappels espacés entre chapitres (🔁) qui ciblent ce qu'on oublie vraiment ?

## Ce que tu rends
`rapport.md` dans ton dossier (donné dans ton périmètre), structuré ainsi :
1. **Diagnostic en 15 lignes** de ton périmètre : forces, faiblesses, le ressenti d'un apprenant.
2. **Tableau des propositions**, une ligne par proposition, triées par **impact sur l'apprentissage** (fort / moyen / faible) puis par effort (petit / moyen / grand). Colonnes : `ID` (A2-07…), chapitre, emplacement exact, type (`schéma`, `animation`, `widget`, `réécriture`, `coupe`, `ajout`, `exercice`, `navigation`, `feedback`, `flashcards`), description concrète (storyboard pour un visuel), intuition visée, impact, effort.
3. **Les 10 propositions à faire en premier**, détaillées (un paragraphe chacune, avec le storyboard du visuel s'il y en a un).
4. **Ce qu'il faut supprimer ou alléger**, avec la raison.
5. **Transversal** : tout ce qui dépasse ton périmètre (un outil, une convention, une annexe) va dans une section à part.

Reste factuel : cite les fichiers et les sections. Environ 30 à 60 propositions par périmètre. Ne modifie aucun fichier du dépôt. Réponse finale en 10 lignes.
