# V8 — VL : apprenant simulé sur les checkpoints 1 à 6 et le projet final

Copie de travail : `scratchpad/s80/V8/VL/COPIE` (tar sans `.git`, `data/downloads` en liens, `mon_travail` recréé par `start_chapter.py --init`). Aucun rapport ni corrigé lu avant la fin de chaque checkpoint.

## Navigation (README, PARCOURS, JOUR_1)

Verdict : en moins d'une minute je sais quoi faire (badge → démo → hello_ml → 0A) et pourquoi l'ordre 2026 (les Transformers 70 h plus tôt) ; la frise est lisible et apprend quelque chose (le poids des mini-projets, l'entrelacement VI/bonus).

1. **Gênant — « 900 heures » contre « 777 h ».** `00_setup/JOUR_1.md` l. 61 (« t'aidera pendant 900 heures ») et `docs/METHODE.md` l. 4 (« 900 heures sans décrocher ») contredisent le README et PARCOURS (≈ 777 h complet, ≈ 463 h rapide). Correction : « pendant des centaines d'heures » ou générer le chiffre (≈ 780 h).
2. **Gênant — le tableau du plan du README range CP6 juste après le ch. 29 et les bonus après CP6**, alors que la phrase en dessous dit que CP6 vient après B6. Le débutant qui suit le tableau de haut en bas suit l'ordre historique sans le savoir. Correction : une note dans la cellule CP6 (« dans l'ordre 2026 : après B6 ») ou un renvoi « Ordre conseillé » juste sous le tableau du plan.
3. **Détail — PARCOURS : les listes repliées restent rangées par partie (ordre historique)** ; c'est dit (« les chapitres ci-dessous sont rangés par partie ») mais le lecteur qui avance dans l'ordre 2026 doit sauter de la partie VI à VII et revenir. Correction : un lien d'ancre par étape dans le tableau « Ordre conseillé 2026 » (colonne Chapitre → `#ch-29` etc.).
4. **Détail — temps CP incohérents d'une vue à l'autre** : le tableau de l'ordre 2026 donne CP6 = 14 h et ch. 29 = 9,2 h, les résumés repliés « CP6 … 14 ex., 2,0 h » et « ch. 29 … 7,9 h ». On comprend après coup (examen seul contre examen + synthèse + mini-projet ; exercices contre exercices + lecture), mais rien ne le dit. Correction : en-tête de colonne « Complet (lecture, mini-projet compris) » ou une phrase sous le tableau.
5. **Détail — le contenu des `<summary>` n'est pas expliqué** (« Héritage et super() · utils.argmax · … ») : quatre titres d'exercices sans dire pourquoi ceux-là (les plus longs ? les 🏆 ?). Correction : « — à retenir : » ou « exercices phares : ».
6. **Détail — frise : fragments sans étiquette en début de ligne** (le ch. 10 et le ch. 20 coupés en une fine bande, B4 coupé en deux) : on se demande ce qu'est la bande verte ou orange de 3 px. Correction : éviter de couper une case de moins de ~2 % ou répéter l'étiquette en petit.
7. **Détail — l'ordre 2026 n'apparaît pas dans JOUR_1** sauf « dans l'ordre conseillé » sous la frise ; suffisant le jour 1, mais un lien vers `PARCOURS.md#ordre-2026` éviterait la question « conseillé par qui ? ».

## CP1 — Fondations

Fait : révision 20/20 questions (15 chiffrées, 5 auto-évaluées), deux fausses exprès (rev4 = 0,9, la sensibilité ; rev14 = 1,67, ddof = 1) ; synthèse et carte à trous ; examen chronométré sur CP1.4, CP1.6, CP1.8, CP1.11 + les deux questions de code ; export `--checkpoint 1` (55 cartes, 3 images).

1. **Gênant — CP1.6 f : le message de `wb.check` se trompe de diagnostic, et le corrigé montre un calcul qui donne l'autre valeur.** J'ai réutilisé la precision arrondie 0,319 et obtenu 0,840 (3 décimales). `wb.check` répond « ta valeur est juste à 2 décimale(s), mais l'énoncé en demande 3 » : faux, j'en ai donné 3 ; l'erreur est l'arrondi intermédiaire. Pire, `03_examen_corrige.md` l. 116 écrit $\frac{0{,}90 \times 0{,}319}{0{,}90 \times 0{,}319 + 0{,}08 \times 0{,}681} \approx 0{,}841$, alors que ce calcul donne 0,8401. Correction : dans le corrigé, écrire le calcul avec 900/2820 (ou par les cotes : $\frac{1}{24} \times 11{,}25^2$) et ajouter la phrase sur l'arrondi trop tôt comme en CP1.8 e ; dans `03_examen_solutions`, ajouter à `mistakes` la valeur 0,840 avec « tu as réutilisé la precision arrondie de b) : garde toutes ses décimales » ; dans le sujet, ajouter « (sans arrondir b)) » comme en CP1.8 e.
2. **Gênant — la carte complète suit immédiatement la carte à trous** (`05_synthese.md` §1) : en faisant défiler pour lire la consigne, on voit les réponses. Correction : mettre la carte complète dans un `<details><summary>Corrigé de la carte</summary>`.
3. **Détail — deux blancs de la carte à trous se lisent ailleurs sur la même image** : (10) « bootstrap » est écrit dans la case Statistiques, (12) « cross-entropy » dans la case Information. Remplissage de tête : 10/12 sans hésiter, (5) « calibration » est le seul vraiment difficile (on pense à AUC). Correction : blanchir aussi « bootstrap » dans la case ch. 2 (ou choisir un autre mot pour (10)) et « cross-entropy » dans la case ch. 6.
4. **Détail — pas de « film de la partie » en CP1 à CP4** alors que chaque chapitre 1 à 20 a 1 à 4 GIF (ch. 18 : 4, ch. 19 : 3). Le plan ne le prévoyait que pour CP5-CP6 ; l'apprenant qui a vu le film en CP5 se demande pourquoi CP1-CP4 n'en ont pas. Correction (V9) : un film de 5-7 GIF par checkpoint, les GIF existent déjà.
5. **Bon — la révision renvoie à la bonne section** : rev4 → « tu as donné la sensibilité, P(positif | malade) » + §3.8 ; rev14 → « tu as divisé par n − 1 » + 0B §101.7.4. Les deux messages nomment l'erreur exacte.
6. **Détail — `revision_self` affiche aussi sa valeur de retour** (`True` / `False` sous le message), parce que l'appel est la dernière expression de la cellule. Correction : renvoyer `None` dans un notebook, ou terminer la cellule par `;`.
7. **Détail — numérotation « §101.2.4 », « §100.8.5 » pour 0B et 0A** dans les titres de la révision : le débutant cherche un « chapitre 101 ». C'est la numérotation interne des fiches 0A/0B ; un mot suffit (« 0B, section 101.2.4 de la fiche »), ou la remplacer par le titre seul.
8. **Détail — CP1.11 h : le sujet demande « Que vaut H(p, q') ? », le notebook « is H(p, q') finite? True / False »** : on hésite entre écrire `inf` et `False`. Correction : accepter `float("inf")` ou aligner le libellé du sujet (« est-elle finie ? »).
9. **Détail — rev15 indique « Réponse chiffrée (nombre entier) » pour une liste** `[6, 15]` : « (liste de deux entiers) ».
10. **Détail — flashcard `bootstrap_score` : « retirer 200 exemples avec remise »** se lit « enlever » ; écrire « tirer à nouveau 200 exemples, avec remise ». Carte image `anki_concentration.png` : le recto ne dit pas combien de lancers ont A et B, alors que le verso parle de « cent fois plus de lancers » ; ajouter « A : 20 lancers, B : 2 000 » dans la légende.
11. **Temps et barème** : CP1.4 (≈ 9 min), CP1.6 (≈ 13 min, sept items pour 12 min : juste), CP1.8 (≈ 9 min), CP1.11 (≈ 12 min) ; barème crédible, l'énoncé se comprend sans corrigé. Partie B : 25/26 chiffrées justes, 8/8 propriétés du code.

**Verdict CP1** : solide et bien guidé ; une incohérence corrigé/vérificateur sur CP1.6 f à réparer, la carte à trous à cacher derrière un `<details>`.

## CP2 — Concepts

Fait : révision 20/20, deux fausses exprès (rev3 = 7 mises à jour, arrondi vers le bas ; rev6 = [2, 6], biais non élevé au carré) ; synthèse (carte image « généraliser » + carte Mermaid) ; examen chronométré sur CP2.3, CP2.6, CP2.8, CP2.13 (24/24 en partie B) ; export `--checkpoint 2` (46 cartes, 4 images).

1. **Bon — les deux erreurs exprès sont nommées et renvoient à la bonne section** : rev3 → « tu as arrondi vers le bas : le dernier mini-batch, incomplet, donne aussi une mise à jour » + §8.2 ; rev6 → « tu as donné le biais, pas son carré » + §9.6.1.
2. **Détail — rev3 est ambiguë sans le message** : l'énoncé ne dit pas si le dernier mini-batch incomplet est gardé (`drop_last=False`) ; 7 est défendable. Correction : « le dernier mini-batch, incomplet, est gardé » dans l'énoncé.
3. **Gênant — CP2.6 et CP2.3 sous-estimés pour le public visé** : CP2.6 enchaîne une démonstration en trois temps, quatre calculs et un changement d'échelle (≈ 18 min pour moi, qui connais la méthode) pour 15 min ; CP2.3 a dix items (≈ 16 min) pour 15 min. Le total (117 min) laisse peu de marge. Correction : 18 min pour CP2.6 (ou retirer c), redondant avec a-b) ; passer CP2.3 i en question à part de 3 min, ou réduire le reste.
4. **Bon — la carte image « généraliser »** (`carte_generaliser.png`) se lit en dix secondes et la phrase sur chaque branche est exactement ce qu'il faut savoir dire ; la carte Mermaid détaillée vient après, à bon escient.
5. **Détail — pas de carte à trous en CP2** (ni film) : la consigne « redessine la carte mentale de mémoire » reste sans support pour se vérifier élément par élément. Correction (V9) : la même carte à trous qu'en CP1, générée depuis la source Mermaid.
6. **Détail — flashcard image `biais_image` : « Un test venu d'ailleurs que l'arc échantillonné »** est mal construit ; écrire « un test pris ailleurs que dans l'arc échantillonné ».
7. **Détail — la partie B affiche « Propriétés du code (CP2.10, CP2.11) : 0 sur 0 »** quand les questions de code ne sont pas faites : lire « pas encore vérifiées » plutôt qu'un 0/0.
8. **Temps et barème** : CP2.8 (≈ 14 min, le tableau de la consigne aide beaucoup), CP2.13 (≈ 10 min) crédibles ; énoncés compris sans corrigé, les « Compare des distances au carré : pas besoin de racines » et le tableau imposé du perceptron sont de bons guides.

**Verdict CP2** : propre et juste ; seul le temps de CP2.3/CP2.6 est optimiste pour un débutant.

## CP3 — ML classique

Fait : révision 20/20, deux fausses exprès (rev7 = 0,05, corrélation oubliée ; rev8 = 30, `refit` oublié) ; synthèse ; examen chronométré sur CP3.3, CP3.4, CP3.5, CP3.13 (25/25 en partie B) ; export `--checkpoint 3` (42 cartes, 4 images).

1. **Bon — messages de la révision exacts** : rev7 → « tu as oublié la corrélation : la variance ne descend jamais sous ρ » + §14.4 ; rev8 → « tu as oublié le réentraînement final (refit=True) » + §15.9.3.
2. **Gênant — carte image `frontieres_image` (anki_frontieres.png) : le recto demande « lesquels de ces classifieurs… »** mais l'image n'affiche que « panneau 1 » à « panneau 5 », sans nom ; le verso parle de kNN, SVM RBF et arbre sans dire quel panneau est lequel, et ne dit rien des deux autres panneaux. On ne peut ni répondre ni se corriger. Correction : verso « panneau 1 (arbre) : s'en moque ; panneaux 3 et 5 (kNN, SVM RBF) : changent ; … », ou recto « Le panneau 1 est un arbre, le 3 un SVM RBF, le 5 un kNN : lesquels changent… ».
3. **Gênant — CP3.5 : onze items (AdaBoost + gradient boosting) pour 10 min** ; ≈ 14 min pour moi, la recherche du meilleur seuil de la souche de régression (h) prend à elle seule 4 min. CP3.4 (≈ 8 min pour 7 min, cinq distances standardisées à la main) aussi. L'examen affiche 111 min : il y a la place de donner 13 min à CP3.5 et 9 à CP3.4 sous les 120 min.
4. **Détail — pas de carte à trous ni de film en CP3**, alors que ch. 12-15 ont 1 ou 2 GIF chacun ; la section 3 « Quel classifieur quand ? » avec l'arbre `arbre_modele.png` est en revanche très utile.
5. **Bon — CP3.13** (démontrer puis chiffrer la variance d'une moyenne corrélée) : énoncé autoportant (la formule de la variance d'une somme est donnée), le d) « plus petit M » est un vrai test de compréhension ; 10 min crédibles.
6. **Détail — CP3.4 b/e : la réponse est une espèce** ; le commentaire du notebook ne dit pas sous quelle forme (« 'Adélie' » avec accent ? « Adelie » ?). Mon `'Adélie'` passe ; préciser « une chaîne : 'Adélie' ou 'Chinstrap' » dans le commentaire.
7. **Détail — « Propriétés du code (CP3.6, CP3.7) : 0 sur 0 »** quand le code n'est pas fait (même remarque qu'en CP2).

**Verdict CP3** : examen juste et bien vérifié ; une carte image inutilisable et deux questions trop serrées.

