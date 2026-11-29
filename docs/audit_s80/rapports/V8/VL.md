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

## CP4 — Réseaux de neurones

Fait : révision 20/20, deux fausses exprès (rev2 = 0,07, l'écart-type de LeCun/Glorot ; rev7 = 3,0, le gradient au lieu de la vitesse limite) ; synthèse ; examen chronométré sur CP4.2, CP4.3, CP4.4 et la nouvelle **CP4.15** (25/26 en partie B, l'erreur est la mienne : 0,9412 au lieu de 0,9411 en CP4.4 g, et le message « une seule unité d'écart… arrondi trop tôt » l'explique bien) ; export `--checkpoint 4` (47 cartes, 2 images).

1. **Bon — CP4.15 (nouvelle) se comprend sans corrigé et teste vraiment le diagnostic** : les cinq allures sont nettes (palier puis marche à l'epoch 20 pour P, plat sur ln 10 pour Q, envol vers `nan` pour R), deux leurres crédibles (S, le plateau de point selle, piège exactement l'erreur « l'initialisation nulle finit par se réveiller ») ; l'histogramme par couche se lit d'un coup d'œil. 3 min pour moi, 5 min annoncées, 0,5 point : barème et temps crédibles. Le corrigé explique pourquoi S et T ne servent pas : très bien.
2. **Détail — CP4.15, figure des gradients : l'histogramme de la couche 6 est coupé à droite** (la dernière barre, haute, touche le bord vers 0,0018) : on se demande si l'axe tronque des valeurs. Correction : élargir l'axe commun à ±0,002 ou dire « axe tronqué ».
3. **Détail — CP4.15 a) : rien dans l'énoncé ne dit que le palier avant l'epoch 20 est attendu** ; un apprenant qui imagine une baisse continue puis une marche hésite entre P et T. Le corrigé est clair, l'énoncé pourrait dire « dessine d'abord la courbe, puis choisis » (c'est le titre) ; acceptable.
4. **Détail — rev7 : la réponse 3 (le gradient lui-même) n'a qu'un message générique** (« ta valeur est trop petite : un terme oublié… »). C'est l'erreur la plus probable : ajouter à `mistakes` « tu as donné le gradient d'un pas : la vitesse accumule, b → g / (1 − μ) ». rev2 en revanche nomme LeCun : parfait.
5. **Gênant — CP4.2 : neuf items (passe avant, rétropropagation complète, un pas de SGD sur tous les paramètres, nouvelle loss) pour 16 min** ; il m'en a fallu ≈ 20, et h) demande de recalculer toute la passe avant avec les sept paramètres mis à jour. Correction : 20 min, ou h) en bonus, ou ne mettre à jour que W⁽¹⁾ et W⁽²⁾.
6. **Bon — CP4.3 et CP4.4** (≈ 10 et 8 min) : les conventions (PyTorch pour le momentum, `nn.BatchNorm1d`, variance non biaisée pour la moyenne glissante) sont toutes écrites dans l'énoncé ; aucune ambiguïté.
7. **Détail — synthèse CP4 sans film ni carte à trous**, alors que les ch. 18 et 19 ont 4 et 3 GIF (rétropropagation, optimiseurs) : ce sont les animations les plus utiles à revoir avant un examen sur la rétropropagation.
8. **Détail — flashcards : seulement 2 cartes image** (contre 3 ou 4 ailleurs) ; elles sont bonnes (`anki_courbe_divergence`, `anki_voie_directe`).

**Verdict CP4** : la nouvelle CP4.15 est réussie ; CP4.2 trop long pour son temps.

## CP5 — Architectures (CNN, RNN, PyTorch en pratique)

Fait : révision 20/20, deux fausses exprès (rev2 = 800, biais oubliés ; rev5 = 416, un seul vecteur de biais par bloc) ; synthèse avec « le film de la partie » (8 GIF, images extraites et regardées image par image) ; examen chronométré sur CP5.2, CP5.3, CP5.12 et la nouvelle **CP5.15** (17/17 en partie B) ; export `--checkpoint 5` (40 cartes, 3 images).

1. **Bon — messages de la révision** : rev2 → « tu as oublié les biais (un par filtre) » + §21.7 ; rev5 → « tu n'as compté qu'un vecteur de biais par bloc ; PyTorch en a deux (b_ih et b_hh) » + §22.7. Exactement l'erreur d'un lecteur de vieux code Keras.
2. **Bon — le film de la partie rappelle vraiment les chapitres** : les huit GIF existent, les liens relatifs et les « version fixe » PNG résolvent tous ; la consigne « dis à voix haute ce que montre chacune avant de lire la légende » transforme le film en rappel actif. Le résiduel (barre qui fond sans raccourcis, 2,8 × 10⁻³ contre 0,74 après 18 blocs) et reshape/permute sont les plus parlants.
3. **Détail — `anim_lstm_portes.gif` : les images de transition affichent le titre final avec des valeurs intermédiaires** : « 1) Oublier : la porte f se ferme à 0,3 » au-dessus de « f = 0,65 » et « c × f = 2,5 × 0,65 = 1,62 » (0,5 s) ; idem « i = 0,45 » sous le titre « i = 0,9 », et « o = 0,25 » sous « la moitié de tanh(c_t) ». L'apprenant qui met en pause (ou lit l'image fixe d'un aperçu GitHub, qui montre parfois la 2ᵉ image) lit une formule contraire au titre. Correction : sur les images de transition, masquer la ligne de calcul ou titrer « f se ferme… » ; ou supprimer ces images (8 images seulement, la transition n'apporte pas de fluidité).
4. **Bon — CP5.15 (nouvelle) se comprend seule et ses leurres sont bien choisis** : le noyau de Sobel ① oblige à trancher « bords horizontaux » contre « verticaux » (l'erreur fréquente « lire par colonnes » est dans le corrigé), les cartes noires ② après ReLU = filtres morts, le damier ③ régulier, l'exemple FGSM ④. 3 min pour 4 annoncées ; 1 point pour quatre lettres est généreux mais cohérent avec CP4.15 (0,1 par lettre là-bas, 0,25 ici : **détail**, harmoniser).
5. **Détail — CP5.15, libellé (E) : « une convolution transposée dont le noyau ne se divise pas par le stride »** : c'est la taille du noyau qui n'est pas un multiple du stride ; écrire « dont la taille de noyau n'est pas un multiple du stride ».
6. **Détail — CP5.15 ④ : l'image est un chiffre 8 × 8 de scikit-learn et le modèle une régression softmax**, ce que seul le corrigé dit ; à ε = 0,1 sur 64 pixels la perturbation se voit nettement (fond gris), ce qui contredit un peu « petite perturbation » de (F). Correction : dire dans la légende « chiffre 8 × 8, modèle linéaire » et la phrase du corrigé sur les photos 224 × 224 en une ligne sous la figure.
7. **Détail — CP5.2 : sept items dont un champ récepteur à travers deux poolings et une convolution de stride 2 (f, 0,5 pt) pour 15 min** : ≈ 16 min pour moi, avec le risque classique d'oublier le saut (*jump*) après chaque pooling. Temps juste mais crédible ; le corrigé montre bien la récurrence « chaque couche ajoute (k − 1) × j » et liste les fausses valeurs typiques (7, 9, 15, 26, 29) : exemplaire. Gravité ramenée à **détail** (10 min de marge sur l'ensemble).
8. **Bon — CP5.3 et CP5.12** (≈ 8 et 6 min) : l'ordre des portes de PyTorch est rappelé, la somme sur t de la convolution 1D est demandée explicitement ; justes pour leur temps.
9. **Détail — la synthèse CP5 a le film mais toujours pas de carte à trous** ; comme le film, une version à trous de la carte Mermaid coûterait peu.

**Verdict CP5** : le meilleur checkpoint des cinq ; le film fonctionne, CP5.15 est une bonne question ; une animation LSTM à nettoyer.

## CP6 — Génératif et apprentissage par renforcement (réécrit, ordre 2026)

Fait : révision 20/20, deux fausses exprès (rev3 = 5, sans actualisation ; rev14 = 177, horizon oublié) ; synthèse (carte Mermaid, film de 7 GIF, deux figures citées) ; examen chronométré sur CP6.2, CP6.3 et les nouvelles **CP6.5** (pas DDPM) et **CP6.14** (ratio clippé de PPO), 14/14 en partie B, puis trois erreurs exprès sur CP6.5 c et CP6.14 b-c ; export `--checkpoint 6` (48 cartes, 3 images).

1. **Gênant — la révision cumulative de CP6 ignore B5, B8 (et le ch. 28)**, alors que l'examen, la synthèse et le README présentent CP6 comme la clôture du bloc « 25, 27, B5, 26, B8 » de l'ordre 2026 et interrogent DDPM (CP6.5) et PPO (CP6.14). Les 20 questions viennent des ch. 3, 15, 19-27 et 29 ; aucune sur le pas DDPM, ᾱ_t, DQN, le clip de PPO, la KL du RLHF. Correction : remplacer 3 ou 4 rappels des parties IV-V (rev11, rev13, rev16, rev18) par B5 (forme fermée x_t, nombre de passes), B8 (ratio ρ = e^Δlog π, cible DQN) ; mettre à jour la phrase d'en-tête (« chapitres 25 à 29 » → « le bloc 25, 27, B5, 26, B8 »).
2. **Gênant — `checkpoints/partie_6/README.md` : « une semaine après le dernier chapitre (ch. 29) »** contredit l'ordre 2026 qu'il cite deux lignes plus haut : le ch. 29 y est l'étape 32, le premier chapitre après CP5, à ≈ 240 h de CP6. Correction : « une semaine après le dernier chapitre du bloc (B6 dans l'ordre 2026, ch. 29 dans l'ordre historique) ». Le titre « (chapitres 25 à 29) » gagnerait aussi « + B5, B8 ».
3. **Bon — CP6.5 (nouvelle) : un pas DDPM faisable à la main en 7 min** : ᾱ₂ et ᾱ₃ sont donnés, la formule de μ_θ est écrite, ᾱ₃ = 0,9404² rend la racine exacte ; le d) (pas de bruit au dernier pas, 1 000 passes contre une) relie à l'oral. Le message sur l'erreur la plus probable (« la variance du posterior β̃₃, pas β₃ ») est exact.
4. **Bon — CP6.14 (nouvelle) : le ratio clippé de PPO en 6 min** : log-probabilités données (ρ = e^0,3), les deux signes de l'avantage montrent l'asymétrie du clip ; les messages de `wb.check` sur les deux pièges (garder le terme non clippé en b, le terme clippé en c) disent précisément quel terme le min garde. Barème (1 pt) et temps crédibles.
5. **Détail — CP6.14 d) demande « pourquoi ce garde-fou permet plusieurs epochs sur le même rollout »** : la réponse attendue (le gradient s'annule dès que ρ sort de [0,8 ; 1,2] dans le sens favorable) n'est déductible que si l'on a fait b) ; ajouter « (appuie-toi sur la dérivée de b) » guiderait sans donner.
6. **Bon — le film de CP6** : les sept GIF résolvent ; la légende de `anim_gan_1d` (« la loss de D collée à 1,386 dès l'epoch 5 : la loss ne dit pas la qualité ») et `anim_goodhart` sont exactement les idées à retenir ; `anim_remontee_q` vérifié image par image (0,8³ = 0,51, 0,5⁷ ≈ 0,008) : juste.
7. **Détail — `anim_goodhart.gif` : le panneau CartPole ne montre presque pas la dérive** (le chariot reste à la même place à l'œil d'une image à l'autre, seul le titre « |x| moyen : 1,03 m » change) ; la légende promet « le chariot dérive vers le bord ». Correction : placer le chariot à |x| moyen sur chaque image.
8. **Détail — flashcard image `goodhart_generatif` renvoie au « banc d'essai génératif »** (le MP6), que l'apprenant fait **après** l'examen selon le déroulé ; à la date de la synthèse, il ne le connaît pas. Correction : « dans un projet génératif » ou « le contrôle de mémorisation (MP6) ».
9. **Détail — en-tête de la révision : « chapitres 15, 19, 20, 21, 22, 23, 24, 25, 26, 27, 29, 3 »** : liste non triée (le 3 à la fin) ; trier, ou dire « ch. 25 à 29 et des rappels des ch. 3 à 24 ».
10. **Bon — la synthèse assume l'ordre 2026** (« ce checkpoint clôt le bloc… avec B6 et l'atelier du ch. 28 en route ») et les figures `trois_facons_de_generer.png` (annexes) et `checklist_dataset.png` (ch. 29) sont citées et résolvent.

**Verdict CP6** : examen réussi, les deux nouvelles questions sont justes et bien guidées ; la révision et le README n'ont pas suivi la réécriture « ordre 2026 ».


## Projet final (README, GRILLE, PF.3 et la check-list du ch. 29)

Verdict : la grille est la meilleure pièce du workbook (chaque critère a sa commande de vérification, les pénalités sont détectables dans git) ; les deux nouvelles variantes sont bien pensées sur le papier mais ni le kit, ni les indices, ni la grille de PF.6 ne les outillent. **Mon choix d'apprenant : génératif mesuré**, parce que le banc d'essai du MP6 donne le protocole tout fait et que tout tient sur CPU ; le LLM/RAG me tente davantage pour un emploi en 2026, mais je ne saurais pas combien de questions annoter ni comment les écrire sans « contaminer ».

1. **Gênant — LLM/RAG : la consigne d'annotation se contredit.** Le README range « des questions écrites en lisant les passages du test » parmi les pièges de contamination, alors que la GRILLE (PF.4) demande pour chaque question « l'identifiant du passage qui la contient » : la seule façon simple de produire cette annotation est d'écrire la question en lisant le passage. Correction : dire ce qui est permis (écrire à partir du passage, mais reformuler sans reprendre ses mots, ou faire écrire les questions par quelqu'un d'autre, ou les écrire avant d'avoir vu les résultats de la recherche) et ce qui est interdit (réécrire une question après avoir vu ce que BM25 trouvait).
2. **Gênant — LLM/RAG : aucun ordre de grandeur pour le jeu de questions.** La règle « au moins quelques milliers d'exemples » vise les documents ; pour un intervalle bootstrap « par question » qui dise quelque chose, il faut ≈ 100 questions de test, soit 200-300 annotées à la main. Correction : une ligne « 150 à 300 questions annotées, dont au moins 100 au test ; compte ≈ 1 min par question » dans le tableau des variantes, et le budget correspondant dans « Le budget ».
3. **Gênant — PF.6 pour un RAG sans entraînement** : trois critères de la grille (meilleur checkpoint et early stopping, 0,5 ; test d'apprentissage par cœur d'un mini-batch, 0,5 ; reproduction du run de `projet train`, 0,5) n'ont pas de sens si le RAG n'entraîne rien (pas de LoRA), et le tableau des variantes ne dit pas comment les lire. Correction : une ligne PF.6 de plus (« sans fine-tuning : le choix des chunks et de k sur la validation tient lieu de checkpoint ; le test d'apprentissage par cœur devient un test de recherche sur une question dont le passage est connu »), ou rendre LoRA obligatoire dans cette variante.
4. **Gênant — le kit `depart/` ne porte aucune des deux variantes** : `configs/fast.yaml` attend une métrique `sklearn.metrics.get_scorer` (`f1_macro`…), `evaluate.py` ne connaît ni recall@k ni distance de Fréchet, et `04_indices.md` n'a aucun indice LLM/RAG ou génératif. L'apprenant de ces variantes réécrit l'évaluation seul, alors que la pénalité de −3 et les critères PF.8 supposent les fichiers du kit (`test_results.json`, « différence model − classical »). Correction minimale : un paragraphe « Variantes » dans `04_indices.md` (quoi remplacer dans `evaluate.py`, où brancher `retrieval.py` de B4.17 ou la distance de Fréchet du MP6), et dire que la ligne « model − classical » se lit « retenu − BM25 » / « retenu − VAE ».
5. **Détail — « les trois modèles (naïf, classique, retenu) » de PF.8** : le naïf n'est défini ni pour le RAG ni pour le génératif (le plancher n'est pas un modèle naïf). Une ligne dans le tableau des variantes : « naïf = le LLM sans récupération » / « naïf = le générateur qui recopie l'entraînement ».
6. **Bon — PF.3 et la check-list du ch. 29 sont utilisables** : la figure `checklist_dataset.png` (huit cases, « Comment le voir » avec la commande, les exercices pour s'entraîner) se lit d'un coup d'œil et le critère « les huit cases cochées ou déclarées sans objet » est vérifiable.
7. **Détail — mais on ne peut pas cocher une image** : ni `notebooks/01_exploration.ipynb` ni `data/card.md` du kit n'ont les huit lignes de la check-list en texte (grep « check » vide). Correction : un tableau Markdown à huit lignes (question, commande, constat, décision) dans la première cellule du notebook 01, que le critère de la grille cite.
8. **Bon — critères mesurables** : 52 critères, chacun avec « Comment le vérifier » ; les seuils (14/20 portfolio) et la version (R) du parcours rapide sont clairs ; les vérifications communes en tête évitent de répéter les commandes.

## Suivi (`python tools/progress.py` après les six révisions et examens partiels)

1. **Gênant — la révision cumulative n'apparaît nulle part dans le suivi**, alors que chaque `06_revision.ipynb` promet : « `python tools/progress.py` la compte dans le bilan de la partie I ». `tools/progress.py` ne contient pas le mot « rev » ; ni le tableau de bord, ni `suivi/tdb/partie_*.md`, ni `mon_travail/README.md` n'ont de bilan de révision (sections à relire, nombre de ❌). Correction : soit une ligne par checkpoint dans le tableau de bord (« Révision : 18/20, à relire : §3.8, 0B §101.7.4 ») générée depuis `checks.jsonl` (les ID `CPN.revK` et les `fiche`/`section` sont déjà journalisés), soit retirer la phrase des six notebooks.
2. **Détail — trois compteurs pour la même chose** : la console dit « 455 vérifications lues · 101 exercices ✅ », le README « 206 vérifications ✅ ». Une phrase d'explication (« lues = tous les essais ; ✅ = essais justes ; exercices = cases cochées, toutes les sous-réponses justes ») dans le README ou un seul chiffre.
3. **Détail — `progression.svg` : la légende dit « ◆ checkpoint réussi » (losange plein) mais les six losanges dessinés sont creux et orange**, sans légende ; on croit d'abord avoir réussi les six checkpoints, alors que les badges disent « à venir ». Correction : légender aussi le losange creux (« checkpoint commencé »).
4. **Détail — « 1 modules copiés »** dans le bloc `mylearn` du README : accorder (« 1 module copié »).
5. **Bon — le tableau de bord coche les questions d'examen au bon grain** (CP1.6 reste vide tant que CP1.6 f est ❌) ; les badges verrouillés sont gris avec leur condition écrite ; le premier ✅ est bien attribué (« Ex CP1.rev1 »).

## Synthèse

| | Bloquant | Gênant | Détail |
|---|---|---|---|
| Navigation | 0 | 2 | 5 |
| CP1 | 0 | 2 | 7 |
| CP2 | 0 | 1 | 4 |
| CP3 | 0 | 2 | 3 |
| CP4 | 0 | 1 | 5 |
| CP5 | 0 | 0 | 6 |
| CP6 | 0 | 2 | 4 |
| Projet final | 0 | 4 | 2 |
| Suivi | 0 | 1 | 3 |

Aucun bloquant : toutes les révisions et tous les examens se font de bout en bout, chaque bonne réponse de ma main est acceptée (≈ 145 sous-réponses d'examen en partie B et 90 réponses chiffrées de révision, souvent par d'autres chemins que le corrigé ; mes deux erreurs involontaires, CP1.6 f et CP4.4 g, sont des arrondis), et les 12 erreurs volontaires de la révision reçoivent un message qui nomme l'erreur et la bonne section (11 sur 12 ; CP4.rev7 n'a qu'un message générique). Les quatre nouvelles questions (CP4.15, CP5.15, CP6.5, CP6.14) sont compréhensibles sans corrigé, crédibles en temps et en barème. Les priorités : (1) CP6, révision et README à aligner sur l'ordre 2026 ; (2) CP1.6 f, corrigé et vérificateur ; (3) le suivi des révisions promis mais absent ; (4) les variantes LLM/RAG et génératif du projet final à outiller (questions, PF.6, kit).
