# V6 — Apprenant simulé débutant, partie V (VL)

Copie de travail : `/tmp/claude-0/-home-claude/d0ad1154-96ff-53e5-aebd-0edf604016be/scratchpad/s80/V6/VL/COPIE` (tar sans `.git`, `mon_travail`, `__pycache__` ; `data/downloads` absent du dépôt). `start_chapter.py --init` OK.

Rapport écrit au fur et à mesure (chapitre après chapitre).

## Ch. 21 — Réseaux convolutifs

### Fiche (lue en débutant)

Les 6 ✋ (5 × 5 ; 9 positions ; 75 poids + 1 biais ; 16 448 ; 7 cases dont 2 et 4 ; score + 1) ont une réponse repliée juste et faisable avec ce qui précède. Tous les exemples chiffrés recalculés sont justes (corrélation (2, 2, 7) / convolution (4, 1, 5), r = 3, 7, 15, 3 216 paramètres, √(2/288) ≈ 0,083, facteur 6 entre le défaut PyTorch et He, 9 pour la transposée, 513 000 / 123 M pour les têtes). Les quatre GIF ont leur PNG jumeau, une légende « Regarde… » qui dit quoi suivre, et arrivent avant la formule (noyau qui glisse avant $y_{i,j}$, champ récepteur avant $r_\ell$, tampons avant les damiers).

### Notebook, flashcards, suivi (mesures)

- « Run all » sans rien remplir : **34,5 s**, aucune erreur, que des ⏳ (sauf 21.24, voir 21-8). Rempli (tout sauf 21.21) : **240 s**, dont 121 s pour le défi 21.32.
- Première victoire : 🎉 « Premier ✅ du ch. 21 ! » au 21.12 (première cellule à vérifier), mais selon la feuille de route l'apprenant n'y arrive qu'après §21.1 à §21.3.5 + 30 min de code, soit **≈ 1 h 15** après l'ouverture (voir 21-9).
- Mes 🔨 (écrits autrement que la réf. : boucles « tampon » pour `conv_transpose2d` et `conv2d_backward`, `einsum` par groupe) : cœur vert partout du premier coup ; robustesse 2 ❌ (biais 2-D non refusé, sortie vide de la transposée), messages clairs dès la 1ʳᵉ ligne (`conv2d must raise ValueError here: bias of shape (3, 1) instead of (3,)`). Le palier « robustesse facultative » est bien présenté (🔸, « facultative pour continuer »).
- 🔮 écrits avant : 21.13 a) A et b) False (faux sans le vouloir : l'herbe bat le ciel blanc) ; fausses exprès : 21.20e = 1024 → « Piste : ajoute un biais par filtre » ; 21.26b = « B » → « rapport des multiplications-additions : 3,915, soit C… deux fois plus grand dans CHAQUE direction » (excellent : valeur mesurée + piste) ; partie 0 21.3b = 100 → « c'est le chiffre annoncé, 100 : applique la formule ». 21.25 et 21.29 affichent bien la valeur mesurée dans le verdict.
- Widgets en repli statique : 🎛️ k/s/p/d = 4 scénarios lisibles (pixels focaux, croix rouges, formule recalculée dans le titre) ; 🎛️ « dessine ton filtre » = 3 noyaux (somme 1, 0, 9) sur photo et formes, très parlant.
- Flashcards (18) : actives (questions de recruteur, « Calcule : … », images) ; les 4 « Calcule » se font de tête (32 ; 4 640 ; 9 ; 32).
- Suivi : à la 2ᵉ ouverture, `wb.setup()` affiche « 📍 Dernière séance : … ch. 21 : 19/43 ✅ · Prochain : 21.Q1 … · Dernier ❌ : 21.3b → relis l'énoncé ». `tools/progress.py` : 18 cases cochées, `progression.svg` (10 h / 88 h partie V), 3 badges, README mis à jour. Tout fonctionne.

### Constats

1. **Gênant — la fiche reste un long texte.** 10 529 mots (≈ 84 min à 125 mots/min ; l'en-tête dit 1 h 10) ; sept encadrés 🕰️ de ≈ 100 mots chacun coupent le fil au milieu des sections. *Correction :* replier chaque 🕰️ du corps sous `<details><summary>🕰️ Mise à jour (2026) — <sujet> (≈ 1 min)</summary> … </details>` en gardant hors du repli une phrase « Aujourd'hui : … » (ex. §21.7 : « PyTorch range les images `(N, C, H, W)` ; `permute`, jamais `reshape`. »).
2. **Gênant — §21.7.2 (rétropropagation) sans exemple chiffré ni ✋**, et qui renvoie à la convolution transposée du §21.8, pas encore lue : c'est l'endroit où j'ai décroché. *Correction :* ajouter après la seconde puce : « > ✋ **Arrête-toi — trois positions** — $x = (1, 2, 3, 4)$, $w = (1, -1)$, gradient de sortie $g = (1, 0, 2)$. Que valent $\partial L/\partial w_0$, $\partial L/\partial w_1$ et $\partial L/\partial \mathbf{x}$ ? <details><summary>Réponse</summary> $\sum_i g_i x_i = 1 + 0 + 6 = 7$ ; $\sum_i g_i x_{i+1} = 2 + 0 + 8 = 10$ ; $\partial L/\partial \mathbf{x} = (1, -1, 2, -2)$ : chaque $g_i$ repose une copie de $w$ à sa place, la vue « tampon » que le §21.8 nommera convolution transposée.</details> »
3. **Détail — la dilatation est utilisée (essentiel n° 5, formule du §21.3.5) avant d'être définie** (piège du §21.8). *Correction :* §21.3.5, remplacer « (les poids du noyau espacés, §21.8 ; $d = 1$ sinon) » par « (on saute $d - 1$ pixels entre deux poids du noyau : un 3 × 3 de dilatation 2 couvre 5 × 5 pixels ; $d = 1$ sinon) ».
4. **Détail — légende de `anim_filtres_apprennent`** : « pendant les cent premières mises à jour » alors que l'animation va jusqu'à la mise à jour 564 (PNG jumeau). *Correction :* « Regarde les douze petits carrés : pendant la première centaine de mises à jour, le bruit s'organise en bords et en taches pendant que la loss chute ; ensuite, jusqu'à la 564ᵉ, plus rien ne bouge beaucoup. »
5. **Gênant (local seulement) — la « mise en bouche (2 minutes) » télécharge CIFAR-10 au premier lancement** : ici 12 min (le message annonce « ≈ 145 Mo depuis Hugging Face » puis la barre affiche 170 M à 270 ko/s, repli torchvision). *Correction (markdown de la mise en bouche) :* « Au tout premier lancement, cette cellule télécharge CIFAR-10 (≈ 150 Mo : quelques secondes sur Colab, jusqu'à dix minutes sur une connexion lente) ; lance-la, puis va lire l'essentiel de la fiche pendant le téléchargement. »
6. **Gênant — règle de coche incohérente dans le tableau de bord** : 21.13 (🔮, 2 prédictions sur 3 fausses) et 21.20 (🔮, 1 fausse) sont cochés, 21.26 (🔬, 1 prédiction fausse, tout le code ✅) ne l'est pas. *Correction :* dans `wb.progress`, compter un 🔮/🔬 « fait » dès que toutes ses prédictions sont enregistrées (justes ou fausses) et que ses vérifications de code sont ✅ — ou écrire la règle en tête du tableau : « un 🔬 n'est coché que si tes prédictions sont justes ».
7. **Détail — diagnostic du défi 21.32 générique** : « 77 % dans « 8 » (18 496 sur 24 170) … un pooling moyen global » alors que mon réseau en a déjà un, et « 8 » est l'indice du `Sequential`, illisible pour un débutant ; « tu frôles le budget de temps : … moins d'epochs » pour une boucle réglée sur 80 % du budget. *Correction :* nommer la couche par son type, comme le fait déjà le défi 24.31 (« 7 Linear ») : construire `params` avec `f"{name} {type(child).__name__}"` dans la cellule de 21.32 et ne proposer le pooling moyen global que si aucun `AdaptiveAvgPool2d` n'est présent ; pour le temps : « tu utilises 80 % du budget : c'est permis ; pour gagner en accuracy, une epoch de plus vaut moins qu'une batchnorm ou un planning du lr ».
8. **Détail — 21.24 affiche un ❌ rouge dans un « Run all » vierge** (« ❌ Ex 21.24 : point 1 : conv1 reçoit … »). *Correction :* tant que la classe n'a pas été modifiée (source identique à celle fournie), afficher « 🐛 Ex 21.24 : voici ce que voit le premier point en panne ; répare la classe, puis relance » au lieu de ❌.
9. **Gênant — première victoire tardive.** La feuille de route fait lire §21.1 à §21.3.5 (≈ 35 min) puis écrire 21.12 (30 min) avant tout ✅, alors que Q3 à Q5 se reportent dans la partie 0 en 2 minutes. *Correction (feuille de route, étape 3) :* « → quiz Q3 à Q5, **reportés tout de suite dans la partie 0 du notebook (ton premier ✅ en 2 minutes)** → papier ✏️ 21.2, 21.3, 21.5 → … ».
10. **Détail — repli statique de la 🎛️ k/s/p/d** : la question 1 b (« avec k = 5, quel padding garde 9 ? ») n'a aucun des quatre scénarios fixes. *Correction :* ajouter le scénario `k = 5, s = 1, p = 2, d = 1` (H_out = 9) aux scénarios statiques.
11. **Détail — partie 0 : 134 réponses à reporter**, annoncé honnêtement mais lourd. *Correction :* dans le titre, dire ce qui est indispensable : « … dont N pour le parcours rapide » (N calculé par `syllabus.py build` à partir des exercices du parcours R), pour qu'un apprenant pressé sache lesquelles sauter.

**Verdict ch. 21 :** oui, nettement plus fluide qu'un mur de texte : ✋ justes et bien placés, animations utiles et avant leurs formules, notebook qui répond juste et vite ; il reste un texte long et un trou au §21.7.2.

## Ch. 22 — Réseaux récurrents

### Fiche

Les 5 ✋ ont une réponse juste et faisable (6 fenêtres ; $h_2 \approx 0{,}707 > h_1 \approx 0{,}604$ ; (B) $8 \times 10^{-4}$ ; 3 puis rien du passé ; pas de fuite). Exemples recalculés justes : 1 440 / 4 320 / 5 760 paramètres, $c_t = 2{,}9$ et $h_t \approx 0{,}497$, $0{,}95^{50} \approx 0{,}077$, $\sigma(1) \approx 0{,}73$, 0,665 et 0,867 pour la température, ≈ 17 M pour le CNN-LSTM, 0,006 et 131 pour $0{,}95^{100}$ et $1{,}05^{100}$. GIF : la cellule scalaire (1, 1, −1 → −0,45 ; −1, 1, 1 → 0,69, justes), le gradient qui fond / explose / passe (placé avant la jacobienne, comme demandé), les portes du LSTM (2,5 → 0,75 → 1,47 → h = 0,45, justes) : les trois apprennent quelque chose et leurs légendes disent quoi suivre.

### Notebook, flashcards, suivi

- « Run all » vierge : **36,9 s**, sans erreur. Rempli (22.12 à 22.24, 22.28, 22.29 ; pas 22.18, 22.25 à 22.27) : **45,7 s**.
- Bandeau de reprise à l'ouverture : « 📍 Ch. 22 : 0/34 ✅ · dernière séance : … ch. 21 · Prochain : 22.Q1 » ; 🎉 « Premier ✅ du ch. 22 ! » au 22.12.
- Mes `sequences.py` / `rnn.py` (boucles explicites, sigmoïde par tanh) : **cœur 100 %** partout ; robustesse de `sequences.py` : **18 ❌** (voir 22-4).
- 🔮 écrits avant : 22.14 (a C ✅, b True ✅, c True ❌ « erreur de la variante 3 / constante : 0,878, soit faux ») ; 22.19 (a B ✅ « 22 pas », b True ❌ « log10 … −8,23 … la porte d'oubli vaut environ σ(0) = 0,5 ») ; 22.24 (B, C, C : trois ❌ — j'avais lu trop vite que c'est un modèle de paires de lettres, l'énoncé le dit — chacun avec la valeur mesurée et une piste) ; 22.28 (False, True : ✅ 48 % et 23 %). Fausse exprès : 22.22c = 15 360 → « Piste : les couches 2 et 3 lisent les deux sens de la couche du dessous : D = 2H » (précis).
- Défi 22.29 avec une méthode naïve (moyenne des 12 derniers mois) : « rapport 1,204 … ta phase la plus faible : montée (rapport 1,34) ; … donne au modèle la tendance sur un an · revois Ex 22.23, 22.21 », tableau par phase + persistance saisonnière (1,39). Utile, mais voir 22-5.
- Widgets en repli : 🎛️ gain de $W_{hh}$ / biais d'oubli et 🎛️ température / top-k rendus en grilles fixes lisibles.
- Flashcards (18) : actives ; les 4 « Calcule » se font de tête (90 ; 510 ; 2,5 ; 1/1024).

### Constats

1. **Gênant — fiche aussi longue que celle du ch. 21** (10 521 mots, 8 encadrés 🕰️, dont deux au §22.11 coup sur coup ; le second dit lui-même « Faut-il quand même l'apprendre ? Non, pas dans ce chapitre »). *Correction :* supprimer le 🕰️ « les modèles à espace d'états » du §22.11 (la puce SSM juste au-dessus dit déjà tout) et replier les autres 🕰️ comme proposé en 21-1.
2. **Détail — 19 ou 20 facteurs ?** Le texte dit « $1{,}2^{20} \approx 38$ », le GIF et son texte alternatif « 1,2 puissance 19 = 31,9 », « il monte à 32 ». Le débutant croit à une erreur. *Correction (§22.6, fin du paragraphe « Le gradient qui s'évanouit ») :* « À l'inverse, des facteurs d'environ 1,2 donnent, du pas 20 au pas 1 (19 facteurs), $1{,}2^{19} \approx 32$ : le gradient **explose** … ».
3. **Gênant — la jacobienne $\operatorname{diag}(1 - h_k^2)\,W_{hh}^\top$ tombe sans cas scalaire** : c'est là que j'ai décroché (matrices diagonales, valeurs singulières). *Correction :* juste après la formule de $J_k$, ajouter : « Avec une seule valeur d'état, $J_k = (1 - h_k^2)\,w_{hh}$ est un simple nombre : pour $w_{hh} = 0{,}8$ et $h_k \approx 0{,}5$, $J_k = 0{,}75 \times 0{,}8 = 0{,}6$ à chaque pas, et $0{,}6^{20} \approx 4 \times 10^{-5}$. »
4. **Gênant — la robustesse de `sequences.py` exige des refus que la docstring ne dit pas** : `True` ou `2.5` pour un entier, ids 2-D ou réels dans `decode`, mot vide `''` dans `build_vocab`, série 3-D. Les messages sont clairs (« make_windows must raise ValueError here: window = True: a bool is not an int »), mais un apprenant qui suit le contrat à la lettre récolte 18 ❌ sans pouvoir les prévoir. Les stubs étant figés, *correction dans le notebook*, sous le contrat de 22.12, 22.13 et 22.20 : « **Robustesse (facultative)** : là où un entier est attendu, refuse aussi un booléen (`True`) et un réel (`2.5`) par `ValueError` ; `decode` refuse des ids réels ou 2-D ; `build_vocab` refuse un mot vide `''` ; une série est 1-D ou 2-D. »
5. **Détail — diagnostic du défi 22.29 quand le rapport dépasse 1** : rien ne dit que la méthode fait **pire que recopier la dernière valeur** ; « revois Ex 22.23, 22.21 : la parade y est montrée » est vague (même formule qu'en 21.32). *Correction :* si le rapport public est > 1, ajouter en tête du bilan « · ta méthode fait pire que la persistance : pars d'elle (prévision = dernière valeur) et apprends seulement la **correction** à lui ajouter » ; remplacer « la parade y est montrée » par la parade précise (« 22.23 : un LSTM sur 60 mois bat la persistance de 23 % ; 22.21 : découpage chronologique, scaler ajusté sur le train »).
6. **Détail — ✋ du §22.4 et son GIF** : le ✋ (deux fois l'entrée 1) précède la formule vectorielle, mais le GIF scalaire vient après elle ; l'ordre « exemple → animation → formule » serait plus doux. *Correction :* déplacer l'image `anim_cellule_scalaire.gif` et sa légende juste après le ✋, avant « $$h_t = \tanh(…)$$ ».

**Verdict ch. 22 :** oui, plus fluide qu'un mur de texte : ✋ et animations bien choisis, 🔮 aux messages exemplaires (valeur mesurée + piste) ; la longueur et le passage matriciel du §22.6 restent les points durs.

## Ch. 23 — PyTorch (1) : le pipeline d'entraînement

### Fiche

9 922 mots. Les 6 ✋ ont une réponse juste (9 ; 15 050 et 0 ; ln 5 ≈ 1,61 ; 391 et 390 ; faux ; 0,405). L'annexe `annexes/keras_vers_pytorch.md` (1 630 mots, des tableaux « Keras 2 → PyTorch → Keras 3 » avec le § de la fiche) est bien faite et bien renvoyée (§23.3.3). GIF `anim_fit_boucle` : la pastille qui fait le tour passe avant → loss → passe arrière → mise à jour, puis la validation « sous cadenas », et l'historique gagne un point : c'est la meilleure figure de la partie pour un débutant.

### Notebook, flashcards, suivi

- Bandeau : « 📍 Ch. 23 : 0/32 ✅ · dernière séance : … ch. 22 · Prochain : 23.Q1 ». Notebook très rapide : rempli partiellement (23.14, 23.17, 23.18, 23.21, 23.27, 23.30a) **23,4 s**.
- 🔮 23.14 (B, False, True, False) : a) ❌ « accuracy mesurée avec les pixels bruts : 78 %, soit C » — la ligne `uint8 sans conversion : RuntimeError - mat1 and mat2 must have the same dtype, but got Byte and Float` montre très bien la « vraie » erreur à côté de l'entraînement lent. 🔮 23.21 (B, True, True, True) : a) ❌ « 56 %, soit C … chaque pixel tombe sur des poids appris pour une autre position » (excellente piste), d) ❌ (miroir 64 %).
- Fausse exprès : 23.30a = 64 → « 64 est la taille la plus courante dans les exemples, pas la valeur par défaut : lis la signature en tête de la page ». 🐛 23.17 et 📦 23.18 (`fit`) : ✅ du premier coup, diagnostics par points lisibles.
- Flashcards (18) : actives ; « Calcule » : 16 448, 235, 8 de tête ; « ln 4 ≈ 1,39 » ne se fait pas de tête sans connaître ln 2 (23-5).

### Constats

1. **Détail — numérotation qui saute** : « 23.1 · Pourquoi ce chapitre ? » est suivi de « 23.1.3 · Les avertissements de Python » (ni 23.1.1 ni 23.1.2), ce qui fait croire à des sections manquantes. *Correction :* renuméroter en 23.1.1 (ou dire dans l'annexe « Si tu lis Glassner » que 23.1.1 et 23.1.2, propres à Keras, ne sont pas reprises) et ajouter sous le titre : « *(les §23.1.1 et 23.1.2 du livre, sur l'installation de Keras, sont dans l'annexe `keras_vers_pytorch.md`)* ».
2. **Détail — un ✋ dont la réponse est répétée juste après** : le ✋ « un mode n'est pas un interrupteur de gradient » (§23.7) est immédiatement suivi du ⚠️ « `model.eval()` ne coupe pas les gradients », qui redit la même chose. *Correction :* supprimer la première phrase du ⚠️ et le commencer par « Oublier `model.eval()` fausse les prédictions d'un modèle qui a du dropout ou de la batchnorm ; oublier `torch.inference_mode()` gaspille … ».
3. **Détail — `optimizer.zero_grad()` absent du GIF de la boucle** alors qu'il est dans le code juste au-dessus (et que l'oublier est le bug classique). *Correction :* dans `figures_ch23` (animation `anim_fit_boucle`), ajouter dans la case « passe arrière » une 2ᵉ ligne `zero_grad() puis backward()`, et dans la légende : « … les poids ne changent qu'à la mise à jour, et les gradients sont remis à zéro avant chaque passe arrière ».
4. **Détail — le 🐛 23.17 affiche le long message de PyTorch** « Weights only load failed. This file can still be loaded, to do so you have two options, do those steps only if you t… » : un débutant y lit un mode d'emploi pour charger le fichier piégé. *Correction :* dans la cellule de vérification, n'afficher que le type de l'erreur : `print(f"   chargement refusé : {type(exc).__name__} (le fichier contient du code : c'est ce qu'on voulait)")`.
5. **Détail — carte « Calcule » qui demande ln 4** (« \(\ln 4 \approx 1{,}39\) ») : pas de tête au niveau lycée. *Correction :* recto « Calcule : la loss du premier mini-batch d'un classifieur à 4 classes équilibrées, qui n'a rien appris ? (ln 2 ≈ 0,69) » ; verso « \(\ln 4 = 2 \ln 2 \approx 1{,}39\) … ».
6. **Gênant — la fiche reste longue** (≈ 9 900 mots ; §23.5 à §23.10 : 25 sous-sections ⏩ d'affilée, sans figure entre §23.6 et §23.7). C'est le chapitre où le notebook fait le mieux le travail ; la fiche gagnerait à renvoyer plus tôt vers lui. *Correction :* replier les encadrés 🕰️ comme en 21-1, et, en tête du §23.5, ajouter « Ce § et les suivants se lisent mieux le notebook ouvert : chaque sous-section correspond à un exercice de la partie A ou B (tableau de correspondance en tête de fiche). »

**Verdict ch. 23 :** oui : le plus fluide des quatre, grâce au GIF de la boucle, aux ✋ concrets et à un notebook rapide aux messages ciblés.

## Ch. 24 — PyTorch (2) : améliorer, valider, CNN, LSTM

### Fiche

**12 689 mots : la plus longue des quatre** (l'en-tête annonce pourtant la même lecture, ≈ 1 h 10, que les autres ; à 125 mots/min c'est ≈ 1 h 40). Les 6 ✋ sont justes (469 et ÷ 4 ; 136 ; 4 640 ; le miroir ; `(16, 10, 8)` et `(3, 16, 8)` ; ≈ 1 et ≈ 0). GIF `anim_residuel` (0,72²⁰ ≈ 1,4 × 10⁻³ contre 0,76 avec ponts) et `anim_sorties_lstm` (output se remplit, h_n à la fin, tout double en bidirectionnel) : utiles, légendes « Regarde / Suis » ; la figure fixe en double de la seconde est bien repliée.

### Notebook, flashcards, suivi

- Bandeau : « 📍 Ch. 24 : 0/30 ✅ · … ch. 23 · Prochain : 24.Q1 ». Rempli partiellement (24.12, 24.22, 24.31 deux fois) : **85 s** (24.22 : 51 s).
- 🔮 24.12 (B, False, False, True) : 4 ✅, chaque verdict avec sa mesure (« loss finale de B / son minimum : 1,133 »). 🔮 24.22 : a) fausse exprès (True) → « baisse mesurée : −0,05 %, soit faux … compare la ligne « miroir gauche-droite » à « aucune » » ; e) faux sans le vouloir (rotation 90° pire que le retournement).
- **Défi 24.31, modèle volontairement trop gros** (545 098 paramètres) : « ❌ nombre de paramètres … 96 % dans « 7 Linear » (524 416 sur 545 098) … un pooling moyen global à la place d'une grosse couche dense · des largeurs 16, 32, 64 » : diagnostic exact et actionnable. **Puis petit modèle naïf** (5 418 paramètres, 1 epoch) : « 💡 Deux ❌ de suite : ouvre l'indice 1 » (très bien), « train / validation : 22,66 % / 22,48 % : il n'apprend pas assez ; plus d'epochs… », **mais aussi** « 86 % dans « 3 Conv2d » … une couche plus étroite, un pooling moyen global » (voir 24-2).
- Widgets en repli : 🎛️ bruit du gradient selon B, 🎛️ augmentations à cocher, 🎛️ (ch. 23) patience : grilles fixes lisibles.
- Flashcards (18) : actives, « Calcule » de tête (469 ; 4 ; 61 ; 1 168).

### Constats

1. **Gênant — fiche la plus longue de la partie, temps annoncé sous-estimé.** 12 689 mots pour « ≈ 1 h 10 » (comme les fiches de 9 900 mots). *Correction :* relancer `syllabus.py build` et reporter le temps réel (≈ 1 h 40) dans l'en-tête et la feuille de route ; et replier les sections non ⏩ qui ne servent qu'en lecture (§24.4.7 « Des données synthétiques », §24.5.9 « Les RNN stateful », §24.5.11 « Générer du texte », §24.7 « Précision mixte et compilation ») sous `<details><summary>§24.x · … (facultatif, ≈ N min)</summary>`, avec une phrase-clé hors repli.
2. **Gênant — bilan du défi 24.31 contradictoire quand le modèle sous-apprend** : il dit « il n'apprend pas assez » puis « 86 % dans « 3 Conv2d » : c'est là qu'il faut regarder (une couche plus étroite, un pooling moyen global) » à un réseau de 5 418 paramètres qui a déjà un pooling moyen global. *Correction (`challenge_report` de `wb.nbtools`) :* n'afficher la ligne « paramètres : … une couche plus étroite » que si le nombre de paramètres dépasse ≈ 80 % du plafond ou si le diagnostic est « overfit » ; ne proposer le pooling moyen global que si aucun `AdaptiveAvgPool2d` n'est présent. Test associé dans `tests/infra/test_wb_nbtools.py`.
3. **Détail — numérotation qui saute** : §24.5.3 puis §24.5.6 (pas de 24.5.4 ni 24.5.5), comme 23.1 → 23.1.3. *Correction :* une note sous le titre « *(les §24.5.4 et 24.5.5 du livre, propres à Keras, sont résumés dans l'annexe « Si tu lis Glassner »)* », ou renuméroter.
4. **Détail — GIF `anim_residuel`** : on lit « avec raccourcis, chaque facteur vaut 1 + ∂F/∂x, proche de 1 » et l'image montre un gradient qui baisse encore un peu (0,76) ; le débutant se demande pourquoi 1 + quelque chose est plus petit que 1. *Correction (texte du §24.6.2) :* « … chaque facteur vaut $1 + \partial F/\partial x$ ; si $\partial F/\partial x$ est petit (positif ou négatif, ici ≈ −0,014), le facteur reste proche de 1 et le produit de vingt facteurs, $0{,}986^{20} \approx 0{,}76$, ne fond pas. »
5. **Détail — 🐛 24.19 et 🐛 21.24 affichent ❌ dans un « Run all » vierge** (même remarque qu'en 21-8). *Correction :* la même (« 🐛 voici le premier point en panne ; répare, puis relance »).

**Verdict ch. 24 :** plutôt oui pour le notebook (🔮 et défi bien instrumentés), à moitié pour la fiche, qui reste le plus long texte de la partie.

## Checkpoint 5 — examen, synthèse, MP5

### Ce que j'ai fait

- **Examen** (notebook) : CP5.5 `rnn_forward` et CP5.6 `fit_early_stopping` écrits « de mémoire », partie B avec `EXAM_OVER = True`, feuille CP5.1 et CP5.2 reportée (CP5.2f = 15 faux exprès). Notebook complet en **20,8 s**. Vérifications de CP5.6 remarquables (arrêt après 1 + patience avec `lr = 0`, fichier `path` = meilleure epoch, poids rechargés, 2 epochs avec `max_epochs = 2`). CP5.2f → « Piste : un pooling 2 × 2 agrandit aussi le champ, de (2 − 1) × l'écart courant » : exactement mon oubli.
- **Synthèse** : les 22 formules relues ; justes (taille de sortie, transposée avec $p_{out}$, $6PN$, $n - w - h + 1$ fenêtres…), une ambiguïté de notation (CP5-2).
- **MP5** : « Run all » du kit vierge en **7,8 s**, que des ⏳ ; `test_cifarkit.py` affiche « ⏳ pas encore écrit : channel_stats ». Je n'ai pas codé `cifarkit` (30 `NotImplementedError`) faute de temps.
- **Suivi final** : `progress.py` → 37 exercices ✅, `progression.svg` 21 h / 812 h, 4/12 badges (dont « 100 ✅ »), section CP5 du tableau cochée pour CP5.1.

### Constats

1. **Détail — « 🎉 Premier ✅ du ch. CP5 ! »** : un checkpoint n'est pas un chapitre. *Correction (`wb.progress`) :* « 🎉 Premier ✅ du checkpoint 5 ! » quand l'identifiant commence par `CP`.
2. **Détail — synthèse, lettre D à deux sens dans deux lignes voisines** : n° 13 « $G\,(H\,D + H^2 + 2H)$ » (D = features) et n° 14 « `output` : `(N, T, D·H)` … `(D·L, N, H)` » (D = nombre de sens). *Correction :* n° 14 « `output` : `(N, T, S·H)` avec `batch_first=True` ; `h_n`, `c_n` : `(S·L, N, H)`, S = 2 en bidirectionnel, 1 sinon » ; et au n° 13, ajouter « (pour les couches au-dessus de la première, $D = S\,H$) ».
3. **Gênant — MP5, message d'attente trompeur** : à l'étape 2, « ⏳ il manque X_train, base_mlp, base_cnn : exécute d'abord les cellules des étapes précédentes, vérifications comprises » alors que je les avais exécutées : c'est MP5.1 (`stratified_split`…) qui n'est pas écrite. *Correction :* quand les cellules précédentes ont tourné mais ont affiché ⏳, dire « ⏳ l'étape 2 attend l'étape 1 : écris d'abord les fonctions de `cifarkit` marquées ⏳ plus haut (`stratified_split`, …), puis relance l'étape 1 ».
4. **Détail — taille du téléchargement annoncée** : le README de MP5 et la mise en bouche du ch. 21 annoncent « environ 145 Mo depuis le Hugging Face Hub » ; ici le repli torchvision a téléchargé 170 Mo en 12 min (voir 21-5). *Correction :* « environ 150 Mo (Hugging Face, sinon le serveur de Toronto, plus lent) ».
5. **Détail (positif) — l'examen est bien instrumenté** : les deux questions de code se vérifient contre `nn.RNN` et par des cas limites, la feuille se reporte en 2 minutes ; rien à corriger, sinon que l'énoncé de CP5.6 tient en un paragraphe très dense. *Correction (facultative) :* mettre la 3ᵉ puce du contrat de CP5.6 en deux puces (« sauvegarde si strictement meilleur » / « arrêt après `patience` epochs de suite sans progrès »).

**Verdict CP5 :** oui : examen et kit MP5 se prennent en main sans friction ; la synthèse est dense mais c'est son rôle.

## Note de méthode (pour l'orchestrateur)

Sous `prlimit --as=2500000000`, les notebooks échouent (`MemoryError: Unable to allocate 179 MiB`) : la limite porte sur l'espace d'adressage, que torch et les arènes de glibc gonflent. Avec `MALLOC_ARENA_MAX=1` en plus (même commande), tous les notebooks de la partie V ont tourné sous la limite. `run_all_notebooks.py` refuse `mon_travail/` : pour exécuter « comme dans Jupyter » (cwd = dossier du notebook, journal de suivi actif), j'ai utilisé un petit lanceur nbclient dans mon scratchpad.

## Résumé (10 lignes)

1. Les quatre chapitres sont nettement plus fluides qu'un mur de texte : 23 ✋ tous justes, GIF utiles placés avant leurs formules, légendes « Regarde… ».
2. Mais les fiches restent longues (9 900 à 12 700 mots ; le ch. 24 annonce 1 h 10 pour ≈ 1 h 40 de lecture) : replier les 26 encadrés 🕰️ du corps est le gain le plus simple.
3. Deux trous pour un débutant : la rétropropagation d'une convolution (§21.7.2) et la jacobienne du §22.6, sans exemple chiffré (✋ et cas scalaire proposés).
4. Notebooks rapides : « Run all » vierge 35-37 s, remplis 23-240 s ; 🎉 premier ✅ dès le premier exercice, mais ≈ 1 h 15 après l'ouverture au ch. 21 (reporter Q3-Q5 tout de suite).
5. Les messages des 🔮 sont excellents (valeur mesurée + piste) ; mes 18 réponses fausses (7 exprès, 11 sans le vouloir) ont toutes reçu une piste juste.
6. Défis : 24.31 trop gros → diagnostic exact (« 96 % dans 7 Linear ») ; petit modèle naïf → conseil contradictoire « couche plus étroite » (24-2) ; 22.29 naïf → bilan utile, à compléter quand le rapport dépasse 1.
7. La robustesse de `sequences.py` exige des refus non écrits dans la docstring (18 ❌ pour un code conforme) : l'annoncer dans le notebook.
8. Widgets en repli statique : lisibles et utiles partout ; un scénario manque pour une question (21-10).
9. Flashcards actives ; les « Calcule » se font de tête, sauf ln 4 (23-5).
10. Suivi : bandeau de reprise, tableau coché, SVG et badges fonctionnent ; règle de coche des 🔮/🔬 incohérente (21-6).
