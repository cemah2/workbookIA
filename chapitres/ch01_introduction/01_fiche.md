# 1 · Introduction au machine learning et au deep learning — fiche de cours

> Ce chapitre est une **carte** : le vocabulaire et les grandes familles du machine learning, que les chapitres suivants détaillent un par un. Il y a peu de maths, mais beaucoup de mots nouveaux : ce sont eux qu'il faut maîtriser. Chaque mot est défini à sa première apparition, les exemples sont ceux des **données du workbook** (les quatre fils rouges), et la fiche se suffit à elle-même : tu n'as besoin d'aucun autre texte pour la lire.

| | |
|---|---|
| **Livre** | vol. 1, ch. 1 « An Introduction to Machine Learning and Deep Learning », p. 1-45 (§1.1 à §1.8) ; lecture facultative, voir l'annexe 📖 en fin de fiche |
| **Temps total estimé** | ≈ 14 h : lecture ≈ 3,8 h (la fiche ≈ 1 h, ses ✋ et ses mini-exemples sur papier, le chapitre d'origine si tu l'as), exercices ≈ 9,5 h, 20 flashcards ≈ 0,7 h |
| **Prérequis** | 0A (Python, pandas, NumPy, matplotlib) et 0B (vecteurs et distances, droites, moyenne mobile, loss) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | aucun module : c'est un chapitre de découverte. Ton premier code d'apprentissage (1.16) s'écrit directement dans le notebook. |

## Feuille de route

**Objectif en une phrase :** à la fin du chapitre, tu as entraîné ta première droite à la main, vu un modèle apprendre ses règles tout seul, et tu sais pourquoi un score mesuré sur les exemples appris ne vaut rien. **Temps :** ≈ 14 h, soit 5 ou 6 séances de 2 h 30 ; en parcours rapide, ≈ 5 h.

1. ☐ **Lis** §1.1 et §1.2 (30 min), en répondant aux ✋ sur papier ; **quiz** Q1 à Q6, **rappels** R1 à R3.
2. ☐ **Notebook**, partie A (1.9 à 1.13, 70 min) : tu ouvres les quatre fils rouges. Premier ✅ en dix minutes.
3. ☐ **Notebook**, partie B (1.14 à 1.20, 2 h 30) : ton premier modèle qui apprend ; **papier** 1.1 et 1.2 en parallèle, vérifiés dans la partie 0 du notebook.
4. ☐ **Lis** §1.3 à §1.8 et le panorama (30 min) ; **quiz** Q7 à Q11 ; **papier** 1.3 et 1.4.
5. ☐ **Notebook**, parties C et D (1.21 à 1.25, 2 h 30), puis la **réflexion** (1.5 à 1.8).
6. ☐ **Entretien** E1 à E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au chapitre suivant).

<details><summary>Lire les formules de la fiche</summary>

Comme dans tout le workbook : $x$ en italique est un nombre, $\mathbf{x}$ en gras un vecteur, $\hat{y}$ (« y chapeau ») une prédiction, $y$ la vraie valeur, $L$ la loss et $\eta$ (« êta ») le learning rate (BIBLE §6).

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **expliquer** la différence entre un programme à règles écrites (système expert) et un modèle appris à partir d'exemples ;
- **employer** correctement le vocabulaire de base : échantillon, feature, label, paramètre, hyperparamètre, loss, learning rate, généralisation ;
- **classer** une tâche en classification, régression, clustering, débruitage, réduction de dimension, génération ou renforcement ;
- **charger et décrire** les quatre fils rouges du workbook, et dire quel type de problème chacun illustre ;
- **coder** une boucle d'entraînement minimale et **observer** l'effet du learning rate ;
- **diagnostiquer** une évaluation faussée (mémorisation, jeu de test vu pendant l'entraînement, fuite de données) ;
- **situer** les LLM, les modèles de diffusion et les modèles de fondation sur la carte du machine learning.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP1.1 : tu découpes Holmes et Verne en entraînement, validation et test avant de toucher au modèle, exactement le réflexe de §1.2.3 ; MP1.7 : la data card que tu lis en 1.13, tu l'écriras.
> - **Entretien :** « expliquez-moi le machine learning à quelqu'un qui n'y connaît rien » (💼 1.E1), « pourquoi un jeu de test à part ? » (1.E2), « c'est quoi, un LLM ? » (1.E4).
> - **Métier :** la première chose qu'un lead data vérifie sur un score annoncé : sur quelles données il a été mesuré (1.20).
> - **Ce que tu sauras montrer :** une boucle d'entraînement écrite à la main (1.16), et des règles maison qui battent celles d'un expert sur des manchots jamais vus (1.25).
> - **Si tu n'as que 20 minutes ce soir :** 📦 1.9, 🔮 1.14, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Le **machine learning** (*apprentissage automatique*) regroupe les méthodes qui tirent automatiquement une information utile des données : au lieu d'écrire les règles, on les fait **apprendre à partir d'exemples**.
2. Un **système expert** applique des règles écrites à la main ; il cale dès que les cas particuliers se multiplient.
3. Un **dataset** (*jeu de données*) est un tableau : une ligne par **échantillon**, une colonne par **feature** ; en apprentissage supervisé, chaque échantillon a aussi un **label**, la réponse attendue.
4. **Entraîner**, c'est répéter : prédire, mesurer l'erreur (la **loss**), corriger un peu les **paramètres** ; la taille des corrections est le **learning rate**.
5. Le but n'est pas de réussir sur les exemples vus (on peut les apprendre par cœur) mais de **généraliser** : on le mesure sur un **jeu de test** mis de côté, qui ne sert jamais à apprendre.
6. Un **modèle** = une structure + des paramètres appris ; sa **capacité** dit ce qu'il peut représenter ; les **hyperparamètres** (learning rate, taille…) sont choisis par nous.
7. **Supervisé** : **classification** (choisir une catégorie dans une liste connue) ou **régression** (prédire une quantité).
8. **Non supervisé** (sans labels) : **regrouper** (clustering), **débruiter**, **réduire** le nombre de features.
9. Les **générateurs** fabriquent de nouvelles données qui ressemblent aux exemples ; en **renforcement**, un agent apprend par essais et récompenses.
10. Le **deep learning** empile des couches de neurones artificiels qui apprennent leurs propres features ; les LLM et les modèles de diffusion d'aujourd'hui en sont les héritiers.

![Schéma : Panorama 2026 : où en est l'IA ? (carte Mermaid rendue en image)](figures/mermaid_panorama_2026_ou_en_est_l_ia.png)

*À regarder : la carte du chapitre. Quatre familles selon ce que reçoit l'algorithme (des labels, rien, une réponse fournie par les données elles-mêmes, des récompenses) ; le deep learning n'est pas une cinquième famille mais une manière de construire les modèles de chacune. Reviens-y à chaque section.*

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

![Schéma : L'essentiel en 10 lignes (carte Mermaid rendue en image)](figures/mermaid_l_essentiel_en_10_lignes.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart TD
    ML["machine learning : apprendre à partir d'exemples"]
    ML --> SUP["supervisé (labels)"]
    ML --> UNS["non supervisé (pas de labels)"]
    ML --> SSL["auto-supervisé (les données fournissent la réponse)"]
    ML --> RL["renforcement (récompenses)"]
    SUP --> CLF["classification : une classe"]
    SUP --> REG["régression : une quantité"]
    UNS --> CLU["clustering"]
    UNS --> DEN["débruitage"]
    UNS --> DIM["réduction de dimension"]
    SSL --> GEN["générateurs : LLM, diffusion"]
    DL["deep learning : une manière de construire les modèles, en couches"] -.-> SUP
    DL -.-> UNS
    DL -.-> SSL
    DL -.-> RL
```

</details>

</details>

## 1.1 · Le machine learning : extraire du sens des données ⏩

### 1.1.1 · Des données au sens ⏩

Le **machine learning** (ML) part de **données** de toutes sortes pour répondre à une question précise : quel chiffre est écrit sur cette image ? de quelle espèce est ce manchot ? La réponse cherchée, c'est l'**information utile**. Trois exemples de ta vie courante :
- ta messagerie range les spams toute seule ;
- ton application photos regroupe les visages de tes proches ;
- ton téléphone transforme ta voix en texte.

Tous portent sur des volumes qu'aucune équipe humaine ne pourrait traiter à la main. Les quatre fils rouges du workbook sont de cette nature (voir « Les quatre fils rouges », plus bas) : des chiffres manuscrits (MNIST), des mesures d'animaux (Penguins), des textes (Holmes et Verne), une série de mesures dans le temps (les taches solaires).

Le **deep learning** (*apprentissage profond*) n'est pas un algorithme de plus : c'est une **manière** de construire des modèles de ML, en empilant des couches de calcul (§1.7).

### 1.1.2 · Les systèmes experts et leurs limites ⏩

Avant le ML, l'idée naturelle était d'interroger des spécialistes, puis de **traduire leur savoir en règles** dans un programme : c'est un **système expert** (*expert system*). Choisir à la main les indices qu'un programme doit surveiller s'appelle le **feature engineering** (*ingénierie des features*). Essaie d'écrire les règles qui reconnaissent un 7 manuscrit : « un trait horizontal en haut, un trait oblique qui descend » ; le premier 7 barré à la française, avec sa petite barre au milieu, les met en échec, et il faut une règle de plus.

**Exemple.** Une biologiste résume les manchots en trois règles : « plus de 4 700 g : Gentoo ; sinon, bec de plus de 45 mm : Chinstrap ; sinon : Adélie ». Ses règles sont raisonnables… et pourtant elles se trompent sur des manchots bien réels, que tu identifieras en 1.15. Pour les rattraper, il faudrait une règle de plus, puis une autre pour l'exception suivante, sans fin.

Pourquoi cette approche a calé :
- il manque toujours un cas ;
- une partie du savoir-faire ne se formule pas (comment reconnais-tu le visage d'un ami ?) ;
- les règles ajoutées finissent par se contredire.

Le ML inverse la démarche : on fournit des **exemples avec leur bonne réponse**, et l'algorithme trouve lui-même les régularités. Un **arbre de décision** (un modèle qui pose une suite de questions du type « bec ≤ 40 mm ? », ch. 13) construit ainsi ses règles à partir des manchots, sans qu'on lui en écrive une seule (1.18). En échange, le ML a besoin de **beaucoup d'exemples étiquetés**, et les étiqueter a un coût : tu l'estimeras pour MNIST en 1.5.

## 1.2 · Apprendre à partir d'exemples étiquetés ⏩

Pour faire passer une droite au plus près de points, on a deux moyens : une **formule**, qui donne la réponse en une fois (1.R3, 1.2, ch. 9), ou des **retouches** successives, en partant d'une droite quelconque (1.16). Pour un réseau de millions de paramètres, aucune formule n'existe : il ne reste que les retouches, et c'est la voie du deep learning.

### 1.2.1 · Une stratégie d'apprentissage étrange ⏩

Imagine une école où l'on récite toujours les mêmes faits, avec deux tests par semaine : l'un sur ces faits, l'autre sur des questions nouvelles. Ce qu'il faut en retenir tient en une ligne : **se souvenir** (réussir le premier test) ne prouve rien ; ce qui compte, c'est **généraliser** (réussir le second). Pour un programme, repasser sur les mêmes exemples n'a rien d'absurde : chaque passage, ou **epoch** (voir plus bas, en 1.2.3), sert à ajuster un peu ses réglages.

### 1.2.2 · La version pour ordinateur : échantillons, features, labels ⏩

**Le vocabulaire.** Un **dataset** étiqueté est un tableau :
- chaque ligne est un **échantillon** (*sample*) : une observation (un manchot, une image, un jour) ;
- chaque colonne qui le décrit est une **feature** (*caractéristique*), en général un nombre ;
- la colonne à prédire est le **label** (*étiquette*), fourni au départ par un humain ou par la mesure réelle.

| | bill_length_mm | bill_depth_mm | flipper_length_mm | body_mass_g | **species** (label) |
|---|---|---|---|---|---|
| manchot A | 39,5 | 17,4 | 186 | 3 800 | Adelie |
| manchot B | 40,3 | 18,0 | 195 | 3 250 | Adelie |
| … | … | … | … | … | … |

Sans son label, chaque ligne est un **vecteur** de features (0B) : le manchot A est le vecteur $(39{,}5 ;\ 17{,}4 ;\ 186 ;\ 3\,800)$. Ce qui est feature ou label dépend de la question posée : pour prédire le sexe d'un manchot, c'est la colonne `sex` qui devient le label, et l'espèce une feature parmi d'autres.

![Les manchots d'entraînement du notebook : deux features et le label](figures/manchots_features_label.png)

*À regarder : chaque point est une ligne du tableau ; les deux axes sont deux features, la couleur est le label. Apprendre, ce sera tracer des frontières entre les couleurs.*

**Une étape d'entraînement.** Le modèle reçoit les features d'un échantillon et **prédit** un label $\hat{y}$ ; on **compare** avec le vrai label $y$ ; on **corrige** ses réglages internes, ses **paramètres**, pour qu'il se trompe moins la prochaine fois. On résume l'écart entre $\hat{y}$ et $y$ par un seul nombre, la **loss** (*perte*, 0B ; on trouve aussi **erreur** ou **coût**) : 0 quand $\hat{y} = y$, et d'autant plus grand que $\hat{y}$ s'éloigne de $y$. **Entraîner** (*train*) le modèle, c'est répéter ces étapes sur tous les échantillons du **jeu d'entraînement** (*training set*).

![Une droite part à plat au milieu d'un nuage de points ; échantillon après échantillon, l'erreur verticale se dessine en rouge et la droite pivote un peu vers le point ; après 20 epochs elle traverse le nuage et la loss est tombée de 4,4 à 0,09](figures/anim_predire_corriger.gif)

*Regarde le trait rouge : c'est l'erreur sur un seul échantillon, et chaque correction ne fait pivoter la droite que d'un peu dans sa direction ; c'est la répétition, 24 corrections par epoch pendant 20 epochs, qui finit par poser la droite sur le nuage. — [version fixe](figures/anim_predire_corriger.png)*

![Schéma : La version pour ordinateur : échantillons, features, labels (carte Mermaid rendue en image)](figures/mermaid_la_version_pour_ordinateur_echantillons.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart LR
    X["features de l'échantillon"] --> M["modèle (paramètres)"]
    M --> P["prédiction ŷ"]
    P --> C{"comparer avec le label y"}
    C -- "erreur (loss)" --> U["corriger les paramètres<br/>d'un pas de taille η"]
    U --> M
```

</details>

**Le learning rate.** De combien corriger ? Cette taille de pas s'appelle le **learning rate** (*taux d'apprentissage*), noté $\eta$ (0B). Pense au réglage d'une douche :
- tourner le robinet d'un cran à la fois est sûr, mais on grelotte longtemps ;
- le tourner d'un grand coup fait passer du glacé au brûlant, puis l'inverse, sans jamais se stabiliser.

Aucune valeur ne convient à tous les problèmes : on en essaie plusieurs et on compare les courbes de loss (1.17) ; le ch. 19 montre comment faire varier $\eta$ pendant l'entraînement.

> ✋ **Arrête-toi — une étape de correction** — Le modèle est la droite $\hat{y} = w\,x + b$, avec $w = 1$ et $b = 0$ ; l'échantillon est $x = 2$, $y = 5$. Il prédit $\hat{y} = 2$, donc l'erreur $y - \hat{y}$ vaut 3. Avec la règle « $w \leftarrow w + \eta\,(y - \hat{y})\,x$ et $b \leftarrow b + \eta\,(y - \hat{y})$ » et $\eta = 0{,}1$ : que valent $w$ et $b$ après la correction, et que prédit la droite corrigée pour ce même $x$ ? Et avec $\eta = 0{,}5$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $w = 1 + 0{,}1 \times 3 \times 2 = 1{,}6$ et $b = 0 + 0{,}1 \times 3 = 0{,}3$ : la droite corrigée prédit $1{,}6 \times 2 + 0{,}3 = 3{,}5$, plus proche de 5 sans l'atteindre. Avec $\eta = 0{,}5$ : $w = 4$, $b = 1{,}5$, prédiction $9{,}5$ : on a sauté bien au-delà de la cible, c'est le pas trop grand.
>
> </details>

**La règle de correction.** C'est celle du notebook (1.16), justifiée aux ch. 5 et 19 :

$$w \leftarrow w + \eta\,(y - \hat{y})\,x \qquad b \leftarrow b + \eta\,(y - \hat{y})$$

Quand la prédiction est juste, l'erreur vaut 0 et la correction aussi ; plus l'erreur est grande, plus on corrige ; et le signe de l'erreur dit dans quel sens.

**Mémoriser ou généraliser.** Une fois en service, un modèle ne voit que des cas **nouveaux** ; réussir sur eux, c'est **généraliser**. Que vaut alors un programme qui apprend ses exemples par cœur ? Tu prévois son score en 1.14, avant de le mesurer.

### 1.2.3 · Généraliser : le jeu de test ⏩

Dès le départ, on **met de côté** une partie des échantillons étiquetés : le **jeu de test** (*test set*). Le modèle ne le voit jamais pendant l'entraînement. À la fin, on lui fait prédire les labels du jeu de test et on compare avec les vrais : c'est la mesure de la généralisation. Pendant cette évaluation, **rien n'est appris** : les paramètres ne bougent pas.

![Trois boîtes, entraînement, validation et test, découpées une fois dans les données étiquetées ; l'entraînement apprend les paramètres, la validation règle les hyperparamètres, le test juge une seule fois ; une croix rouge barre la flèche du test vers le réglage](figures/train_val_test.png)

*À regarder : la croix rouge. Le jeu de validation existe pour que le test n'ait jamais à servir deux fois.*

> ✋ **Arrête-toi — l'accuracy** — Sur 50 photos de test, un classifieur en reconnaît 47. Quelle est son accuracy, et son taux d'erreur ? Et si ces 50 photos avaient servi à l'entraîner, que vaudrait ce chiffre ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Accuracy $= 47/50 = 0{,}94$, soit 94 % ; taux d'erreur $= 1 - 0{,}94 = 6$ %. Mesuré sur des photos déjà apprises, ce 94 % ne dirait rien de la généralisation : il pourrait venir de la mémoire pure.
>
> </details>

Pour un **classifieur** (*classifier*), un modèle qui range chaque échantillon dans une **classe** (*catégorie*) parmi une liste, la mesure la plus simple est l'**accuracy** (*taux de bonnes réponses* ; le mot reste en anglais, BIBLE §5) :

$$\text{accuracy} = \frac{\text{nombre de prédictions correctes}}{\text{nombre total d'échantillons}} \qquad \text{taux d'erreur} = 1 - \text{accuracy}$$

L'entraînement, lui, repasse de nombreuses fois sur tout le jeu d'entraînement, souvent dans un ordre tiré au hasard à chaque tour. Un passage complet s'appelle une **epoch** (*époque*).

> ⚠️ **Piège classique — le test qui sert à régler le modèle** — Si le jeu de test sert, d'une manière ou d'une autre, à entraîner ou à régler le modèle, son score devient optimiste et ne mesure plus la généralisation : à force de retoucher le modèle jusqu'à ce que le test soit bon, on finit par « apprendre » le test. La boucle « tester, réentraîner, retester sur le même test » est une simplification courante, à ne pas imiter. On met donc de côté un troisième jeu, le **jeu de validation** (*validation set*, ch. 8), qui sert à comparer des modèles et à régler les hyperparamètres ; le jeu de test ne sert alors **qu'une fois**, à la toute fin. Même piège quand une feature contient, sous une autre forme, la réponse elle-même. Dans les deux cas, une information interdite s'est glissée dans l'entraînement : c'est une **fuite de données** (*data leakage*, ch. 8 et 12). Un score trop beau doit toujours éveiller le soupçon (1.20).

### 1.2.4 · Modèle, paramètres, capacité, hyperparamètres ⏩

Apprendre suppose un **lien** entre les features et le label : la longueur de la nageoire renseigne sur l'espèce d'un manchot, le numéro de sa bague, non. Sans lien réel, un modèle peut tout au plus apprendre ses exemples par cœur ; s'il existe, c'est le jeu de test qui dira si l'entraînement l'a trouvé.

> ✋ **Arrête-toi — paramètre ou hyperparamètre** — Dans `DecisionTreeClassifier(max_depth=2)` entraîné sur les manchots, trois nombres apparaissent : le `2` de `max_depth`, le seuil « bec ≤ 40 mm ? » de la première question, le nombre d'epochs d'un entraînement. Lesquels sont appris par l'algorithme, lesquels sont choisis par toi ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le seuil 40 mm est **appris** (un paramètre) ; `max_depth=2` et le nombre d'epochs sont **choisis** avant l'entraînement (des hyperparamètres). Règle : appris par `fit` → paramètre ; fixé par toi avant `fit` → hyperparamètre.
>
> </details>

- Un **modèle**, c'est une **architecture** (la forme des calculs : une droite, un arbre, un réseau), choisie par nous, **plus** les valeurs de ses paramètres, trouvées par l'entraînement.
- Les **paramètres** sont les nombres que l'algorithme ajuste **lui-même** pendant l'entraînement : $w$ et $b$ pour une droite, les seuils d'un arbre de décision, les poids d'un réseau de neurones.
- La **capacité** (*capacity*) mesure la richesse de ce qu'un modèle peut représenter. Une droite ne suivra jamais une courbe en S ; un modèle avec plus de paramètres le peut. Plus de capacité coûte plus de calcul et de mémoire, et peut même nuire, en permettant d'apprendre par cœur (ch. 9). Un vocabulaire de cent mots ne décrit pas un véhicule d'un genre nouveau : c'est un manque de capacité.
- Les **hyperparamètres** sont les réglages que **nous** fixons avant l'entraînement : le learning rate, le nombre d'epochs, la taille du modèle, la profondeur maximale d'un arbre (`max_depth`, 1.18).

Quand le modèle est jugé assez bon, on le **déploie** (*deploy*) : on le met en service pour de vrais utilisateurs.

## 1.3 · Apprentissage supervisé

Quand chaque échantillon d'entraînement a un label, on parle d'**apprentissage supervisé** (*supervised learning*) : les labels jouent le rôle d'un professeur qui dit au modèle s'il a eu juste. Deux grandes tâches en relèvent.

### 1.3.1 · Classification ⏩

La **classification** consiste à ranger chaque échantillon dans une **classe** d'une liste connue à l'avance : l'espèce d'un manchot, le chiffre d'une image, spam ou non. La liste des classes est celle des labels vus à l'entraînement.

Conséquence importante : un classifieur **ne sait répondre qu'avec les classes qu'il a apprises**. Montre-lui un objet d'une catégorie inconnue : il répondra quand même l'une des classes connues, et souvent avec aplomb (un classifieur de chats et de chiens, face à une cuillère, répond « chat » ou « chien »). Dans le notebook, tu prévois ce que répond un arbre de décision face à un manchot d'une espèce qu'il n'a jamais vue (1.19).

### 1.3.2 · Régression

> ✋ **Arrête-toi — prolonger une tendance** — Un bar a servi 180 cafés le lundi (jour 1) et 240 le vendredi (jour 5). Si la fréquentation suit une droite, combien en prévoir pour le samedi ? Et qu'est-ce qui pourrait rendre cette prévision fausse ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> La droite monte de $(240 - 180)/(5 - 1) = 15$ cafés par jour, donc $240 + 15 = 255$ le samedi. Fausse si la tendance n'est pas une droite (le samedi n'est pas un jour de bureau) : prévoir, c'est prolonger une tendance, et tout l'art est de choisir la bonne (0B, 1.2).
>
> </details>

La **régression** consiste à prédire une **quantité** : combler une valeur manquante dans une série de mesures, prévoir la suivante (la fréquentation d'un concert, les taches solaires du mois prochain, le prix d'un logement). Le modèle le plus simple est une **droite** : c'est la **régression linéaire** (ch. 9). Une **courbe** colle mieux aux points, mais elle a plus de paramètres et risque de suivre le bruit plutôt que la tendance.

![Régression : une droite ou une courbe à travers les mêmes points](figures/regression_droite_courbe.png)

*À regarder : les deux modèles passent près des mêmes points ; la courbe, avec deux paramètres de plus, suit aussi les accidents du bruit.*

**D'où vient le mot « régression » ?** En 1886, Francis Galton compare la taille d'enfants devenus adultes à celle de leurs parents. Les enfants de parents très grands sont grands, mais en moyenne **moins** que leurs parents ; ceux de parents très petits sont petits, mais moins petits qu'eux. Il appelle cela une « régression vers la médiocrité », c'est-à-dire vers la moyenne ; on dit aujourd'hui **régression vers la moyenne**. Le mot est resté pour toutes les méthodes qui prédisent une quantité (tu liras l'article en 1.8).

## 1.4 · Apprentissage non supervisé

Sans labels, un algorithme peut encore découvrir une structure dans les données : c'est l'**apprentissage non supervisé** (*unsupervised learning*). Personne ne lui dit s'il a juste. Trois tâches typiques :

### 1.4.1 · Clustering

Le **clustering** (*partitionnement*, regroupement) forme des **groupes** d'échantillons qui se ressemblent : des clients aux habitudes d'achat proches, des chansons du même style, des tessons de poterie d'un même atelier pour une archéologue. Les groupes n'ont **pas de nom** : c'est à l'humain de dire ce qu'ils signifient. Et « se ressembler » dépend de la façon de mesurer la distance entre échantillons, donc des unités des features (1.R1, 1.21).

![Clustering : des points sans labels, puis trois groupes trouvés](figures/clustering.png)

*À regarder : à gauche, tout ce que reçoit l'algorithme ; à droite, ce qu'il renvoie : des numéros de groupe, pas des noms.*

### 1.4.2 · Débruitage

Les mesures réelles sont **bruitées** : grain d'une photo prise de nuit, souffle d'un vieil enregistrement, capteur imprécis, valeurs manquantes. Un algorithme de **débruitage** (*denoising*) apprend à quoi ressemblent des données propres, pour séparer dans chaque échantillon le signal du bruit. Dans le notebook, une moyenne mobile (0B) lisse la série très irrégulière des taches solaires et fait apparaître un cycle (1.12) : c'est le plus simple des débruitages. Une valeur manquante peut aussi se reconstituer par régression (1.2).

### 1.4.3 · Réduction de dimension

> ✋ **Arrête-toi — combien d'informations ?** — Une station météo note chaque jour la température en degrés Celsius, puis la même en degrés Fahrenheit, puis l'heure du relevé, toujours 8 h. Trois colonnes : combien d'informations indépendantes contiennent-elles vraiment ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Une seule. L'heure est constante (elle ne distingue aucun jour), et Fahrenheit se calcule à partir de Celsius : la deuxième colonne est redondante. Deux colonnes à retirer, rien à perdre.
>
> </details>

Chaque feature est une **dimension** de l'échantillon, et il y en a souvent plus que nécessaire :
- une feature **constante** n'apporte rien : sur les 784 pixels des images d'entraînement de MNIST, 67 valent 0 sur **toutes** les images (sur les bords : presque toute la rangée du haut et les coins, jamais encrés) ;
- deux features **redondantes** disent la même chose : la température en Celsius et en Fahrenheit ;
- des données peuvent être **plus simples qu'elles n'en ont l'air** : sur une route à une seule voie, la position d'une voiture tient en **un** nombre (la distance parcourue depuis le début de la route) au lieu de deux (ses coordonnées sur la carte), figure ci-dessous et 1.4.

![Réduction de dimension : 2 nombres par voiture sur la carte, 1 seul le long de la route](figures/reduction_dimension.png)

*À regarder : les cinq voitures gardent leur ordre et leurs écarts ; on a seulement changé de système de repérage.*

La **réduction de dimension** (*dimensionality reduction*) remplace les features par un plus petit nombre de features qui gardent l'essentiel. Sur la route à une voie, on ne perd rien ; sur une route à deux voies, la position le long de la route ne dit plus l'écart entre la voiture et l'axe (1.4 g). Moins de features, c'est aussi moins de calcul (ch. 12).

## 1.5 · Générateurs

Un **générateur** apprend, à partir d'exemples, à fabriquer de **nouvelles** données qui leur ressemblent sans les recopier : des visages qui n'existent pas, des textes, des musiques. On parle de **génération de données**. Un générateur n'a pas besoin de labels, mais il reçoit un retour sur la qualité de ce qu'il produit ; en 2018, on le rangeait pour cela entre supervisé et non supervisé, sous le nom de « semi-supervisé ». Ce classement a vieilli, et le mot avait déjà un autre sens (encadré ci-dessous).

**Mini-exemple** (1.24). Compter, dans un roman, quel caractère suit chaque caractère, puis écrire un faux texte en tirant chaque caractère suivant au hasard selon ces comptes : on obtient du « faux Holmes » qui a l'allure de l'anglais sans en avoir le sens. Les grands modèles de langage font la même chose, en immensément plus grand.

> 🕰️ **Mise à jour (2026) — les familles d'apprentissage** — **En 2018 :** trois familles (supervisé, non supervisé, renforcement), et les générateurs dans un entre-deux baptisé « semi-supervisé ». · **Aujourd'hui :** la case majeure est l'**apprentissage auto-supervisé** (*self-supervised learning*) : les données fournissent elles-mêmes la réponse (le mot suivant, une zone d'image masquée) ; c'est ainsi que sont **pré-entraînés** tous les grands modèles de langage ; « semi-supervisé » désigne autre chose (peu d'exemples étiquetés, beaucoup de non étiquetés) ; le renforcement sert aussi à **aligner** les modèles de langage (RLHF, DPO). · **Faut-il quand même l'apprendre ?** Oui : ajoute la case « auto-supervisé » aux trois familles. · *Source :* [`annexes/panorama.md`](../../annexes/panorama.md), avec les références.

## 1.6 · Apprentissage par renforcement

Imagine un robot aspirateur qui découvre ton appartement : personne ne lui montre le bon trajet, mais il sait s'il a bien nettoyé, s'il s'est cogné, si sa batterie s'est vidée en route. Il apprend par **essais et retours**, sans jamais recevoir « la bonne réponse ». C'est l'**apprentissage par renforcement** (*reinforcement learning*, RL). Même situation pour un cuisinier qui cherche, soir après soir, ce qu'un enfant veut bien manger : tu le simuleras en 1.22.

Le vocabulaire :
- l'**agent** décide et agit (le robot) ;
- l'**environnement** est tout le reste (l'appartement, les meubles, le chat) ;
- à chaque pas, l'agent choisit une **action** ; l'environnement change éventuellement d'**état** et renvoie une **récompense** (*reward*) : un nombre, positif si l'action était bonne, négatif si elle était mauvaise.

![Schéma : Apprentissage par renforcement (carte Mermaid rendue en image)](figures/mermaid_apprentissage_par_renforcement.png)

<details><summary>Source Mermaid du schéma (GitHub la dessine aussi)</summary>

```mermaid
flowchart LR
    A["agent"] -- "action" --> E["environnement"]
    E -- "récompense + nouvel état" --> A
```

</details>

**Différence avec le supervisé** : aucun label ne dit ce qu'il fallait faire ; seulement une évaluation de ce qui a été fait, parfois bien plus tard (une partie gagnée après cent coups). Il faut donc aussi **explorer** : essayer de temps en temps autre chose que ce qui a marché jusqu'ici (1.22). Autres exemples : un programme qui apprend à jouer au go, une voiture autonome, le réglage d'un chauffage selon les réactions des occupants.

## 1.7 · Deep learning ⏩

Le **deep learning** construit un modèle en **couches** (*layers*) successives de **neurones artificiels** (*artificial neurons*). Prends le réseau que tu entraîneras sur MNIST (1.23) : les 784 pixels d'une image entrent dans une couche de 128 neurones ; chacun calcule une somme pondérée de ces 784 nombres (0B), la passe dans une fonction (ch. 10) et produit un seul nombre. Ces 128 nombres alimentent la couche de sortie : 10 neurones, un par chiffre ; celui qui sort le plus grand nombre désigne la réponse. Empiler beaucoup de couches donne un réseau « profond ».

> ✋ **Arrête-toi — compter les connexions** — Dans une couche dense, chaque neurone reçoit toutes les sorties de la couche précédente, avec un poids par connexion et un biais par neurone. Combien de poids, de biais, donc de paramètres, dans un petit réseau 3 → 4 → 2 (3 entrées, 4 neurones cachés, 2 neurones de sortie) ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Poids : $3 \times 4 + 4 \times 2 = 20$ ; biais : $4 + 2 = 6$ (un par neurone, les 3 entrées n'en ont pas) ; 26 paramètres. Entre une couche de $n$ valeurs et une couche de $m$ neurones : $n \times m$ poids et $m$ biais.
>
> </details>

**Compter les connexions.** Dans une **couche dense** (*dense layer*, *fully connected layer*), chaque neurone reçoit **toutes** les sorties de la couche précédente : entre une couche de $n$ valeurs et une couche de $m$ neurones, il y a $n \times m$ connexions, chacune avec son **poids** (un paramètre) ; chaque neurone a en plus un **biais** (0B). Tu compteras ceux d'un réseau pour MNIST en 1.3, puis tu les retrouveras dans scikit-learn (1.23).

**Un réseau se trompe en silence.** Une faute de frappe fait planter un programme, avec un message d'erreur ; un mauvais réglage, lui, ne déclenche aucune alerte : l'entraînement va jusqu'au bout, et seule la courbe de loss (1.16, 1.17), qui stagne ou s'envole, trahit le problème.

**Le feature learning.** La grande force du deep learning : il **apprend lui-même ses features** (*feature learning*). Plus besoin d'écrire « un 7 a un trait horizontal en haut » : les premières couches découvrent des traits et des courbes, les suivantes des combinaisons de traits, et ainsi de suite. C'est la réponse au problème des systèmes experts (§1.1.2).

**Sur MNIST**, un petit réseau de 2018 reconnaissait déjà 9 905 chiffres sur 10 000, et les meilleurs dépassaient 99 %.

![Deux exemples de chaque chiffre de MNIST](figures/mnist_exemples.png)

*À regarder : deux écritures du même chiffre se ressemblent moins que deux chiffres différents écrits de la même main ; c'est ce qui rend les règles écrites à la main impossibles ici.*

> 🕰️ **Mise à jour (2026) — MNIST aujourd'hui** — **En 2018 :** plus de 99 % d'accuracy sur MNIST, 9 905 sur 10 000 pour un petit réseau. · **Aujourd'hui :** MNIST est considéré comme **résolu** (0,23 % d'erreur dès 2012, proche des humains) ; on compare les modèles sur des **benchmarks** (*jeux de test de référence*) plus durs : Fashion-MNIST, CIFAR, ImageNet ; sa page d'origine n'étant plus fiable, on le charge par des copies (`data/mnist.npz` dans le workbook). · **Faut-il quand même l'apprendre ?** Oui : c'est le terrain d'apprentissage idéal (petit, rapide, visuel) ; mais un bon score sur MNIST ne prouve presque rien. · *Source :* [`annexes/panorama.md`](../../annexes/panorama.md), avec les références.

**Le matériel.** Les gros réseaux ont des millions, aujourd'hui des milliards, de paramètres ; leur entraînement enchaîne des produits de matrices (0B). Le **GPU** (*Graphics Processing Unit*, processeur graphique), conçu pour afficher des jeux vidéo, fait ce type de calcul très vite, des milliers **en parallèle** ; le **CPU** (*Central Processing Unit*) est le processeur principal, polyvalent mais moins parallèle.

> 🕰️ **Mise à jour (2026) — le matériel** — **En 2018 :** le GPU accélère l'entraînement, et des puces dédiées « commencent à apparaître ». · **Aujourd'hui :** elles sont partout : GPU de centres de données, **TPU** de Google, **NPU** dans les ordinateurs portables et les téléphones ; côté workbook, Colab offre un GPU gratuit mais **ni garanti ni illimité**, tous les notebooks tournent donc aussi sur CPU en `FAST_MODE`, et les cellules qui gagnent vraiment à avoir un GPU sont marquées 🚀. · **Faut-il quand même l'apprendre ?** Oui : comprendre pourquoi le deep learning a besoin d'accélérateurs aide à estimer coûts et temps de calcul (dès le ch. 16). · *Source :* [`annexes/panorama.md`](../../annexes/panorama.md), avec les références.

Le deep learning n'est pas toujours le meilleur choix : sur un petit tableau comme celui des manchots, un arbre de décision (ch. 13) ou une forêt aléatoire (ch. 14) fait souvent aussi bien qu'un réseau, plus vite, et un arbre se lit d'un coup d'œil ; le deep learning s'impose surtout pour les images, le son et le texte.

## 1.8 · La suite du workbook

Le chemin est le même que celui de tous les cours de ML : les bases communes (probabilités, statistiques, théorie de l'information : ch. 2 à 6), les premiers modèles et leur entraînement avec scikit-learn (parties II et III), puis le deep learning et ses grandes familles de réseaux (parties IV à VI), en **PyTorch** (ch. 20, 23 et 24), et des chapitres bonus sur ce qui est apparu depuis 2018 (Transformers, LLM, diffusion…).

> 🕰️ **Mise à jour (2026) — les bibliothèques** — **En 2018 :** scikit-learn pour le ML classique, puis Keras (adossé à TensorFlow 1) pour le deep learning. · **Aujourd'hui :** scikit-learn reste la référence du ML classique ; en deep learning, le workbook utilise **PyTorch**, très répandu en recherche comme en entreprise ; Keras 3 est devenu une réécriture multi-backend (JAX, TensorFlow, PyTorch) et le code Keras de 2018 ne tourne plus tel quel. · **Faut-il quand même l'apprendre ?** scikit-learn, oui, dès ce chapitre en boîte noire ; Keras, pas besoin : les ch. 23 et 24 donnent les équivalents PyTorch. · *Source :* [keras.io, « Introducing Keras 3.0 »](https://keras.io/keras_3/) ; BIBLE §4 et §21.

## Les quatre fils rouges du workbook

Quatre familles de données reviennent dans tout le workbook. Tu les ouvres dans la partie A du notebook ; chacune a sa **data card** (*fiche de données*) dans `data/cards/`, à lire avant de t'en servir (1.13).

| Fil rouge | Contenu | Chargement | Type de problème | Au ch. 1 |
|---|---|---|---|---|
| **Penguins** | des manchots de 3 espèces : 4 mesures, île, sexe, année | `wb.datasets.load_penguins()` | classification (l'espèce), régression (la masse), clustering | 1.9, 1.14, 1.15, 1.18 à 1.21, 1.25 |
| **MNIST** | 70 000 chiffres manuscrits en niveaux de gris | `wb.datasets.load_mnist()` | classification d'images | 1.10, 1.23 |
| **Holmes et Verne** | deux romans du domaine public, en anglais et en français | `wb.datasets.load_holmes()`, `load_verne()` | texte : langue, auteur, génération | 1.11, 1.24 |
| **Taches solaires** | nombre mensuel de taches solaires depuis 1749 | `wb.datasets.load_sunspots()` | série temporelle : débruitage, prévision (régression) | 1.12 |

S'y ajoutent des **données synthétiques** (`wb.synth`), fabriquées à la demande pour des expériences contrôlées (la droite de 1.16), et des environnements de renforcement (ch. 26).

> 🧮 **Rappel outil — scikit-learn en boîte noire** — Plusieurs exercices utilisent déjà des modèles de scikit-learn (un arbre de décision, k-means, un réseau de neurones), expliqués en détail plus tard (ch. 7, 13, 15 et 16). Ils ont tous la même interface, en trois lignes :
> ```python
> model = DecisionTreeClassifier(max_depth=2)   # 1. créer le modèle : les hyperparamètres
> model.fit(X_train, y_train)                   # 2. entraîner : apprendre les paramètres
> y_pred = model.predict(X_new)                 # 3. prédire pour de nouveaux échantillons
> ```
> `X_train` est le tableau des features (une ligne par échantillon), `y_train` les labels ; `model.score(X_test, y_test)` donne directement l'accuracy d'un classifieur. Pour un algorithme non supervisé, `fit` ne reçoit que `X` (pas de labels) et `fit_predict(X)` renvoie les groupes. Les attributs appris portent un tiret bas final : `model.tree_`, `model.coefs_`.

## Panorama 2026 : où en est l'IA ?

Tout ce que tu apprends dans ce chapitre reste vrai ; le paysage, lui, a changé d'échelle. Une frise suffit ici ; le récit complet, avec ses sources, est dans [`annexes/panorama.md`](../../annexes/panorama.md).

![Frise de 2012 à 2026 : AlexNet, les GAN, le Transformer, l'année du livre, GPT-3, la diffusion et ChatGPT, les modèles de fondation](figures/frise_2012_2026.png)

*À regarder : le point orange est l'année de départ du workbook ; tout ce qui vient après est construit avec les notions de ce chapitre.*

- **2012, AlexNet** : un réseau convolutif gagne le concours ImageNet de loin ; le deep learning décolle.
- **2017, le Transformer** : une architecture fondée sur l'« attention » (bonus B3) remplace peu à peu les réseaux récurrents.
- **2020, GPT-3** : un **grand modèle de langage** (*large language model*, LLM) pré-entraîné à prédire le **token** (*jeton*, un morceau de texte) suivant ; on lui donne des consignes en langage naturel (le *prompting*).
- **2022, diffusion et ChatGPT** : les **modèles de diffusion** génèrent des images ; un LLM **aligné** sur des préférences humaines arrive au grand public.
- **2024-2026, les modèles de fondation** : entraînés une fois sur des données très variées, réutilisés pour mille tâches (prompting, RAG, fine-tuning) ; des modèles « de raisonnement » entraînés par renforcement sur des tâches vérifiables (ch. 11).

Où ranger ces systèmes sur la carte du chapitre ? Un LLM est un **modèle génératif** (§1.5) construit par **deep learning** (§1.7), pré-entraîné de façon **auto-supervisée**, puis ajusté avec du supervisé et du **renforcement** ; un modèle de diffusion est lui aussi un générateur profond (Q11, E4).

> ⚖️ **Reconnaissance faciale : une application encadrée** — En 2018, reconnaître les visages sur les réseaux sociaux se citait comme une application parmi d'autres ; en Europe, c'est aujourd'hui l'un des usages les plus encadrés : le RGPD range les **données biométriques** parmi les données sensibles, et l'**AI Act** (règlement (UE) 2024/1689) interdit depuis le 2 février 2025 le moissonnage de visages sur Internet, la reconnaissance des émotions au travail ou à l'école et, sauf exceptions strictes, l'identification biométrique à distance en temps réel dans l'espace public. Un professionnel du ML doit savoir si ce qu'on lui demande de construire est légal, pas seulement si c'est faisable (⚖️ 1.7). Le détail, les sanctions (Clearview AI) et les sources : [`annexes/panorama.md`](../../annexes/panorama.md).

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| juger un modèle sur ses données d'entraînement | « parfait sur mes exemples, donc parfait » | mesurer sur un jeu de test **jamais vu** |
| laisser le jeu de test influencer l'entraînement ou les réglages | retoucher le modèle jusqu'à ce que le score de test soit bon | mettre le test de côté **avant** tout ; régler sur un jeu de validation ; regarder le test une seule fois, à la fin |
| une feature qui contient la réponse (une **fuite de données**) | une colonne dérivée du label, ou une information connue seulement après coup | pour chaque feature : l'aurai-je vraiment au moment de prédire ? |
| confondre paramètre et hyperparamètre | « le learning rate est appris » | appris par l'algorithme : paramètre ; choisi par nous : hyperparamètre |
| croire qu'un classifieur sait dire « je ne sais pas » | un modèle de chats et de chiens face à une voiture | il répond toujours une classe connue |
| confondre classification et régression | traiter un code postal comme une quantité parce qu'il s'écrit avec des chiffres | une catégorie à choisir : classification ; une quantité qui se mesure : régression (Q7) |
| un learning rate au hasard | $\eta = 1$ « pour aller vite » | l'essayer sur une petite plage de valeurs et regarder la loss (1.17) |
| comparer des features d'unités différentes | des grammes et des millimètres dans une même distance | mettre les features à la même échelle (0A.52, ch. 12) |
| prendre un bon score sur MNIST pour une preuve | « 97 % sur MNIST, mon modèle est excellent » | MNIST est résolu ; comparer à une baseline simple et sur un benchmark plus dur |

## Liens avec les autres chapitres 🔗

- **0A et 0B** : pandas pour les tableaux de données, NumPy pour les images, les vecteurs et les distances (1.R1, 1.11, 1.21), la droite (1.R3, 1.2, 1.16), la moyenne mobile (1.12), la loss et le learning rate.
- **Ch. 2 à 4** : hasard, statistiques et probabilités, pour décrire les données et mesurer la qualité d'un modèle (l'accuracy et ses limites au ch. 3).
- **Ch. 5 et 18-19** : pourquoi la règle de correction de 1.16 marche (la dérivée, la descente de gradient) et comment on l'étend à des millions de paramètres (la rétropropagation, les optimiseurs).
- **Ch. 7, 8 et 9** : le clustering (k-means), le découpage entraînement, validation et test, la validation croisée, et l'overfitting (*surapprentissage*) quand un modèle apprend trop bien son entraînement.
- **Ch. 10 et 16-17** : les neurones et les couches de la §1.7 ; **ch. 11** : le cuisinier de 1.22 devient un vrai « bandit » ; **ch. 13** : les arbres de décision de 1.18.
- **Ch. 21-22 et 25-28** : réseaux convolutifs, récurrents, autoencodeurs (débruitage), renforcement, GAN ; **bonus B2 à B5** : tokens, Transformers, LLM et diffusion.

## Guide de lecture et de travail

**Parcours rapide.** Les sections de la fiche marquées ⏩ (§1.1, §1.1.1, §1.1.2, §1.2 à §1.2.4, §1.3.1 et §1.7, environ 45 min de lecture) ; les quiz, les rappels, 1.1, le machine learning en cinq lignes (1.6), la reconnaissance faciale (1.7) ; dans le notebook : les fils rouges Penguins, MNIST, Holmes et Verne (1.9 à 1.11), mémoriser n'est pas apprendre (1.14), la boucle d'entraînement (1.16), l'arbre de décision (1.18), le réseau sur MNIST (1.23), et les quatre questions d'entretien. Les autres parcours lisent toute la fiche. **Parcours maths** : les rappels 1.R1 et 1.R3, les exercices papier 1.1 à 1.4, l'estimation 1.5, et dans le notebook les textes devenus nombres (1.11) et la boucle d'entraînement (1.16). **Parcours code** : le rappel 1.R2 et tout le notebook. La liste exacte est dans `docs/PARCOURS.md`.

**Comment lire.** Chaque ✋ se fait sur papier avant de déplier sa réponse ; chaque mini-exemple se refait ; les figures se regardent avec leur légende « À regarder ». Le notebook se travaille dans **ta copie** (`python tools/start_chapter.py 1`) ; les exercices papier se vérifient dans sa partie 0, à la fin.

**Si tu bloques** : règle des 15 minutes, puis les indices de `04_indices.md`, un niveau à la fois.

## Pour aller plus loin

- Google, [*Machine Learning Crash Course*](https://developers.google.com/machine-learning/crash-course) : un cours gratuit et progressif, avec des exercices interactifs, qui reprend ce vocabulaire (en anglais).
- 3Blue1Brown, [*Neural networks*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) : des vidéos très visuelles sur ce qu'est un réseau de neurones et comment il apprend, sur l'exemple des chiffres manuscrits (sous-titres disponibles).
- Université d'Helsinki, [*Elements of AI*](https://course.elementsofai.com/fr/) : une introduction gratuite à l'IA pour les non-spécialistes, disponible en français, pour prendre du recul sur ce qu'est (et n'est pas) l'IA.
- Stanford HAI, [*AI Index Report 2026*](https://hai.stanford.edu/ai-index/2026-ai-index-report) : l'état des lieux annuel de l'IA (modèles, coûts, usages, réglementation), pour suivre le panorama au-delà de 2026.

<details>
<summary>📖 Si tu lis Glassner — chapitre 1 (vol. 1, p. 1-45)</summary>

La fiche se lit sans le livre. Si tu l'as, lis le chapitre 1 dans l'ordre, la fiche à côté : chaque section de la fiche porte le numéro de la section du livre.

**Correspondance.**

| Livre | Fiche | Quiz 🧠 et rappels 🔁 | Papier ✏️ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|---|
| §1.1 Why This Chapter Is Here, §1.1.1 Extracting Meaning from Data, §1.1.2 Expert Systems | §1.1 | Q1, Q2 | 1.5, 1.6, 1.7 | 1.10, 1.11, 1.15 | E1 |
| §1.2 Learning from Labeled Data (§1.2.1 à §1.2.4) | §1.2 | Q3 à Q6, R1 | 1.1 | 1.9, 1.14, 1.16, 1.17, 1.20 | E1, E2 |
| §1.3 Supervised Learning (§1.3.1 Classification, §1.3.2 Regression) | §1.3 | Q7, R2, R3 | 1.2, 1.8 | 1.12, 1.18, 1.19, 1.25 | E3 |
| §1.4 Unsupervised Learning (§1.4.1 à §1.4.3) | §1.4 | Q8 | 1.4 | 1.12, 1.21 | E3 |
| §1.5 Generators | §1.5 | Q9, Q11 | | 1.24 | E4 |
| §1.6 Reinforcement Learning | §1.6 | Q9 | | 1.22 | E3 |
| §1.7 Deep Learning | §1.7 | Q10, Q11 | 1.1, 1.3 | 1.10, 1.23 | E4 |
| §1.8 What's Coming Next | §1.8, les fils rouges, le panorama | Q11 | | 1.13 | |

**Les anecdotes du livre**, que la fiche remplace par ses propres exemples : les usages du ML, du tri du courrier à la physique des particules (§1.1.1) ; les règles pour reconnaître le chiffre 7 et le 7 barré (§1.1.2) ; l'école absurde qui récite ses faits (§1.2.1) ; le détecteur de métaux qui guide vers une caisse enterrée, pour le learning rate (§1.2.2) ; le vocabulaire trop pauvre pour décrire un véhicule nouveau, pour la capacité (§1.2.4) ; la figure 1.8 (une étape d'entraînement), que l'animation de la fiche rejoue ; la figure 1.10, un classifieur qui prend une cuillère pour autre chose (§1.3.1) ; le précédent historique du mot « régression » (§1.3.2) ; l'archéologue et ses motifs de poteries (§1.4.1) ; la photo abîmée puis restaurée (§1.4.2) ; la voiture sur la route (§1.4.3, figures 1.16-1.17, reprise dans la figure de la fiche) ; les tapis d'un décor de film (§1.5) ; le baby-sitter et l'enfant difficile (§1.6, le cuisinier de 1.22) ; le petit réseau de la figure 1.21 et ses 9 905 chiffres reconnus (§1.7).

**Ce qui a vieilli.** Les familles d'apprentissage (le « semi-supervisé » du §1.5), MNIST, le matériel, Keras et le panorama : voir les encadrés 🕰️ de la fiche et `annexes/panorama.md`. La boucle « tester, réentraîner, retester » du §1.2.3 omet le jeu de validation : c'est le ⚠️ de la fiche.

**Le livre, corrigé.** Aucun encadré pour ce chapitre.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch1`.

</details>
