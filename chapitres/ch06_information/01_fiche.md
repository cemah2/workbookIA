# 6 · Théorie de l'information — fiche de cours

> Mesurer l'information comme Claude Shannon : la surprise d'un événement, le bit comme unité, les codes qui s'adaptent aux fréquences (le Morse, Huffman), l'entropie, la cross-entropy et la divergence de Kullback-Leibler, avec un mini-exemple chiffré par notion. Puis ce dont le machine learning a besoin : passer des bits aux nats, la log loss et la perplexité des modèles de langage, et ce que le contexte fait gagner, jusqu'aux compresseurs. Tu programmes tout cela dans `mylearn.info`.

| | |
|---|---|
| **Livre** | vol. 1, ch. 6 « Information Theory », p. 231-264 (§6.1 à §6.9) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 15 h : la fiche ≈ 1 h (ses ✋ et ses mini-exemples compris), exercices ≈ 13 h, 20 flashcards ≈ 0,8 h ; lecture d'origine facultative (annexe en fin de fiche) |
| **Prérequis** | 0B (logarithmes, $\log_2$, $\log(ab) = \log a + \log b$, changement de base, bits et nats, §101.2.4) · 0A (`Counter`, `heapq`, §100.6.6 ; récursivité, §100.5.6) · ch. 1 (Holmes et Verne, fréquences des lettres, 1.11) · ch. 2 (distribution, espérance, loi catégorielle) · ch. 3 (indépendance, probabilité conditionnelle, probabilités prédites et calibration) · ch. 4 (le prior) · ch. 5 (dérivée et maximum, pour ∂ 6.8) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `info.py` : 12 fonctions (surprise, entropie, cross-entropy, divergences KL et de Jensen-Shannon, distributions de tokens et de caractères, code de Huffman, perplexité, log loss), écrites dans le notebook (6.12, 6.13, 6.16, 6.22, 6.23) ; elles resservent au ch. 13 (le critère d'entropie des arbres de décision), au ch. 18 (la loss des réseaux), aux ch. 22, B2 et B3 (le texte) et au ch. 25 (le VAE) |

## Feuille de route

**Objectif en une phrase :** savoir compter l'information en bits, construire un code qui s'approche de l'entropie, et chiffrer ce que coûte un modèle qui se trompe de distribution (cross-entropy, KL), parce que c'est la loss de presque tout ce que tu entraîneras. **Temps :** ≈ 15 h, soit 6 séances de 2 h 30 ; parcours rapide ≈ 6,5 h.

1. ☐ **Lis** §6.1 à §6.5 (surprise, bit, −log₂ p, codes de longueur fixe) → quiz Q1 à Q6, rappels R1 à R3 → papier ✏️ 6.1 et 6.2.
2. ☐ **Lis** §6.6 et §6.7 (codes adaptatifs, Huffman, entropie) → quiz Q7 à Q9, papier 6.3, 6.4, 6.6, oral 6.9 → **notebook**, partie A (6.12 à 6.15) : manipule l'entropie d'une pièce avant 6.12.
3. ☐ **Lis** §6.8 et §6.9 (cross-entropy, KL) → quiz Q10, Q11, papier 6.5, ∂ 6.7 et ∂ 6.8 → notebook, partie B (6.16 à 6.19) : manipule le mauvais code avant 6.16.
4. ☐ **Lis** §6.10 et §6.11 → quiz Q12, estimation 6.10, article 6.11 → notebook, parties C et D (6.20 à 6.27).
5. ☐ **Partie 0** du notebook (en fin de notebook) : reporte tes réponses papier, puis compare avec `05_solutions.md`.
6. ☐ **Entretien** E1 à E4 à voix haute, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : règle des 15 minutes, puis `04_indices.md`, un niveau à la fois.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 6.1 Pourquoi ce chapitre ; information, un mot, deux sens | Q1 | 6.11 | | |
| 6.2 Surprise et contexte | Q2, Q3 | | 6.19, 6.26 | |
| 6.3 Le bit comme unité | Q4, Q12 | 6.1 | 6.20 | |
| 6.4 Mesurer l'information | Q5 | 6.1, 6.11 | 6.12 | |
| 6.5 La taille d'un événement | Q6 | 6.2, 6.10 | 6.13, 6.21 | |
| 6.6 Les codes adaptatifs | Q7 | 6.4, 6.6 | 6.13, 6.15, 6.23, 6.24, 6.27 | |
| 6.7 L'entropie | Q8, Q9 | 6.3, 6.6, 6.8, 6.9, 6.10 | 6.12, 6.14, 6.19, 6.24, 6.27 | E2 |
| 6.8 La cross-entropy ; deux codes adaptatifs ; mélanger les codes | Q10, Q12 | 6.5, 6.7 | 6.16, 6.17, 6.18, 6.20, 6.22, 6.25, 6.26 | E1, E2, E3 |
| 6.9 La divergence KL | Q11 | 6.5, 6.7 | 6.16, 6.18, 6.25 | E2, E4 |
| 6.10-6.11 Nats, log loss, perplexité ; contexte et compression | Q12 | 6.10 | 6.19, 6.20, 6.22, 6.26, 6.27 | E1, E3, E4 |
| Rappels (ch. 0B, 3, 5) | R1, R2, R3 | | | |

</details>

<details>
<summary>Lire les formules</summary>

$P(x)$ est la probabilité d'un événement $x$ ; une **distribution** sur $n$ issues est un vecteur $p = (p_1, \ldots, p_n)$ de nombres positifs de somme 1 (ch. 2). $\log_2$ est le logarithme en base 2, $\ln$ le logarithme népérien (0B). $I(x)$ est l'information (la surprise) d'un événement, $H(p)$ l'entropie d'une distribution, $H(p, q)$ la cross-entropy de $q$ par rapport à $p$, $\mathrm{KL}(p \parallel q)$ la divergence de Kullback-Leibler, qui se lit « KL de $p$ par rapport à $q$ ». Dans tout le chapitre, **$p$ décrit les données** (ce qui arrive vraiment) et **$q$ le code ou le modèle** (ce qu'on a prévu). Ces notations sont les usuelles.

</details>

## Objectifs d'apprentissage

À la fin du chapitre, tu sais :
- **calculer** l'information d'un événement en bits et en nats, et le nombre de bits d'un code de longueur fixe ;
- **calculer** l'entropie d'une distribution, et **dire** quand elle est nulle ou maximale ;
- **construire** un code de Huffman à la main et en Python, puis **encoder** et **décoder** un texte ;
- **calculer** une cross-entropy et une divergence KL, **montrer** que $H(p, q) = H(p) + \mathrm{KL}(p \parallel q)$, et **expliquer** pourquoi la KL n'est pas symétrique ;
- **estimer** une distribution de lettres ou de mots avec lissage, et **comparer** l'anglais et le français ;
- **relier** cross-entropy, log loss et perplexité à l'entraînement des classifieurs et des modèles de langage ;
- **mesurer** ce que le contexte local fait gagner (bigrammes, compresseurs).

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP1.2 : tes `char_distribution`, `entropy` et `cross_entropy` (6.12, 6.13, 6.16) dressent la table des cross-entropies anglais / français du détecteur de langue ; MP1.4 : ta `log_loss` (6.22) juge ses probabilités.
> - **Entretien :** « pourquoi la cross-entropy comme loss ? » (💼 6.E1), « entropie, cross-entropy, KL : les différences ? » (6.E2), « qu'est-ce que la perplexité ? » (6.E3).
> - **Métier :** lire une courbe de loss en nats et dire ce que vaut le modèle (perplexité, bits par token), avant de regarder l'accuracy.
> - **Ce que tu sauras montrer :** `mylearn.info`, 12 fonctions testées contre SciPy, scikit-learn et PyTorch, dont un code de Huffman qui compresse Holmes à 0,03 bit de l'entropie.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 6.1, 🔨 6.12, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Au sens de Shannon, l'information d'un message ne dépend pas de son **sens**, mais de sa **probabilité** : plus un message était improbable, plus il en apporte.
2. La surprise d'un événement de probabilité $p$ vaut $I = -\log_2 p$ **bits** : 0 pour un événement certain, 1 bit pour pile ou face, et elle s'**additionne** pour des événements indépendants.
3. Le **bit** est une unité de mesure de l'information : un chiffre binaire peut en porter un, ou moins s'il est prévisible.
4. Pour numéroter $N$ mots avec un code de longueur fixe, il faut $\lceil \log_2 N \rceil$ bits par mot ; adapter la liste au texte envoyé fait déjà gagner.
5. Un **code adaptatif** donne des mots courts aux symboles fréquents (le Morse, le code de **Huffman**). Un code **préfixe** se lit sans séparateur ; le Morse, lui, a besoin de silences.
6. L'**entropie** $H(p) = -\sum_i p_i \log_2 p_i$ est la surprise **moyenne** d'une distribution : 0 si une issue est certaine, $\log_2 n$ au plus, atteint pour la loi uniforme. Aucun code ne fait mieux en moyenne, et Huffman reste à moins d'un bit au-dessus.
7. La **cross-entropy** $H(p, q)$ est le coût moyen, en bits par symbole, de données tirées de $p$ envoyées avec un code fait pour $q$. Elle vaut au moins $H(p)$, et elle devient infinie si $q$ juge impossible ce qui arrive.
8. La **divergence KL** $\mathrm{KL}(p \parallel q) = H(p, q) - H(p)$ est le surcoût du mauvais code : toujours positive ou nulle, nulle seulement si $q = p$, et **pas symétrique**.
9. Au-delà des bits : les bibliothèques comptent en **nats** ($\ln$) ; la **log loss** d'un classifieur est une cross-entropy, et la **perplexité** d'un modèle de langage vaut $e^{\text{loss}}$, un « nombre de choix équivalent ».
10. Le **contexte** réduit la surprise : connaître les lettres précédentes fait baisser le nombre de bits par lettre, et un bon modèle de prédiction fait un bon compresseur.

![La carte du chapitre : un événement de probabilité p a une surprise −log₂ p ; la surprise moyenne d'une source est son entropie H(p) ; envoyée avec un code fait pour q, elle coûte la cross-entropy H(p, q) ; le surcoût est la KL ; en dessous, les codes préfixes et la loss des modèles](figures/carte_chapitre.png)

*À regarder : une seule chaîne, de gauche à droite ; chaque flèche est une section de la fiche, et les deux cases du bas sont ce que le notebook te fait programmer.*

## 6.1 · Pourquoi ce chapitre ?

En 1948, Claude Shannon, ingénieur aux laboratoires Bell, publie « A Mathematical Theory of Communication ». Il y pose une question d'ingénieur : comment transmettre un message le plus efficacement possible, malgré le bruit d'un canal ? Pour y répondre, il invente une façon de **mesurer** l'information. Ses idées ont débordé de très loin les télécommunications : elles sont au cœur de la compression des fichiers, du stockage, des réseaux… et du machine learning. La **cross-entropy** est la loss de presque tous les classifieurs (ch. 18 et 20), la **perplexité** juge les modèles de langage (B3, B4), la **divergence KL** apparaît dans les autoencodeurs variationnels (ch. 25) et l'alignement des grands modèles, et le **gain d'information** (une baisse d'entropie) choisit les questions des arbres de décision (ch. 13). Cette fiche te donne les calculs, pour que ces mots, que tu croiseras dans toutes les documentations, soient des outils.

### Information : un mot, deux sens

Au quotidien, une information a un **sens** : elle est vraie ou fausse, utile ou non, et sa valeur dépend de celui qui la reçoit. Shannon laisse tout cela de côté : pour l'ingénieur, écrit-il, ces aspects « sémantiques » ne comptent pas. Ce qui compte, c'est que le message envoyé soit **choisi parmi un ensemble de messages possibles**, avec plus ou moins de probabilité. Un message attendu n'apprend presque rien au destinataire ; un message improbable lui apprend beaucoup. La mesure de Shannon est précise, mathématique, et elle dépend de la distribution de probabilité que l'on prête à la source, donc, en un sens, des attentes du destinataire (§6.2).

## 6.2 · Surprise et contexte

### La surprise

Quand un message arrive, nous sommes plus ou moins **surpris** : le premier mot d'un SMS venu d'un numéro inconnu surprend un peu s'il est banal, beaucoup s'il est saugrenu. Cette surprise ressentie n'est pas une mesure ; le §6.4 la remplacera par une formule fondée sur la probabilité. Retiens l'idée : **plus c'est rare, plus ça surprend, et plus ça informe**.

### Le contexte

Un mot n'est surprenant que par rapport à ce qu'on attendait. Deux sortes de **contexte** fixent ces attentes :
- le **contexte global** : tout ce que l'émetteur et le récepteur partagent avant le message (la langue, ses mots et sa grammaire, la culture, le métier de chacun). Au ch. 4, c'est le rôle du **prior** : nos attentes avant d'observer. Pour une boulangère, « levain » est un mot banal ; pour un pilote de ligne, c'est « altimètre » qui l'est, et « levain » qui surprend ;
- le **contexte local** : les mots qui précèdent, dans le message même. « Je bois mon café sans… » rend « sucre » presque certain : la probabilité d'un mot **dépend** de ce qui le précède.

Un numéro de série tiré au hasard, comme « 7QX2LM9C », n'a pas de contexte local utile : chaque caractère est indépendant des autres. Un texte en a beaucoup : c'est ce que mesureront l'entropie conditionnelle et les compresseurs (au-delà du livre (2), 🔬 6.26, 📦 6.19).

> ⚠️ **Piège classique — la surprise n'est pas une fréquence** — On pourrait être tenté de donner une note de surprise à chaque mot, de ramener ces notes à une somme de 1 pour en faire une distribution, puis de tirer des mots selon elle : les mots les plus surprenants sortiraient alors le plus souvent. C'est l'inverse de ce qu'on veut : un mot surprenant est un mot **rare**. La distribution utile décrit la **fréquence** des mots (une pmf, ch. 2), et la surprise d'un mot en découle, d'autant plus grande que sa probabilité est petite (§6.4).

## 6.3 · Le bit, une unité ⏩

Le **bit** mesure une quantité d'information, comme le mètre mesure une longueur : ce n'est ni un fil, ni une charge électrique, ni le 0 ou le 1 gravé dans un circuit. Ce 0 ou ce 1, le **chiffre binaire**, n'est qu'un support : un registre de 8 chiffres binaires peut porter **jusqu'à** 8 bits d'information, mais s'il vaut toujours `00000000`, sa lecture n'en apporte **aucun**. Une pièce équilibrée apporte exactement 1 bit par lancer ; une pièce qui tombe presque toujours sur pile en apporte beaucoup moins, en moyenne. La norme IEC 80000-13 appelle *shannon* (Sh) le bit d'information, pour le distinguer du chiffre binaire ; l'usage garde « bit » pour les deux.

D'autres bases de logarithme donnent d'autres unités : le **nat** (logarithme népérien $\ln$), unité naturelle des calculs et de PyTorch ; plus rarement le *hartley* (logarithme décimal). On passe de l'une à l'autre par un facteur constant : $1 \text{ nat} = \frac{1}{\ln 2} \approx 1{,}443$ bit.

## 6.4 · Mesurer l'information ⏩

### Le jeu des questions

Commence par un jeu. Je pense à un objet parmi plusieurs ; tu ne peux poser que des questions auxquelles je réponds par **oui ou non**. La meilleure stratégie coupe à chaque question l'ensemble des possibilités en deux moitiés : chaque réponse vaut alors exactement **un bit**, et le nombre de questions mesure l'information que j'avais à te donner.

> ✋ **Arrête-toi — combien de questions ?** — Je pense à un nombre entre 1 et 16. Combien de questions oui/non te suffisent, à coup sûr, si tu coupes bien ? Et pour un nombre entre 1 et 100 000 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 4 questions ($2^4 = 16$ : « plus grand que 8 ? », puis que 12 ou que 4…), et 17 pour 100 000 ($2^{16} = 65\ 536 < 100\ 000 \le 131\ 072 = 2^{17}$). Multiplier le nombre de possibilités par 2 n'ajoute qu'**une** question : l'information croît comme un logarithme.
>
> </details>

Avec $N$ possibilités équiprobables, il faut $\log_2 N$ questions, et chaque réponse « 1 parmi $N$ » a la probabilité $p = \frac{1}{N}$ : le nombre de questions s'écrit donc aussi $\log_2 \frac{1}{p} = -\log_2 p$. Et quand les possibilités ne sont pas équiprobables ?

> ✋ **Arrête-toi — e ou z ?** — Dans Holmes, « e » fait environ 12 % des lettres et « z » environ 0,03 % (3 lettres sur 10 000). Si l'information se compte en questions oui/non bien posées, une lettre « z » en vaut-elle 2, 4, 40 ou 400 fois plus qu'un « e » ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Environ 4 fois : $-\log_2 0{,}12 \approx 3{,}1$ bits pour « e », $-\log_2 0{,}0003 \approx 11{,}7$ bits pour « z ». Le « z » est 400 fois plus rare, mais la surprise croît comme le **logarithme** de la rareté : 400 fois plus rare, c'est $\log_2 400 \approx 8{,}6$ questions de plus, pas 400 fois plus de questions.
>
> </details>

![À gauche, la surprise −log₂ p d'un événement selon sa probabilité ; à droite, l'entropie d'une pièce selon la probabilité de pile (§6.7)](figures/surprise.png)

*À regarder, à gauche : la courbe descend d'un bit chaque fois que* $p$ *double, et grimpe sans limite vers* $p = 0$.

### La formule

L'**information** (ou **surprise**, *self-information*) d'un événement de probabilité $P(x)$ vaut

$$I(x) = -\log_2 P(x) \quad \text{bits.}$$

On lui demande quatre propriétés, et $-\log_2$ les a toutes :
1. un événement **probable** apporte **peu** d'information : $P = 1$ donne $I = 0$ ;
2. un événement **improbable** en apporte **beaucoup** : $I$ grandit sans limite quand $P$ tend vers 0 ;
3. l'ordre est respecté : plus $P$ est petite, plus $I$ est grande ;
4. pour deux événements **indépendants**, les informations **s'additionnent**. Comme $P(x, y) = P(x) \cdot P(y)$ (ch. 3) et que le logarithme transforme un produit en somme, $I(x, y) = -\log_2 P(x) - \log_2 P(y) = I(x) + I(y)$.

Le signe « moins » rend $I$ positive, puisque $\log_2 P \le 0$ quand $P \le 1$. Diviser une probabilité par 2 ajoute exactement 1 bit de surprise.

*Mini-exemple* : un événement de probabilité $\frac{1}{4}$ apporte $-\log_2 \frac{1}{4} = 2$ bits ; un autre, indépendant, de probabilité $\frac{1}{32}$, en apporte 5 ; les deux ensemble, de probabilité $\frac{1}{4} \times \frac{1}{32} = \frac{1}{128}$, en apportent $2 + 5 = 7$. Cette addition suppose l'indépendance : elle est exacte pour les caractères d'un numéro de série tiré au hasard, pas pour les mots d'une phrase. Là, chaque mot rend les suivants plus prévisibles, et la somme des surprises des mots pris isolément **dépasse**, en général, la surprise de la phrase entière.

> 🧮 **Rappel maths — logarithmes (0B, §101.2.4)** — $\log_2 x$ est l'exposant auquel il faut élever 2 pour obtenir $x$ : $\log_2 8 = 3$, $\log_2 \frac{1}{4} = -2$, $\log_2 1 = 0$. Trois règles suffisent dans ce chapitre : $\log(ab) = \log a + \log b$, $\log \frac{a}{b} = \log a - \log b$, $\log(a^k) = k \log a$. Pour une base quelconque, on passe par $\ln$ : $\log_2 x = \frac{\ln x}{\ln 2}$, ce qui donne aussi $1$ nat $= \frac{1}{\ln 2}$ bit. En Python : `np.log2`, `np.log` (qui est **toujours** $\ln$), ou `math.log2`. Enfin, $p \log p$ tend vers 0 quand $p$ tend vers 0 : c'est pourquoi on pose $0 \log 0 = 0$.

## 6.5 · La taille d'un événement ⏩

Pour envoyer un livre mot à mot, on peut numéroter les mots de sa liste de vocabulaire et envoyer les numéros. Avec un **code de longueur fixe**, chaque numéro s'écrit avec le même nombre de chiffres binaires.

> ✋ **Arrête-toi — numéroter un vocabulaire** — Tu numérotes en binaire les 40 mots d'un petit vocabulaire, tous avec le même nombre de chiffres. Combien de chiffres par mot au minimum ? Et si le vocabulaire passe à 100 mots ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 6 chiffres pour 40 mots ($2^5 = 32$ ne suffit pas, $2^6 = 64$ oui), 7 pour 100 ($2^7 = 128$). C'est le jeu des questions du §6.4 : chaque chiffre binaire est une réponse oui/non.
>
> </details>

Avec $k$ chiffres, on numérote $2^k$ mots ; pour $N$ mots, il en faut donc

$$\left\lceil \log_2 N \right\rceil \quad \text{bits par mot,}$$

où $\lceil \cdot \rceil$ arrondit à l'entier supérieur. Un livre pour enfants au vocabulaire minuscule coûte moins par mot qu'un roman de plusieurs milliers de mots différents : plus le vocabulaire est grand, plus chaque mot coûte cher.

Deux leçons. D'abord, il vaut mieux numéroter les mots **du texte envoyé** que tous les mots de la langue : la liste, partagée à l'avance, est un contexte global commun. Ensuite, $\log_2 N$ (6,64 pour 100 mots) est l'**information** d'un mot tiré uniformément parmi $N$ ; $\lceil \log_2 N \rceil$ (7) est la **longueur d'un code**, qui doit être un nombre entier de chiffres.

## 6.6 · Les codes adaptatifs ⏩

Un code de longueur fixe traite tous les mots pareil. Or certains reviennent bien plus souvent que d'autres. Un **code adaptatif**, ou **code à longueur variable**, donne des mots de code **courts** aux symboles **fréquents** et des mots longs aux symboles rares : en moyenne, le message raccourcit.

Le code **Morse** en est l'exemple historique. Chaque lettre est une suite de points (brefs) et de traits (longs) : E est un seul point, T un seul trait, et les lettres rares (J, Q, Z) ont quatre symboles. Alfred Vail, l'associé de Samuel Morse, aurait estimé les fréquences des lettres en comptant les caractères en plomb dans les casses d'un imprimeur : plus une lettre servait, plus la casse en contenait (l'histoire exacte est dans l'annexe repliée en fin de fiche). Pour simplifier les comptes, on donne ici la même durée au point et au trait (deux tons différents) : la durée d'une lettre ne dépend plus que de son nombre de symboles, et on la compare à un code de longueur fixe de 5 symboles par lettre ($2^5 = 32 \ge 26$).

![Le mot WATSON avec un code fixe de 5 symboles par lettre, et en Morse : 14 points et traits, mais 5 silences pour séparer les 6 lettres](figures/morse_fixe.png)

*À regarder : les cases hachurées. Sans elles, le Morse ne se lit pas ; le code fixe, lui, se lit 5 par 5.*

> ⚠️ **Piège classique — le Morse a besoin de ses silences** — Sans le silence entre deux lettres, le Morse est ambigu : `· · ·` peut se lire S, EEE, EI ou IE. Ce silence est un **troisième symbole**, qu'une comparaison « points et traits contre bits » oublie, alors que le code fixe n'a besoin d'aucun séparateur. En comptant les silences, l'avantage du Morse fond (✏️ 6.4, 🔬 6.24). Au passage : on dit **code à longueur variable** (*variable-length code*) ; « débit variable » (*variable bitrate*) désigne autre chose, en audio et en vidéo.

> 🧮 **Rappel maths — codes préfixes, arbre binaire et inégalité de Kraft** — Un code est **préfixe** (*prefix code*) quand aucun mot de code n'est le début d'un autre. On peut alors lire une suite de bits sans séparateur : dès que les bits lus forment un mot de code, c'est le bon. Exemple : `{a: 0, b: 10, c: 11}` est préfixe, et `0101100` se lit sans hésitation `a b c a a`. Un code préfixe binaire se dessine comme un **arbre** : depuis la racine, on descend à gauche pour un 0, à droite pour un 1, et chaque symbole est une **feuille** ; son mot de code est le chemin qui y mène. Les longueurs $\ell_i$ des mots d'un code préfixe vérifient toujours l'**inégalité de Kraft** : $\sum_i 2^{-\ell_i} \le 1$ (les « parts » de l'arbre occupées par les feuilles ne dépassent pas le tout) ; réciproquement, des longueurs qui la vérifient peuvent toujours être réalisées par un code préfixe. Un code est **complet**, sans branche inutilisée, quand la somme vaut exactement 1.

### Le code de Huffman

Le code de Huffman (1952) est le meilleur code préfixe symbole par symbole, et son algorithme tient en une phrase : **fusionne les deux groupes les moins probables, et recommence** jusqu'à n'en avoir plus qu'un.

> ✋ **Arrête-toi — la première fusion** — Quatre symboles ont les probabilités 0,5, 0,2, 0,2 et 0,1. Quels deux groupes fusionnes-tu en premier ? Et à la fin, le symbole à 0,5 aura-t-il le mot de code le plus court, le plus long, ou comme les autres ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> D'abord 0,2 et 0,1 (le groupe vaut 0,3), puis 0,2 et 0,3 (0,5), puis les deux groupes de 0,5. Le symbole à 0,5 n'est fusionné qu'à la toute fin : son mot de code n'a qu'**un** bit (les autres en ont 2, 3 et 3 ; longueur moyenne 1,8 bit).
>
> </details>

![Six symboles de probabilités 0,32 à 0,05 dans une file triée ; à chaque étape, les deux groupes les moins probables s'allument, fusionnent en un nœud marqué de leur somme, qui retourne dans la file ; à la fin, les bits 0 et 1 se posent sur les branches et chaque feuille reçoit son mot de code](figures/anim_huffman.gif)

*Regarde la file du haut : à chaque tour, ce sont toujours ses deux premières cases qui disparaissent, et le nœud créé y revient à sa place triée ; les bits n'arrivent qu'à la fin. — [version fixe](figures/anim_huffman.png) · [pas à pas](figures/anim_huffman_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

1. Au départ, chaque symbole forme un groupe, avec sa probabilité.
2. Retire les deux groupes les moins probables ; donne un `0` de plus, au début, aux mots de code des symboles du premier, et un `1` à ceux du second ; remets dans la liste un groupe qui les réunit, de probabilité la somme des deux.
3. Quand il ne reste qu'un groupe, chaque symbole a son mot de code.

Les fusions dessinent un arbre, construit des feuilles vers la racine. Le résultat est un code préfixe et complet, et aucun code préfixe symbole par symbole n'a une longueur moyenne $\bar{L} = \sum_i p_i \cdot \ell_i$ plus courte. Quand deux probabilités sont égales, on peut fusionner dans un ordre ou dans l'autre : les codes diffèrent, leur longueur moyenne non. En Python, une file de priorité (`heapq`, 0A) donne à chaque étape les deux groupes les moins probables (🔨 6.23).

*Mini-exemple* (l'animation) : six symboles de probabilités 0,32, 0,26, 0,17, 0,12, 0,08 et 0,05. Les fusions successives donnent les longueurs 2, 2, 2, 3, 4 et 4 : $\bar{L} = 2{,}38$ bits par symbole, contre 3 pour un code fixe, et une entropie (§6.7) de 2,34 bits.

> ⚠️ **Piège classique — « le plus court possible, sans répétition » ne suffit pas** — Donner aux symboles, du plus probable au moins probable, les motifs 0, 1, 00, 01, 10… est tentant : ils sont courts et tous différents. Mais on ne sait plus où commence chaque mot (`0 1 0` : trois symboles, ou « 01 » puis « 0 » ?). Il faut un code **préfixe** (ou des séparateurs, comme les silences du Morse). L'algorithme de Huffman garantit à la fois le préfixe et la longueur moyenne la plus courte.

## 6.7 · L'entropie ⏩

Tirons un symbole au hasard selon une distribution $p$. Avant de le voir, combien d'information pouvons-nous espérer ?

> ✋ **Arrête-toi — une source qui dit presque toujours oui** — Une source émet « oui » trois fois sur quatre et « non » une fois sur quatre. En moyenne, par message, apporte-t-elle plus ou moins d'un bit (une pièce équilibrée) ? Encadre : moins de 0,5 bit, entre 0,5 et 1, ou plus de 1 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Entre 0,5 et 1 : « oui » (probabilité $\frac{3}{4}$) apporte 0,415 bit, « non » 2 bits ; la moyenne pondérée vaut $0{,}75 \times 0{,}415 + 0{,}25 \times 2 \approx 0{,}81$ bit. Moins qu'une pièce équilibrée, puisqu'on devine « oui » trois fois sur quatre.
>
> </details>

Chaque issue $i$ apporte $-\log_2 p_i$ bits, et arrive avec la probabilité $p_i$ : la moyenne, c'est-à-dire l'**espérance** de la surprise (ch. 2), s'appelle l'**entropie** (ou entropie de Shannon) :

$$H(p) = -\sum_{i=1}^{n} p_i \log_2 p_i \quad \text{bits,}$$

avec la convention $0 \log_2 0 = 0$ : une issue impossible n'ajoute rien. Trois lectures de ce même nombre :
- la **surprise moyenne** d'un tirage ;
- l'**incertitude** avant le tirage : 0 quand on sait déjà, maximale quand tout est possible ;
- le **nombre moyen de bits par symbole** du meilleur code : aucun code ne descend en moyenne sous $H(p)$, et le code de Huffman vérifie $H(p) \le \bar{L} < H(p) + 1$ (c'est le théorème du codage de source de Shannon). En codant des **blocs** de symboles plutôt que les symboles un par un, on se rapproche encore de l'entropie par symbole ; pour un texte, dont les lettres dépendent les unes des autres, des blocs descendent même sous l'entropie des lettres prises isolément (au-delà du livre (2), 🏆 6.27).

Ses valeurs extrêmes : $H(p) = 0$ si et seulement si une issue est **certaine** ; $H(p) \le \log_2 n$ pour $n$ issues, avec égalité pour la loi **uniforme** (∂ 6.8). Pour une pièce de probabilité $p$, l'entropie vaut $-p \log_2 p - (1 - p) \log_2 (1 - p)$ : 1 bit pour $p = \frac{1}{2}$, et presque rien pour une pièce très truquée (figure du §6.4, à droite ; tu la manipules dans le notebook, avant 6.12). Avec trois mots équiprobables, on aurait $\log_2 3 \approx 1{,}58$ bit.

L'entropie se lit aussi comme le **jeu de questions** du §6.4 : avec la meilleure stratégie, le nombre moyen de questions oui/non pour deviner l'issue tirée est proche de $H(p)$, et il lui est égal quand toutes les probabilités sont des puissances de $\frac{1}{2}$ (🗣️ 6.9).

> ⚠️ **Piège classique — l'entropie est une propriété de la distribution** — On lit parfois que l'entropie dépend « du message et de la distribution ». Non : $H(p)$ ne dépend que de $p$. Ce qui dépend du message, c'est le **coût** de son envoi avec un code donné (sa longueur en bits) ou l'information qu'il apporte. Quand on estime $p$ à partir d'un texte (les fréquences de ses lettres, 🔨 6.13), on mesure l'entropie de **cette** distribution estimée : changer d'alphabet change la distribution, donc l'entropie (🔮 6.14).

> ⚠️ **Piège classique — entropie et organisation : un faux ami** — Rapprocher l'entropie de l'« organisation » d'un système, comme si plus de structure voulait dire plus d'information, est un contresens pour l'entropie de Shannon : une **source** très structurée est **prévisible**, donc d'entropie **faible** ; une source désordonnée, où tout est également possible, a l'entropie maximale. Le lien avec la physique va dans ce sens (l'entropie thermodynamique mesure aussi un « désordre », avec une formule de même forme, celle de Gibbs). Ce que l'on sait déjà d'une source se mesure plutôt par l'écart $\log_2 n - H(p)$ à l'entropie maximale, que Shannon rapporte à $\log_2 n$ pour définir sa **redondance** (∂ 6.8).

## 6.8 · La cross-entropy ⏩

### Deux codes adaptatifs

Construisons deux codes de mots, l'un réglé sur les fréquences des mots d'un roman de pirates, l'autre sur celles d'un roman du Mississippi. Les deux puisent dans le même anglais, mais pas avec les mêmes fréquences : les mots les plus courants se ressemblent, puis les listes divergent, et chaque livre a ses mots propres. Pour qu'un code puisse envoyer **les deux** livres, on ajoute à chacun une occurrence de chaque mot de l'autre livre qui lui manque : aucun mot n'a alors une probabilité nulle. C'est un **lissage** (plus bas).

### Mélanger les codes

On mesure ensuite le **taux de compression** (*compression ratio*) : le nombre de bits envoyés avec le code adaptatif, divisé par le nombre de bits du code de longueur fixe. Sous 1, on gagne ; à 0,5, le message est deux fois plus court. Sans surprise, chaque livre coûte moins cher avec **son** code qu'avec celui de l'autre ; reste à chiffrer cet écart.

> ✋ **Arrête-toi — un jour sec avec le code de la pluie** — Dans une ville sèche, le temps suit $p$ = (sec 0,8 ; bruine 0,15 ; averse 0,04 ; orage 0,01). On l'envoie avec le code idéal d'une ville pluvieuse, $q$ = (0,3 ; 0,3 ; 0,25 ; 0,15), où chaque issue coûte $-\log_2 q_i$ bits. Combien coûte un jour « sec » ? Un jour « orage » ? Lequel des deux pèse le plus dans la facture moyenne de la ville sèche ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> « sec » : $-\log_2 0{,}3 \approx 1{,}74$ bit ; « orage » : $-\log_2 0{,}15 \approx 2{,}74$ bits. L'orage coûte plus cher à l'unité, mais le jour sec revient 80 fois sur 100 : il pèse $0{,}8 \times 1{,}74 \approx 1{,}39$ bit dans la moyenne, l'orage $0{,}01 \times 2{,}74 \approx 0{,}03$. La facture se pondère par la fréquence **dans les données**.
>
> </details>

La formule qui donne ce coût moyen est la **cross-entropy** (*entropie croisée*). Si les données suivent la distribution $p$ et que le code est idéal pour $q$, un symbole $i$ coûte $-\log_2 q_i$ bits (son mot de code a cette longueur idéale), et il arrive avec la fréquence $p_i$ :

$$H(p, q) = -\sum_{i} p_i \log_2 q_i \quad \text{bits par symbole.}$$

Elle vérifie toujours $H(p, q) \ge H(p)$, avec égalité seulement si $q = p$ (∂ 6.7) : aucun code ne bat le code fait pour les vraies fréquences. Et elle devient **infinie** si $q_i = 0$ pour une issue que $p$ produit : un code qui n'a rien prévu pour un symbole ne peut pas l'envoyer (🐛 6.17).

*Mini-exemple* (les deux villes) : le temps de la ville sèche coûte $H(p) \approx 0{,}92$ bit par jour avec son propre code, mais $H(p, q) \approx 1{,}76$ bit avec le code de la ville pluvieuse. Tu manipules $q$ dans le notebook, avant 6.16 : la cross-entropy est minimale, et vaut $H(p)$, quand le code colle aux données.

**Probabilités nulles et lissage de Laplace.** Une distribution estimée en comptant donne la probabilité 0 à tout ce qui n'a jamais été vu. Le **lissage de Laplace** (*Laplace smoothing*) ajoute un pseudo-compte $\alpha$ (souvent 1) à chaque élément d'un vocabulaire de $V$ éléments : $\hat p_i = \frac{n_i + \alpha}{n + \alpha V}$, où $n_i$ est le compte de l'élément $i$ et $n$ le total. Plus rien n'est impossible, et les éléments fréquents ne changent presque pas. Reste à choisir **quelle** distribution lisser, celle des données ou celle du code : c'est la question du 🐛 6.17.

En machine learning, la cross-entropy est la **loss** de la classification : pour un exemple de classe $y$, la « vraie » distribution $p$ met toute sa masse sur $y$ (un vecteur *one-hot*), et le modèle prédit des probabilités $q$. Alors $H(p, q) = -\log q_y$ : la surprise du modèle devant la bonne réponse. La moyenne sur les exemples est la **log loss** (au-delà du livre (1)), que tu écris dès ce chapitre (🔨 6.22).

## 6.9 · La divergence KL ⏩

Combien coûte, **en plus**, le mauvais code ?

> ✋ **Arrête-toi — dans quel sens coûte-t-il le plus ?** — Sans rien calculer : le surcoût est-il plus grand quand la ville sèche emprunte le code de la ville pluvieuse, ou quand la ville pluvieuse emprunte le code de la ville sèche ? Pense à qui rencontre **souvent** des issues que l'autre code juge **rares**.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Dans le second sens : la ville pluvieuse a souvent des averses et des orages (0,25 et 0,15), que le code de la ville sèche paie 4,6 et 6,6 bits ; la ville sèche n'a presque que des jours secs, que le code pluvieux paie 1,74 bit au lieu de 0,32. Surcoût : 0,84 bit par jour dans le premier sens, 1,12 dans le second.
>
> </details>

La différence entre la cross-entropy et l'entropie s'appelle la **divergence de Kullback-Leibler** (KL), du nom des deux statisticiens qui l'ont introduite en 1951 :

$$\mathrm{KL}(p \parallel q) = H(p, q) - H(p) = \sum_i p_i \log_2 \frac{p_i}{q_i}.$$

On la trouve aussi sous les noms d'**entropie relative**, de gain d'information (*information gain* ; celui des arbres de décision, au ch. 13, en est une moyenne) ou d'information de discrimination. Ses propriétés :
- elle est **positive ou nulle**, et nulle seulement si $q = p$ (∂ 6.7) ;
- elle est **infinie** si $q$ juge impossible ce que $p$ produit ;
- elle n'est **pas symétrique** : en général $\mathrm{KL}(p \parallel q) \ne \mathrm{KL}(q \parallel p)$, car chaque écart est pondéré par la fréquence dans la **première** distribution, celle des données. Ce n'est donc pas une distance : on dit une *divergence*.

![À gauche, deux distributions du temps qu'il fait ; à droite, le terme de chaque issue dans les deux KL : leurs sommes diffèrent](figures/cross_entropie.png)

*À regarder, à droite : les barres orange des averses et des orages, qui font presque toute la différence entre les deux sens.*

> ⚠️ **Piège classique — l'ordre des arguments** — Écrire $\mathrm{KL}(q \parallel p)$ pour l'envoi des données $p$ avec le code $q$ inverse le sens : c'est l'envoi **inverse**, $q$ avec le code de $p$, qui a un autre coût. Retiens : $\mathrm{KL}(\text{données} \parallel \text{code})$, comme $H(\text{données}, \text{code})$ ; dans `mylearn.info`, `kl_divergence(p, q)` dans cet ordre (🔬 6.18).

**Une divergence symétrique : Jensen-Shannon.** Pour comparer deux distributions sans privilégier l'une, on les compare toutes deux à leur **mélange** $m = \frac{p + q}{2}$ : $\mathrm{JS}(p, q) = \frac{1}{2}\mathrm{KL}(p \parallel m) + \frac{1}{2}\mathrm{KL}(q \parallel m)$. Elle est symétrique, toujours finie (le mélange n'est jamais nul là où $p$ ou $q$ ne l'est pas), et vaut au plus 1 bit, atteint quand $p$ et $q$ n'ont aucune issue en commun. Sa racine carrée est une vraie distance : c'est ce que renvoie `scipy.spatial.distance.jensenshannon`. Tu la retrouveras avec les GAN (ch. 27).

> 🕰️ **Mise à jour (2026) — la KL aujourd'hui** — **En 2018 :** la KL se présentait comme le surcoût d'un code inadapté. · **Aujourd'hui :** c'est l'une des quantités les plus utilisées du deep learning. Entraîner $q$ par maximum de vraisemblance, c'est minimiser $\mathrm{KL}(p_{\text{données}} \parallel q)$ (∂ 6.7) ; le **VAE** (ch. 25) ajoute une KL vers un prior gaussien ; la **distillation** copie les probabilités adoucies d'un grand modèle ; l'alignement des LLM (**RLHF**, **DPO**) pénalise la KL au modèle de départ, prise dans l'autre sens, $\mathrm{KL}(q_{\text{modèle}} \parallel p_{\text{référence}})$. · **Faut-il quand même l'apprendre ?** Oui : savoir lire $\mathrm{KL}(p \parallel q)$, dans quel sens et pourquoi, ouvre toutes ces méthodes.
> <details><summary>Détails et sources</summary>
>
> Le VAE (Kingma et Welling, 2013) ajoute à sa loss une KL entre la distribution que l'encodeur donne au code latent et un prior gaussien. La distillation (Hinton, Vinyals et Dean, 2015) utilise une cross-entropy avec des cibles « adoucies » par une température, souvent ajoutée à celle des vraies classes, donc, à une constante près, une KL. Le RLHF (Ouyang et coll., 2022) ajoute à la récompense une pénalité de KL par token entre le modèle entraîné et le modèle de départ ; DPO (Rafailov et coll., 2023) résout ce même problème contraint par la KL sans apprentissage par renforcement et sans générer de textes pendant l'entraînement. Dans les deux cas, la KL est estimée sur les textes que le modèle génère lui-même, et elle punit surtout le modèle quand il produit ce que la référence juge très improbable. *Sources :* D. P. Kingma et M. Welling, « Auto-Encoding Variational Bayes » ([arXiv:1312.6114](https://arxiv.org/abs/1312.6114)) ; G. Hinton, O. Vinyals et J. Dean, « Distilling the Knowledge in a Neural Network » ([arXiv:1503.02531](https://arxiv.org/abs/1503.02531)) ; L. Ouyang et coll., « Training language models to follow instructions with human feedback » ([arXiv:2203.02155](https://arxiv.org/abs/2203.02155), section 3.5) ; R. Rafailov et coll., « Direct Preference Optimization » ([arXiv:2305.18290](https://arxiv.org/abs/2305.18290)).
>
> </details>

## 6.10 · Bits, nats, log loss et perplexité

**Bits ou nats.** Ce chapitre compte en bits ($\log_2$). Les bibliothèques de machine learning comptent en **nats** ($\ln$), plus commodes à dériver : une cross-entropy de $L$ nats vaut $\frac{L}{\ln 2} \approx 1{,}443 \cdot L$ bits. Rien d'autre ne change : les mêmes formules, une autre unité.

> 🕰️ **Mise à jour (2026) — l'unité des losses** — **En 2018 :** tout se mesurait en bits. · **Aujourd'hui :** `torch.nn.CrossEntropyLoss` attend des **logits** (des scores quelconques) et calcule $-\ln \mathrm{softmax}(\text{logits})_ y$, en nats ; elle accepte aussi des probabilités comme cibles et un *label smoothing*. `sklearn.metrics.log_loss` utilise aussi $\ln$, et coupe les probabilités à $[\varepsilon ; 1 - \varepsilon]$ : jamais de loss infinie. · **Faut-il quand même l'apprendre ?** Oui : mêmes quantités, et les bits restent l'unité de la compression ; il suffit de convertir (🔨 6.22, 📈 6.20).
> <details><summary>Sources</summary>
>
> [Documentation de `torch.nn.CrossEntropyLoss` (PyTorch 2.11)](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html) ; [documentation de `sklearn.metrics.log_loss` (scikit-learn 1.6)](https://scikit-learn.org/1.6/modules/generated/sklearn.metrics.log_loss.html) ($\varepsilon$ : la précision machine).
>
> </details>

**La log loss.** Pour $n$ exemples de vraies classes $y_1, \ldots, y_n$, et des probabilités prédites $\hat p_{i, k}$ :

$$\text{log loss} = -\frac{1}{n} \sum_{i=1}^{n} \ln \hat p_{i, y_i},$$

la moyenne des surprises du modèle devant la bonne réponse. En binaire, avec $\hat p_i$ la probabilité de la classe 1, le terme de l'exemple $i$ est $-\left[y_i \ln \hat p_i + (1 - y_i) \ln (1 - \hat p_i)\right]$. *Mini-exemple* : un modèle qui donnait 0,7 à la bonne classe paie $-\ln 0{,}7 \approx 0{,}357$ nat, soit 0,515 bit ; s'il lui donnait 0,01, il paierait 4,6 nats. Pourquoi cette loss plutôt qu'une autre (💼 E1) ? Elle punit très fort les erreurs **sûres d'elles** ; elle est minimale quand les probabilités prédites sont les vraies, ce qui pousse le modèle à être bien calibré (ch. 3) ; elle est lisse et donne des gradients utiles : avec une softmax en sortie, le gradient de la loss par rapport aux scores qui entrent dans la softmax (les *logits*) vaut simplement $q - p$, l'écart entre les probabilités prédites et la cible (ch. 18 et 20) ; et la minimiser revient à maximiser la vraisemblance des données.

**La perplexité.** Avant la formule, une conversion de tête.

> ✋ **Arrête-toi — une loss en nats** — Un modèle de langage a une loss moyenne de 1,386 nat par token (c'est $\ln 4$). Combien de bits par token ? Et si tu devais dire « il hésite comme entre $k$ tokens équiprobables », que vaut $k$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $1{,}386 / \ln 2 = 2$ bits ; et $k = e^{1{,}386} = 2^2 = 4$ : c'est sa **perplexité**. Deux questions oui/non par token, quatre choix équivalents.
>
> </details>

![Une seule échelle verticale graduée trois fois : en nats, en bits et en perplexité, avec les repères d'une pièce, d'un dé, de 27 symboles équiprobables et de l'anglais lu avec un long contexte](figures/echelle_perplexite.png)

*À regarder : les trois graduations ne sont qu'une seule grandeur ; monter d'un bit double la perplexité.*

Pour un modèle qui a donné les probabilités $q_1, \ldots, q_n$ aux tokens réellement observés,

$$\text{perplexité} = \exp\left(-\frac{1}{n}\sum_{t=1}^{n} \ln q_t\right) = 2^{\text{cross-entropy en bits}}.$$

Elle ne dépend pas de la base choisie, et se lit comme un **nombre de choix équivalent** : un modèle qui hésite uniformément entre $V$ tokens a une perplexité de $V$ ; un modèle parfait, de 1. *Mini-exemple* : un modèle qui donne $\frac{1}{6}$ à chaque face d'un dé, jugé sur des lancers, a une perplexité de 6. Plus elle est basse, mieux le modèle prédit.

> 🕰️ **Mise à jour (2026) — la loss et la perplexité des LLM** — **En 2018 :** des codes adaptés à un livre, et la cross-entropy entre deux livres. · **Aujourd'hui :** un modèle de langage est entraîné à minimiser exactement cela, la cross-entropy du **token suivant**, sur des milliers de milliards de tokens ; sa perplexité est l'exponentielle de cette loss moyenne. Les tokens sont des **sous-mots** appris par un algorithme comme BPE : le *tokenizer* de GPT-2 en connaît 50 257, et le découpage influe directement sur la perplexité. · **Faut-il quand même l'apprendre ?** Oui : c'est la même idée, appliquée aux tokens ; tu la retrouveras aux chapitres bonus (B2 à B4).
> <details><summary>Sources</summary>
>
> La documentation de Hugging Face rappelle qu'il faut tenir compte du tokenizer pour comparer deux modèles ; le plus sûr est de garder le même, ou de ramener la loss à des bits par caractère. [Hugging Face, « Perplexity of fixed-length models »](https://huggingface.co/docs/transformers/perplexity) ; [documentation du modèle GPT-2 (`vocab_size` = 50 257, BPE au niveau des octets)](https://huggingface.co/docs/transformers/model_doc/gpt2).
>
> </details>

## 6.11 · Le contexte réduit la surprise

Le §6.2 distinguait le contexte global et le contexte local. L'entropie de la distribution des lettres ne voit que le global : elle suppose chaque lettre tirée **indépendamment** des autres. Or, en français, après un « q » vient presque toujours un « u ». Tenir compte du contexte local réduit la surprise, donc le nombre de bits nécessaires.

![Sur la seconde moitié des lettres de Verne, ce que le contexte fait gagner, en bits par lettre, à des modèles appris sur la première moitié](figures/contexte.png)

*À regarder : la première lettre de contexte fait gagner le plus ; chaque lettre de plus gagne moins, et demande plus de texte pour être apprise.*

> 🧮 **Rappel maths — entropie conditionnelle et bigrammes** — Un **bigramme** est une paire de lettres consécutives. En comptant les paires d'un texte, on estime $P(b \mid a)$, la probabilité que la lettre $b$ suive la lettre $a$ (une probabilité conditionnelle, ch. 3) : pour chaque lettre $a$, on compte les lettres qui la suivent, puis on normalise (avec un lissage). L'**entropie conditionnelle** (*conditional entropy*) $H(X_t \mid X_{t-1}) = -\sum_{a, b} P(a, b) \log_2 P(b \mid a)$ est la surprise moyenne d'une lettre **quand on connaît la précédente**. Elle vérifie toujours $H(X_t \mid X_{t-1}) \le H(X_t)$ : en moyenne, savoir plus ne rend jamais moins sûr. Un **modèle bigramme** prédit chaque lettre avec $P(\cdot \mid \text{lettre précédente})$ ; un trigramme, avec les deux précédentes. On juge ces modèles comme tout modèle, sur un texte qu'ils n'ont pas vu (ch. 8) : leur surprise moyenne est une cross-entropy (🔬 6.26).

> 🧮 **Rappel outil — la compression sans perte avec `zlib`** — Le module `zlib` de la bibliothèque standard comprime **sans perte** : `zlib.compress(data, 9)` prend des **octets** (`texte.encode("utf-8")`) et renvoie des octets, au niveau 9, le plus fort ; `zlib.decompress` redonne exactement les données d'origine. Son algorithme, DEFLATE (celui des fichiers `.zip` et `.gz`), remplace chaque suite déjà vue par une courte référence en arrière (« recopie 12 caractères pris 340 positions plus tôt »), puis code le tout avec des codes de Huffman. Pour comparer à une entropie : $8 \times$ `len(zlib.compress(…))` divisé par le nombre de caractères donne des bits par caractère (📦 6.19).

**Combien d'information dans l'anglais ?** Shannon a posé la question en 1951. En faisant deviner à des lecteurs la lettre suivante d'un texte, il a estimé qu'avec un long contexte (jusqu'à 100 lettres), l'anglais imprimé ne porte qu'entre 0,6 et 1,3 bit par lettre, bien moins que l'entropie des lettres prises une à une (que tu mesures en 🔮 6.14) : la langue est très **redondante**, et c'est ce qui la rend compressible.

> 🕰️ **Mise à jour (2026) — prédire, c'est compresser** — **En 2018 :** Huffman était l'aboutissement des codes adaptatifs. · **Aujourd'hui :** il perd jusqu'à un bit par symbole (longueurs entières). Le **codage arithmétique** et les systèmes **ANS** codent le message entier à un coût presque égal à sa surprise totale, et font de **n'importe quel modèle de prédiction** un compresseur : chaque symbole coûte $-\log_2$ de la probabilité que le modèle lui donnait ; un grand modèle de langage comprime ainsi images et sons mieux que PNG et FLAC, hors taille du modèle. · **Faut-il quand même l'apprendre ?** Oui : Huffman reste dans zstd, Brotli et DEFLATE, et montre la limite à viser : l'entropie.
> <details><summary>Détails et sources</summary>
>
> zstd utilise des codes de Huffman pour les littéraux et FSE, une variante d'ANS, pour les longueurs et les distances des répétitions ; Brotli garde des codes de Huffman, avec une modélisation de contexte. Delétang et ses coauteurs (ICLR 2024) ont comprimé, avec le modèle de langage Chinchilla 70B, des morceaux d'images d'ImageNet à 43,4 % de leur taille et des extraits sonores de LibriSpeech à 16,4 %, mieux que PNG (58,5 %) et FLAC (30,3 %) ; ce sont les chiffres du résumé de l'article, dont le tableau 1 donne 48,0 % et 21,0 %. Mais si l'on compte la taille du modèle dans le fichier comprimé (140 Go), l'avantage disparaît sur leurs datasets d'un gigaoctet. *Sources :* G. Delétang et coll., « Language Modeling Is Compression », ICLR 2024 ([arXiv:2309.10668](https://arxiv.org/abs/2309.10668)) ; [RFC 8878 (Zstandard)](https://datatracker.ietf.org/doc/html/rfc8878) ; [RFC 7932 (Brotli)](https://datatracker.ietf.org/doc/html/rfc7932).
>
> </details>

## Les pièges classiques ⚠️ (récapitulatif)

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| confondre information et sens | « un message important apporte beaucoup de bits » | l'information dépend de la **probabilité** du message |
| oublier le signe moins | $\log_2 \frac{1}{8} = -3$ « bits » | $I = -\log_2 p \ge 0$ |
| mélanger les bases | `np.exp` d'une moyenne de $\log_2$ | bits avec $\log_2$ et $2^x$ ; nats avec $\ln$ et $e^x$ |
| prendre $\log_2 N$ pour une longueur de code | « 100 mots : 6,64 bits par mot » | un code fixe a $\lceil \log_2 N \rceil$ bits |
| oublier les séparateurs du Morse | comparer des points et des traits à des bits | compter les silences, ou utiliser un code préfixe |
| calculer $0 \times \log 0$ | `p * np.log2(p)` donne `nan` pour $p = 0$ | ne sommer que sur $p_i > 0$ |
| comparer une somme de flottants à 1 avec `==` | `[0.6, 0.3, 0.1]` refusée | une tolérance : `abs(p.sum() - 1) <= 1e-6` |
| inverser les arguments de la KL | `kl(code, données)` | $\mathrm{KL}(\text{données} \parallel \text{code})$ |
| une probabilité nulle | cross-entropy infinie (🐛 6.17) | un lissage de Laplace, au bon endroit (🐛 6.17) |
| comparer des perplexités de tokenizers différents | « mon modèle à 15 bat le leur à 20 » | même tokenizer, mêmes données |
| juger un modèle sur ses données d'entraînement | un modèle de 4-grammes évalué sur le texte qui l'a construit : il paraît bien meilleur qu'il n'est | un texte qu'il n'a pas vu (ch. 8) |

## Liens avec les autres chapitres 🔗

- **0A** : `Counter` pour compter, `heapq` pour la file de priorité de Huffman, la récursivité pour parcourir un arbre.
- **0B** : logarithmes, changement de base, bits et nats.
- **Ch. 1** : Holmes et Verne, et les fréquences des lettres (1.11), reprises en 6.13 et 6.14.
- **Ch. 2** : distribution, espérance (l'entropie est une espérance), loi catégorielle.
- **Ch. 3** : indépendance (l'information s'additionne), probabilité conditionnelle (les bigrammes), calibration et score de Brier, à comparer avec la log loss.
- **Ch. 4** : le prior, une partie du contexte global ; les log-probabilités, qui sont des surprises au signe près.
- **Ch. 5** : le pas de descente, proportionnel à la pente (🔁 6.R1) : c'est ainsi qu'on minimisera la cross-entropy.
- **Ch. 8 et 9** : évaluer un modèle sur des données non vues ; la courbe de validation qui remonte (📈 6.20).
- **Ch. 13** : l'entropie choisit les questions d'un arbre de décision (gain d'information) ; Naïve Bayes sur Holmes et Verne.
- **Ch. 18 et 20** : la cross-entropy comme loss d'un réseau, et sa dérivée.
- **Ch. 22, B2, B3, B4** : modèles de langage, tokens et perplexité.
- **Ch. 25** : la KL du VAE. **Ch. 27** : la divergence de Jensen-Shannon des GAN.
- **Mini-projet de la partie I** : un détecteur de langue anglais / français, fondé sur des distributions de lettres lissées.

## Guide de lecture et de travail

**Lecture.** Les sections marquées ⏩ sont celles du **parcours rapide** (§6.3 à §6.9) ; les autres parcours lisent toute la fiche. Refais chaque mini-exemple sur papier, et réponds à chaque ✋ avant de déplier sa réponse.

**Parcours rapide.** Les quiz Q1 à Q3, Q6, Q8 et Q10 à Q12, les trois rappels, les exercices papier 6.1, 6.3 et 6.5, l'oral 6.9, puis, dans le notebook, la surprise et l'entropie (6.12), les distributions (6.13), la cross-entropy et la KL (6.16), le français envoyé avec le code de l'anglais (6.18), la courbe de loss (6.20), la perplexité et la log loss (6.22), sans oublier les quatre questions d'entretien. **Parcours maths** : les quiz Q5, Q8 et Q11, les rappels, tous les exercices papier (6.1 à 6.8), l'estimation 6.10 et, dans le notebook, 6.12, 6.13, 6.16, 6.20, 6.22 à 6.24 et 6.26. **Parcours code** : tout le notebook (6.12 à 6.27), sauf la lecture 6.20. La liste exacte est dans `docs/PARCOURS.md`.

## Pour aller plus loin

- C. E. Shannon, [« A Mathematical Theory of Communication »](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948, réimpression en accès libre) : l'introduction et la figure 1 se lisent sans maths avancées (📄 6.11).
- C. Olah, [« Visual Information Theory »](https://colah.github.io/posts/2015-09-Visual-Information/) (2015) : entropie, cross-entropy et KL dessinées comme des longueurs de code ; la meilleure introduction visuelle.
- 3Blue1Brown, [« Solving Wordle using information theory »](https://www.3blue1brown.com/lessons/wordle) : l'entropie comme nombre moyen de bits gagnés par une question, sur un jeu de devinettes.
- D. MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/mackay/itila/book.html) (Cambridge University Press, 2003, lisible gratuitement à l'écran) : l'ouvrage de référence qui relie information, compression et apprentissage.
- Hugging Face, [« Perplexity of fixed-length models »](https://huggingface.co/docs/transformers/perplexity) : calculer la perplexité d'un vrai modèle de langage.

<details>
<summary>📖 Si tu lis Glassner — chapitre 6 (vol. 1, p. 231-264)</summary>

**Correspondance.** Les numéros de sections de la fiche sont ceux du livre (§6.1 « Why This Chapter Is Here » à §6.9 « Kullback-Leibler Divergence ») ; le livre n'écrit aucune formule, et les deux sections « au-delà du livre », le code de Huffman et l'encadré sur Kraft n'existent que dans la fiche. Le chapitre est court (34 pages) et très intuitif : surprise, codes, livres que l'on envoie mot à mot. Ses exemples : l'échelle de surprise de 0 à 100 et le premier mot d'un SMS (§6.2) ; « green stapler » et le numéro de série (§6.4) ; *Green Eggs and Ham* (50 mots) contre *Treasure Island* (10 700 mots) (§6.5) ; le Morse d'Alfred Vail et les casses d'imprimerie, « Squire Trelawney » en 75 symboles contre 37, un rapport d'environ 42 % sur tout *Treasure Island* (§6.6 ; sur Holmes, tu mesures un rapport plus proche de la moitié, 🔬 6.24) ; « rhubarb » 0,25 et « sassafras » 0,75 (§6.7 : le ✋ de la fiche, avec « oui » et « non ») ; les deux codes de *Treasure Island* et de *Huckleberry Finn*, un mot de marin dans l'un, un mot du Mississippi dans l'autre, et environ 0,29 bit par mot de surcoût dans un sens, 0,5 dans l'autre (§6.8, §6.9) ; les figures 6.6-6.7 (fréquences des lettres, 🎨 6.15), 6.8-6.10 (code fixe contre Morse, ✏️ 6.4), 6.12-6.13 (les 25 mots les plus fréquents, 🔨 6.13), 6.14-6.16 (taux de compression, 🔬 6.18, 6.24).

**Le Morse, d'après le livre et d'après l'histoire.** Le livre attribue à Alfred Vail (vers 1844) le choix des codes des lettres, estimés par les casses d'un imprimeur, et lui reproche quelques erreurs, comme un O plus long que le M. Mais le code de Vail, le Morse américain, écrivait O avec deux points, plus court que M ; le Morse d'aujourd'hui, celui de ✏️ 6.4, est le Morse international, issu de la révision de F. C. Gerke (1848) et adopté en Europe en 1865 ; c'est ce code de 1865 qui donne à O ses trois traits, repris d'un code de Steinheil.

**Le livre, corrigé.**

> ⚠️ **Le livre, corrigé — une construction à oublier** — §6.2 : le livre envisage d'abord de donner une note de surprise à chaque mot du dictionnaire, de ramener ces notes à une somme de 1 pour en faire une pmf (une loi de probabilité discrète, vue au **ch. 2**, et non au ch. 3 comme il l'écrit), puis de tirer des mots au hasard selon cette loi : les mots les plus surprenants sortiraient alors le plus souvent. Ce n'est pas ce qu'on veut : un mot surprenant est un mot **rare**, qui doit sortir rarement. Le livre passe aussitôt à l'approche usuelle (⚠️ Piège de la §6.2).

> ⚠️ **Le livre, corrigé — le Morse a besoin de ses silences** — §6.6 : la comparaison du livre ne compte pas le silence entre les lettres, un troisième symbole sans lequel le Morse est ambigu, alors que le code fixe n'a besoin d'aucun séparateur. Au passage, le livre compte 75 symboles pour sa phrase de 15 lettres avec le code fixe, puis en reprend 74 dans le calcul suivant : une coquille. Et il appelle ce genre de code *variable-bitrate code* : on dit **code à longueur variable** (⚠️ Piège de la §6.6).

> ⚠️ **Le livre, corrigé — « Le plus court possible, sans répétition »** — §6.6 : le livre décrit un code adaptatif qui donne aux symboles, du plus probable au moins probable, des motifs « aussi courts que possible sans se répéter ». Cela ne suffit pas : il faut un code **préfixe** (⚠️ Piège de la §6.6, « Le code de Huffman »).

> ⚠️ **Le livre, corrigé — l'entropie est une propriété de la distribution** — §6.7 : le livre écrit que l'entropie dépend « du message et de la distribution ». Non : $H(p)$ ne dépend que de $p$ (⚠️ Piège de la §6.7).

> ⚠️ **Le livre, corrigé — entropie et organisation : un faux ami** — §6.7 : le livre rapproche l'entropie de l'« organisation » d'un système : plus il y a de structure, plus il y aurait d'information. Pour l'entropie de Shannon, c'est l'inverse qui est vrai à propos d'une source (⚠️ Piège de la §6.7).

> ⚠️ **Le livre, corrigé — l'ordre des arguments** — §6.9 : le livre note correctement $\mathrm{KL}(\text{Treasure Island} \parallel \text{Huckleberry Finn})$ l'envoi de *Treasure Island* avec le code de *Huckleberry Finn*, puis décrit ce même envoi une seconde fois en écrivant $\mathrm{KL}(\text{Huckleberry Finn} \parallel \text{Treasure Island})$. La seconde notation correspond à l'envoi **inverse** (⚠️ Piège de la §6.9).

**Ce que le livre fait autrement.** Il compte tout en bits et annonce la cross-entropy comme loss pour son ch. 20 (tu l'écris dès 6.22) ; il écrit *Bell Labs Technical Journal* pour l'article de Shannon, paru dans le *Bell System Technical Journal* (📄 6.11).

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch6`.

</details>
