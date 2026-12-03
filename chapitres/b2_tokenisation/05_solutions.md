# B2 · Tokenisation et embeddings — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses courtes des quiz, des rappels, des exercices ✏️ B2.1 à B2.6 et de l'estimation 🧮 B2.9 se vérifient aussi dans la partie 0 du notebook, où elles sont recalculées avec ta librairie (version de référence), la bibliothèque `tokenizers` et PyTorch ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb`.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ ∂ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ 📄 Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B2.Q1 — Caractères, mots ou sous-mots : taille du vocabulaire contre longueur des séquences
a) **A** : un identifiant par caractère, la séquence la plus longue ; un mot entier (B) est un seul token, et les sous-mots (C) sont entre les deux. b) **Vrai** : les mots hors des $V$ plus fréquents deviennent tous le même `<unk>`, une information perdue : le modèle ne peut ni les distinguer en entrée ni en écrire un seul en sortie. c) **9** $= 3^2$ : chaque token est comparé à tous les autres. d) **B** : BPE, WordPiece et Unigram apprennent le découpage sur un corpus ; personne ne choisit les morceaux, et ils n'ont pas de longueur fixe (« endor » + « ment » pour GPT-2). e) **Faux** : 88 caractères distincts contre 7 819 mots distincts dans Holmes.
**À retenir** : petit vocabulaire, longues séquences ; grand vocabulaire, mots inconnus ; les sous-mots règlent le curseur entre les deux.

### B2.Q2 — Octets, points de code, caractères affichés : combien « é » compte-t-il ?
a) **2** : U+00E9 est dans la plage U+0080 à U+07FF (`C3 A9`). b) **2** : « e » (U+0065) et U+0301. c) **3** : 1 octet pour « e », 2 pour U+0301 (`CC 81`). d) **1** : `len` d'un `str` compte les points de code. e) **Faux** : U+2019 est au-delà de U+07FF, il prend **3** octets (`E2 80 99`), comme « € ».
**À retenir** : un même caractère affiché peut valoir 1 ou 2 points de code et 2 ou 3 octets ; on sait toujours si l'on compte des `str` ou des `bytes`.

### B2.Q3 — NFC ou NFD : deux chaînes identiques à l'écran, différentes en mémoire
a) **Faux** : 4 points de code contre 5 ; `==` compare des points de code. b) **C** : NFD sépare la lettre de base de son accent, et `unicodedata.combining` repère l'accent ; `casefold()` (A) ne change que la casse, et (B) supprimerait toute la lettre « é », un seul point de code au-delà de 127. c) **Faux** : NFKC remplace « ﬁ » par « fi » et « ² » par « 2 » : impossible de savoir ensuite qu'il y avait une ligature ou un exposant. d) **A** : les identifiants de « e » + U+0301 ne sont pas celui de U+00E9 ; aucune fusion apprise ne s'applique, et les mots accentués se découpent en petits morceaux, voire en `<unk>` au niveau caractère. Un BPE ne voit pas l'écran (B), et ne vérifie rien (C). Avec un normaliseur NFD dans la configuration du tokenizer, les textes en NFC seraient décomposés avant le découpage, et rien ne changerait : d'où le « sans normaliseur » de l'énoncé. e) **Vrai** : NFC recompose tout ce que NFD a décomposé, et une chaîne en NFC est déjà sous sa forme composée.
**À retenir** : on choisit une normalisation (NFC en général), on l'applique à l'entraînement **et** à l'usage, et on l'écrit dans la configuration du tokenizer.

### B2.Q4 — Fusions BPE : pourquoi la liste ordonnée des fusions est le modèle
a) **B** : l'alphabet et les fusions dans leur ordre ; deux tokenizers peuvent avoir les mêmes tokens et découper un mot nouveau autrement (l'exemple « abc » de la fiche). b) **Faux** : les fusions ne franchissent jamais la frontière d'un pré-token. c) **6** : « b a n a n e » contient deux fois « a n », et le mot est là 3 fois. d) **A** : une fusion crée un token ; les deux tokens fusionnés restent, car d'autres mots s'en servent. e) **Vrai** : à égalité, la plus petite paire d'identifiants, comparée d'abord sur le premier identifiant, puis sur le second.
**À retenir** : le tokenizer, c'est l'alphabet et la liste ordonnée des fusions, départage compris ; le vocabulaire grandit d'un token par fusion.

### B2.Q5 — BPE au niveau octet : jamais de token inconnu, vrai ou faux ?
a) **Vrai** : le birman s'écrit en UTF-8, donc avec les 256 octets de l'alphabet ; il coûtera cher (plusieurs octets par caractère), mais rien n'est inconnu. b) **3** : un token par octet, sans fusion pour les regrouper. c) **Faux** : `models.BPE()` sans `unk_token` **jette** les caractères inconnus sans prévenir. d) **C** : un caractère rare coûte un token par octet ; GPT-2 n'a que 50 257 tokens (A), et décoder la liste entière est exact (B). e) **Vrai** : un octet de début seul se décode en « � » ; on attend les octets qui complètent le caractère.
**À retenir** : au niveau octet, aucun inconnu, mais des caractères rares coûteux, et un décodage qui se fait sur la liste entière.

### B2.Q6 — Tokens spéciaux et espace initial : « Ġthe » n'est pas « the »
a) **Faux** : « the » et « Ġthe » sont deux tokens (1169 et 262). b) **B** : l'octet 0x20, décalé vers U+0120 pour rester imprimable. c) **C** : le token spécial reste entier, avec son identifiant ; c'est un signal pour le modèle. d) **Vrai** : le motif de GPT-2 ne jette aucun caractère (l'espace reste collée au mot qui la suit), et l'alphabet des 256 octets n'a pas d'inconnu : recoller les octets redonne le texte. Un normaliseur (NFC, minuscules) ou un `<unk>` au niveau caractère casserait cet aller-retour. e) **1** : `<|endoftext|>`, qui sert de fin, de début et souvent de token de padding.
**À retenir** : l'espace fait partie du token qui la suit ; un token spécial n'est jamais découpé, et un utilisateur ne doit pas pouvoir en écrire.

### B2.Q7 — WordPiece, Unigram, SentencePiece : quel critère pour quelle méthode ?
a) **C** : Unigram élague un grand vocabulaire ; BPE (A) et WordPiece (B) partent des caractères et fusionnent. b) **A** : score de « a b » $= \frac{20}{40 \times 100} = 0{,}005$, contre $\frac{30}{300 \times 200} = 0{,}0005$ pour « c d » ; les éléments de « a b » apparaissent surtout ensemble. c) **B** : BPE ne regarde que le compte, 30 contre 20. d) **Faux** : SentencePiece travaille sur le texte brut, l'espace devenant le symbole « ▁ ». e) **A** : un morceau qui continue un mot (`##bel`).
**À retenir** : BPE, le compte ; WordPiece, un compte rapporté aux comptes des éléments (une idée proche de la PMI) ; Unigram, une vraisemblance qu'on élague ; SentencePiece, la bibliothèque qui travaille sans pré-tokenisation.

### B2.Q8 — Pourquoi un LLM compte mal les lettres d'un mot et calcule mal avec les chiffres
a) **C** : quelques identifiants (« Ġstrawberry » est un seul token pour GPT-2, précédé d'une espace) ; le modèle doit avoir appris leurs lettres. b) **Faux** : « 1234567 » et « 1234656 » sont coupés à des endroits différents. c) **4** : un token par chiffre. d) **3** : « 123 », « 456 », « 78 ». e) **Vrai** : un token par chiffre coûte des tokens, mais un même chiffre a toujours le même identifiant, et les rangs s'alignent. Les groupes de Llama 3 ne garantissent pas cela : « 4 » est seul dans « 1234 », mais pris dans « 456 » de « 123456 ».
**À retenir** : les faiblesses en orthographe et en calcul viennent en partie du tokenizer ; les tokenizers récents imposent un découpage régulier des chiffres.

### B2.Q9 — nn.Embedding : une table de consultation entraînable, pas une couche magique
a) **`"(8, 20, 64)"`** : l'axe de l'embedding s'ajoute à la forme des identifiants. b) **160 000** $= 5\ 000 \times 32$, sans biais. c) **Vrai** : un one-hot fois la table lit une ligne. d) **A** : la somme, par la règle de la chaîne. e) **Vrai** : une ligne jamais lue ne reçoit aucun gradient ; seuls le momentum ou le weight decay pourraient la déplacer. Avec des poids liés, la table sert aussi de tête de sortie : la softmax envoie un gradient à **toutes** ses lignes, d'où le « sans poids liés » de l'énoncé.
**À retenir** : `nn.Embedding` est une table de $V \times d$ paramètres ; seules les lignes lues apprennent, et une ligne lue plusieurs fois reçoit la somme des gradients.

### B2.Q10 — L'hypothèse distributionnelle : un mot se définit par ses voisins
a) **B** : des contextes semblables ; l'orthographe (A) n'y est pour rien, et se suivre (C) n'est pas partager des contextes : « boire » et « café » se suivent sans avoir le même sens, « thé » et « café » partagent leurs voisins. b) **Vrai**. c) **0,00** : $\frac{6/1\ 000}{(30/1\ 000)(200/1\ 000)} = \frac{0{,}006}{0{,}006} = 1$, et $\log 1 = 0$ : la paire apparaît exactement autant que par hasard. d) **C** : CBOW prédit le mot central ; prédire les contextes (A), c'est le skip-gram. e) **Faux** : la probabilité de jeter, $1 - \sqrt{t / f(w)}$, est grande pour un mot fréquent et nulle pour un mot rare.
**À retenir** : un mot se représente par ses contextes ; la PMI dit s'ils sont plus fréquents que par hasard ; word2vec apprend la même chose en prédisant.

### B2.Q11 — Statique ou contextuel : l'« avocat » du tribunal et celui du marché
a) **A** : une seule ligne de table pour les deux sens. b) **B** : la sortie du dernier bloc dépend de toute la phrase. c) **Vrai** : le vecteur unique résume tous les emplois du mot dans le corpus (« une moyenne », §202.10) ; dans un corpus juridique, presque tous sont ceux du tribunal, et ses contextes (« plaide », « audience ») sont ceux de « tribunal », pas de « mangue ». d) **C** : la moyenne des sorties des vrais tokens, le masque retirant le padding. e) **2,0** : $\frac{1 + 3 + 2}{3}$ ; sans le masque, on trouverait $\frac{6}{4} = 1{,}5$.
**À retenir** : statique, un vecteur par mot ; contextuel, un vecteur par occurrence ; un embedding de phrase moyenne les vecteurs contextuels des vrais tokens.

### B2.Q12 — Cosinus ou distance euclidienne pour des embeddings normalisés ?
a) **0,4** $= 2 - 2 \times 0{,}8$. b) **Vrai** : $\lVert\mathbf{a} - \mathbf{b}\rVert^2 = 2 - 2\cos$ décroît quand le cosinus croît. c) **1,414** $= \sqrt{2}$. d) **Faux** : un vecteur de même direction mais dix fois plus long a dix fois le produit scalaire, et le même cosinus. e) **−1,0** : $(-6, -8) = -2 \times (3, 4)$, la direction opposée.
**À retenir** : on normalise une fois, puis cosinus, produit scalaire et distance euclidienne classent les voisins dans le même ordre.

<a id="rappels"></a>

## 🔁 Rappels

### B2.R1 — Ch. B1 : à quoi sert l'embedding d'image extrait d'un réseau pré-entraîné ?
a) **Vrai** : calculé une fois avec le backbone gelé, sauvegardé, puis réutilisé par chaque classifieur. b) **512** : la tête est `nn.Linear(512, 1000)`. c) **A** : une régression logistique sur les embeddings figés. d) **Faux** : la norme d'un embedding porte aussi des informations étrangères à la classe (contraste, taille de l'objet) ; on compare les directions, par le cosinus. e) **B** : un embedding de phrase est l'équivalent, pour le texte, de $\phi(\mathbf{x})$ : un vecteur réutilisable, calculé une fois par un modèle pré-entraîné.
**À retenir** : en vision comme en texte, on réutilise un vecteur calculé par un modèle pré-entraîné, et on le compare par le cosinus.

### B2.R2 — Ch. 22 : build_vocab, encode, decode et le token inconnu
a) **2** : a × 3 (id 0), n × 2 (id 1), b × 1 (id 2). b) **`[3, 1, 2, 0, 1, 2, 1]`** : `<unk>` prend 0, puis a 1, n 2, b 3 ; « d » devient `<unk>`. c) **Faux** : le décodage rend « ban<unk>ana » : le « d » est perdu. d) **C** : avec `unk_token`, le mot devient le token inconnu ; sans, `encode` lève une erreur ; `build_vocab` ne découpe jamais. e) **0** : `max_size=2` garde `<unk>` et le mot le plus fréquent, « le » ; « chat » devient le token inconnu.
**À retenir** : un vocabulaire de symboles vus perd tout ce qui n'y est pas ; BPE garde l'interface `encode`/`decode` mais découpe au lieu de perdre.

### B2.R3 — Ch. 6 : entropie, Huffman et ce que l'on compresse vraiment
a) **1,75** bit $= \frac{1}{2} \times 1 + \frac{1}{4} \times 2 + 2 \times \frac{1}{8} \times 3$. b) **1** : les mots de code ont $1, 2, 3, 3$ bits, et la longueur moyenne vaut 1,75, l'entropie, parce que les probabilités sont des puissances de 2. c) **Vrai**. d) **Faux** : l'entropie est un plancher, $H \le$ longueur moyenne (borne de Shannon). e) **0,5** $= \frac{4\ 000}{8\ 000}$.
**À retenir** : Huffman et BPE compressent tous deux sans perte ; la compression de B2 (octets par token) se lit à l'envers du taux du ch. 6 : plus elle est grande, plus le texte est court.

<a id="papier"></a>

## ✏️ ∂ 🧮 Papier-crayon

### Ex B2.1 — « Noël à Paris » en UTF-8 : octets, points de code, longueur ✏️
**Réponse** : a) **12** ; b) **14** ; c) **`[0xC3, 0xAB]`** (195, 171) ; d) **171** ; e) **16** ; f) **`[0xC5, 0x93]`** (197, 147) ; g) **Faux**.
**Démarche** : a) N, o, ë, l, espace, à, espace, P, a, r, i, s : 12 points de code. b) 10 caractères ASCII (1 octet chacun) et 2 lettres accentuées de la plage U+0080 à U+07FF (2 octets chacune) : $10 + 4 = 14$. c) $\text{0xEB} = 235 = 000 \times 1110 \times 1011$ sur 11 bits ; les 5 bits de poids fort, `00011`, donnent `110 00011` = 0xC3 ; les 6 de poids faible, `101011`, donnent `10 101011` = 0xAB. d) Les octets commencent par `4E 6F` (« No »), puis `C3 AB` (« ë ») : l'indice 3 est 0xAB = 171, le **second** octet de « ë », alors que `s[3]` vaut « l » : les indices d'un `str` et d'un `bytes` ne se correspondent plus après le premier caractère non ASCII. e) En NFD, « ë » devient « e » (1 octet) et U+0308 (`CC 88`, 2 octets), « à » devient « a » et U+0300 (`CC 80`) : $10 + 2 \times 3 = 16$ octets. f) $\text{0x153} = 339 = 001 \times 0101 \times 0011$ : `00101` → `110 00101` = 0xC5 ; `010011` → `10 010011` = 0x93. g) `b"No\xc3"` se termine par un octet de début sans suite : sans `errors=`, `decode` lève `UnicodeDecodeError` ; c'est avec `errors="replace"` qu'on obtient « No� ». Dans ta copie : la forme NFD compte **14** points de code ; deux chaînes affichées « Noël à Paris » peuvent être en NFC (12) ou en NFD (14) : on les normalise de la même façon (NFC en général) avant de les comparer ou de les tokeniser.
**Erreurs fréquentes** : compter les octets avec `len` d'un `str`, ou l'inverse ; oublier les espaces ; croire que le premier octet d'une lettre accentuée vaut toujours 0xC3 (vrai de U+00C0 à U+00FF seulement : « œ » donne 0xC5) ; oublier les préfixes `110` et `10` ; numéroter les octets à partir de 1 ; confondre `errors="replace"` et l'appel sans argument.
**Variante** : la formule $\Delta = b^2 - 4ac$ écrite « Δ = b² − 4ac », avec le delta grec (U+0394), l'exposant « ² » (U+00B2) et le vrai signe moins « − » (U+2212). Réponse : 12 points de code et 16 octets : Δ et ² en prennent 2 chacun, le signe moins 3 (`E2 88 92`), et les 9 autres caractères 1 chacun ; un signe moins tapé au clavier (« - », U+002D) n'en prendrait qu'un.

### Ex B2.2 — Analogie à la main : roi − homme + femme sur des vecteurs de dimension 3 ✏️
**Réponse** : a) **1,79** ; b) **0,932** ; c) **0,941** ; d) **« femme »** ; e) **« reine »** ; f) **« trône »** ; g) **Vrai**.
**Démarche** : $\mathbf{q} = (0{,}6 ;\ -1 ;\ 0{,}9)$, $\lVert\mathbf{q}\rVert = \sqrt{2{,}17} \approx 1{,}473$. a) $0{,}48 + 0{,}5 + 0{,}81 = 1{,}79$. b) $\lVert\mathbf v_{\text{reine}}\rVert = \sqrt{1{,}7} \approx 1{,}304$, d'où $1{,}79 / (1{,}473 \times 1{,}304) \approx 0{,}932$. c) $\mathbf{q} \cdot \mathbf v_{\text{femme}} = 0{,}06 + 1 + 0{,}81 = 1{,}87$, $\lVert\mathbf v_{\text{femme}}\rVert = \sqrt{1{,}82} \approx 1{,}349$, d'où $\approx 0{,}941$. Les autres cosinus : princesse 0,863, trône 0,502, roi 0,078, homme −0,065, prince −0,126. d) femme, de peu devant reine : $\mathbf{q}$ part de $\mathbf v_{\text{femme}}$ et n'en change que la composante « royauté », de $0{,}1$ à $0{,}6$. e) Une fois roi, homme et femme exclus, reine (0,932) devant princesse (0,863). f) Produits scalaires bruts des quatre mots restants : trône $1{,}8 + 0 + 0{,}45 = 2{,}25$, reine 1,79, princesse 1,2, prince −0,2 : trône gagne par sa norme ($\approx 3{,}04$), pas par sa direction. g) Avec des vecteurs de norme 1, la requête change, mais reine (0,900) reste devant princesse (0,866). Dans ta copie : $\mathbf{b} - \mathbf{a}$ est souvent un petit vecteur (ici $(0{,}5 ;\ 0 ;\ 0)$), si bien que $\mathbf{q}$ reste tout près de $\mathbf{c}$ ; pour « femme est à homme ce que roi est à ? », $\mathbf{q} = \mathbf v_{\text{roi}} + \mathbf v_{\text{homme}} - \mathbf v_{\text{femme}} = (0{,}6 ;\ 3 ;\ 0{,}9)$ ; une analogie « réussie » peut ne tenir qu'à l'exclusion de $a$, $b$ et $c$, qu'il faut dire en présentant le résultat.
**Erreurs fréquentes** : oublier l'exclusion ; diviser par une seule norme ; garder le produit scalaire, que les vecteurs longs gagnent ; se tromper de signe dans $\mathbf{b} - \mathbf{a} + \mathbf{c}$ ; arrondir les normes avant de diviser.
**Variante** : « prince est à roi ce que princesse est à ? ». Réponse : $\mathbf{q} = (0{,}6 ;\ -0{,}4 ;\ 0{,}9)$, et reine gagne nettement (cosinus 0,991, devant femme 0,816), avec ou sans exclusion : l'exclusion ne compte que lorsque $\mathbf{b} - \mathbf{a}$ est petit devant $\mathbf{c}$.

### Ex B2.3 — Trois fusions BPE à la main sur un mini-corpus ✏️
**Réponse** : a) **5** ; b) **4** ; c) **`(3, 4)`** ; d) **7** ; e) **`(4, 5)`** ; f) **`(0, 1)`** ; g) **17** ; h) **Vrai**.
**Démarche** : l'alphabet trié par point de code est p (0), r (1), s (2), t (3), é (4) : « é » (U+00E9) vient **après** toutes les lettres sans accent. Les mots : été = (4, 3, 4) × 4, étés = (4, 3, 4, 2) × 3, pré = (0, 1, 4) × 2, prés = (0, 1, 4, 2) × 1. **Fusion 1** : « t é » (3, 4) et « é t » (4, 3) apparaissent chacune une fois dans « été » et « étés », soit $4 + 3 = 7$ fois ; « é s » vaut $3 + 1 = 4$, « p r » et « r é » 3. Égalité à 7 : la plus petite paire, (3, 4), devient « té », token 5. **Fusion 2** : été = (4, 5), étés = (4, 5, 2) : « é té » (4, 5) vaut 7, devant « té s » (5, 2), « p r » (0, 1) et « r é » (1, 4), à 3 ; « été » devient le token 6. **Fusion 3** : été = (6), étés = (6, 2) : « été s » (6, 2), « p r » (0, 1) et « r é » (1, 4) valent toutes 3 ; la plus petite, (0, 1), donne « pr », token 7. g) Après les trois fusions : été (1 token) × 4, été|s (2) × 3, pr|é (2) × 2, pr|é|s (3) × 1 : $4 + 6 + 4 + 3 = 17$ tokens, contre 34 caractères au départ. h) La troisième fusion a un compte de 3, qui n'est pas inférieur à `min_frequency=3` : elle a lieu ; avec `min_frequency=4`, l'entraînement s'arrêterait après deux fusions. Dans ta copie : les découpages successifs sont « t|é » → « té », « é|té » → « été », puis « pr » ; dans l'ordre alphabétique du français, « é » aurait l'identifiant 0 (é, p, r, s, t), et la plus petite paire à égalité serait « é t » : un autre tokenizer, à partir de la même règle. `tokenizers` donnerait les identifiants 0, 1… aux tokens spéciaux avant l'alphabet ; ta librairie les place après les fusions.
**Erreurs fréquentes** : trier l'alphabet comme un dictionnaire français ; départager une égalité par l'ordre de lecture du mot, ou par l'ordre alphabétique de la chaîne fusionnée ; oublier de pondérer par la fréquence ; ne pas recompter après chaque fusion ; donner au token fusionné un identifiant déjà pris.
**Variante** : le même corpus avec « étés » × 5 au lieu de × 3. Réponse : (3, 4) puis (4, 5), chacune 9 fois ; la troisième fusion devient (6, 2), « étés », vue 5 fois et donc sans égalité ; le corpus compte alors 19 tokens.

### Ex B2.4 — Encoder un mot jamais vu avec des fusions déjà apprises ✏️
**Réponse** : a) **`[13, 15]`** ; b) **`[5, 9]`** ; c) **`[12, 8]`** ; d) **`[16, 5, 9]`** ; e) **`[13, 2, 17]`** ; f) **5** ; g) **Faux**.
**Démarche** : à chaque tour, on fusionne la paire présente de plus petit rang. a) c h a n t o n s → nt (rang 0) → ch (1) → ant (2) → on (3) → chant (4) → ons (6) : chant ons. b) « o n t » : (o, n) a le rang 3, (n, t) le rang 0 : on fusionne nt d'abord, et « o nt » n'est pas une fusion : o, nt. c) Lu de gauche à droite, (o, n) est la première paire connue : on, puis « on t » n'est pas une fusion : on, t. d) c h a n t e r o n t : nt fusionne les **deux** « n t » (rang 0), et « o » se retrouve devant « nt », plus devant « n » ; puis ch, ant, chant, er, chanter : chanter, o, nt. e) « z » devient `<unk>` (17) : chant, e, `<unk>` ; « e » reste seul, car « e z » n'est pas une fusion. f) Deux octets par « é », un pour « t » : 5 tokens. g) Le décodage rend « chante<unk> » : le « z » est perdu. Dans ta copie : l'entraînement a fusionné « n t » avant « o n », donc tout « ont » vu à l'entraînement était devenu o + nt ; fusionner on + t produit des tokens que le modèle n'a jamais vus ensemble. « enchanter » donne `[2, 4, 16]` : e, n, chanter.
**Erreurs fréquentes** : appliquer les fusions dans l'ordre de lecture ; s'arrêter dès qu'un token connu apparaît, sans vérifier les paires restantes ; oublier qu'une fusion s'applique à toutes les occurrences de la paire ; donner à `<unk>` l'identifiant 0 ; supprimer le caractère inconnu.
**Variante** : « chantonner ». Réponse : `[13, 12, 4, 14]` (chant, on, n, er) : après « on », le second « n » n'a plus de voisin avec lequel fusionner.

### Ex B2.5 — One-hot fois matrice : nn.Embedding à la main, et quelles lignes reçoivent un gradient ✏️
**Réponse** : a) **`"(4, 5)"`** ; b) **`[1, 0, 2]`** ; c) **−13,5** ; d) **`[2, -4, 1]`** ; e) **3** ; f) **`[-1.2, 3.4, 0.9]`** ; g) **Faux** ; h) **Vrai**.
**Démarche** : a) une ligne par position (4), une colonne par token (5). b) En $t = 1$, le token 0 : la ligne 0 de $\mathbf{E}$, $(1, 0, 2)$. c) $\mathbf{w} \cdot \mathbf{E}[3, :] = -1 - 6 + 0{,}5 = -6{,}5$ (lu deux fois), $\mathbf{w} \cdot \mathbf{E}[0, :] = 1 + 0 + 1 = 2$, $\mathbf{w} \cdot \mathbf{E}[1, :] = 0 - 2 - 0{,}5 = -2{,}5$ : $L = 2 \times (-6{,}5) + 2 - 2{,}5 = -13{,}5$. d) $\partial L / \partial \mathbf e_t = \mathbf{w}$ à chaque position, et $\partial L / \partial \mathbf{E} = \mathbf{X}^\top (\partial L / \partial (\mathbf{X}\mathbf{E}))$ : la ligne 3, lue deux fois, reçoit $2\mathbf{w}$. e) Les lignes 0, 1 et 3 ; les lignes 2 et 4 ne sont jamais lues. f) $(-1, 3, 1) - 0{,}1 \times (2, -4, 1)$. g) `padding_idx=0` met la ligne 0 à zéro et ne lui donne jamais de gradient. h) Le weight decay de `SGD` ajoute $\lambda \cdot \theta$ au gradient de **toute** la table, lignes jamais lues comprises : la ligne 4 rétrécit d'un facteur $1 - \eta\lambda$ (avec `sparse=True` et `SparseAdam`, on évite ce coût). Dans ta copie : $\mathbf{X}$ a pour lignes $(0, 0, 0, 1, 0)$, $(1, 0, 0, 0, 0)$, $(0, 0, 0, 1, 0)$, $(0, 1, 0, 0, 0)$ ; `nn.Embedding` lit directement les lignes, sans construire ce tableau presque vide ($V$ colonnes par position) ; un batch de 512 tokens touche au plus 512 lignes sur 50 000, environ 1 %.
**Erreurs fréquentes** : numéroter les positions à partir de 1 ; transposer $\mathbf{X}$ ; oublier qu'un token lu deux fois reçoit la somme des gradients ; ajouter le gradient au lieu de le retrancher ; croire qu'une ligne jamais lue ne bouge jamais, quel que soit l'optimiseur.
**Variante** : avec la loss $L = \sum_t \lVert\mathbf e_t\rVert^2$. Réponse : la ligne $i$ reçoit $2 \times (\text{nombre de lectures}) \times \mathbf{E}[i, :]$, soit $(-4, 12, 4)$ pour la ligne 3 ; les lignes 2 et 4 ne reçoivent toujours rien.

### Ex B2.6 — Co-occurrences et PPMI à la main (fenêtre de 1, quatre mots) ✏️
**Réponse** : a) **3** ; b) **14** ; c) **0,742** ; d) **−0,069** ; e) **0,330** ; f) **0,821** ; g) **Faux** ; h) **Vrai**.
**Démarche** : les 7 couples voisins sont (le, chat), (chat, court), (court, le), (le, chat), (chat, le), (le, rat), (rat, court). La matrice (lignes et colonnes : chat, court, le, rat) :
$$\mathbf{C} = \begin{pmatrix} 0 & 1 & 3 & 0 \cr 1 & 0 & 1 & 1 \cr 3 & 1 & 0 & 1 \cr 0 & 1 & 1 & 0 \end{pmatrix},$$
de sommes de lignes (et de colonnes) 4, 3, 5 et 2. a) (le, chat) deux fois et (chat, le) une fois. b) $N = 2 \times 7 = 14$. c) $\log \frac{3 \times 14}{4 \times 5} = \log 2{,}1 \approx 0{,}742$. d) $\log \frac{1 \times 14}{3 \times 5} = \log 0{,}933 \approx -0{,}069$ : « court » et « le » se côtoient, mais un peu moins que par hasard ; leur PPMI vaut 0. e) $4^{0{,}75} \approx 2{,}828$, $3^{0{,}75} \approx 2{,}280$, $5^{0{,}75} \approx 3{,}344$, $2^{0{,}75} \approx 1{,}682$, de total $\approx 10{,}133$ : $p_\alpha(\text{le}) \approx 3{,}344 / 10{,}133 \approx 0{,}330$, au lieu de $p(\text{le}) = 5/14 \approx 0{,}357$. f) $\log \frac{3/14}{(4/14) \times 0{,}330} \approx 0{,}821$. g) $\operatorname{PPMI}_ \alpha(\text{le}, \text{chat}) = \log \frac{3/14}{(5/14) \times p_\alpha(\text{chat})}$ avec $p_\alpha(\text{chat}) \approx 0{,}279$, soit $\approx 0{,}765$ : le lissage porte sur les colonnes seulement, la matrice n'est plus symétrique. h) $\log \frac{1/14}{(3/14) \times 0{,}330} \approx 0{,}010 > 0$ : « le », contexte fréquent, voit sa probabilité baisser, et la PMI de ses paires monter. Dans ta copie : $N = 2(n - 1) = 14$ ; sans lissage, $\operatorname{PPMI}(\text{court}, \text{le}) = 0$, alors que les deux mots sont voisins ; « le » est voisin de tous les mots, donc sa somme de colonne est grande et ses PMI faibles : il n'apprend rien sur le sens de ses voisins.
**Erreurs fréquentes** : ne compter que les contextes de droite ; oublier de diviser par $N$ ; prendre $\log_2$ ; appliquer $\alpha$ aussi aux lignes ; oublier de renormaliser $p_\alpha$ ; confondre le mot (ligne) et le contexte (colonne).
**Variante** : la même séquence avec une fenêtre de 2. Réponse : $N = 2 \times (7 + 6) = 26$ ; « le », aux positions 3 et 5, devient son propre contexte ($\sharp(\text{le}, \text{le}) = 2$) ; $\sharp(\text{chat}, \text{le})$ passe à 4 et $\operatorname{PMI}(\text{chat}, \text{le})$ à $\log \frac{4 \times 26}{7 \times 10} \approx 0{,}396$ : une fenêtre plus large dilue les associations proches.

### Ex B2.7 — Skip-gram avec échantillonnage négatif : gradients par rapport au mot et au contexte ∂
**Réponse** : $\frac{\partial L}{\partial \mathbf u_c} = (\sigma(s_c) - 1) \cdot \mathbf v_w$, $\frac{\partial L}{\partial \mathbf u_{n_k}} = \sigma(s_k) \cdot \mathbf v_w$, $\frac{\partial L}{\partial \mathbf v_w} = (\sigma(s_c) - 1) \cdot \mathbf u_c + \sum_k \sigma(s_k) \cdot \mathbf u_{n_k}$ ; à l'optimum, $\mathbf u_c^\top \mathbf v_w = \operatorname{PMI}(w, c) - \log K$.
**Démarche** :
1. $\sigma'(s) = \frac{e^{-s}}{(1 + e^{-s})^2} = \sigma(s) \cdot \frac{e^{-s}}{1 + e^{-s}}$, et $1 - \sigma(s) = \frac{e^{-s}}{1 + e^{-s}} = \frac{1}{1 + e^{s}} = \sigma(-s)$, d'où $\sigma' = \sigma(1 - \sigma)$. Puis $\frac{d}{ds}[-\log \sigma(s)] = -\frac{\sigma'(s)}{\sigma(s)} = \sigma(s) - 1$, et $\frac{d}{ds}[-\log \sigma(-s)] = \frac{\sigma'(-s)}{\sigma(-s)} = 1 - \sigma(-s) = \sigma(s)$.
2. $s_c = \mathbf u_c^\top \mathbf v_w$ ne dépend de $\mathbf u_c$ que par $\frac{\partial s_c}{\partial \mathbf u_c} = \mathbf v_w$ : $\frac{\partial L}{\partial \mathbf u_c} = (\sigma(s_c) - 1) \cdot \mathbf v_w$. De même $\frac{\partial L}{\partial \mathbf u_{n_k}} = \sigma(s_k) \cdot \mathbf v_w$. $\mathbf v_w$ apparaît dans tous les scores : on additionne, $\frac{\partial L}{\partial \mathbf v_w} = (\sigma(s_c) - 1) \cdot \mathbf u_c + \sum_k \sigma(s_k) \cdot \mathbf u_{n_k}$.
3. Si $s_c$ est grand, $\sigma(s_c) \approx 1$ et le gradient de $\mathbf u_c$ s'annule : la paire est déjà bien classée. Un négatif de score très négatif a $\sigma(s_k) \approx 0$ : rien à corriger. Le pas de SGD descend le gradient : il rapproche $\mathbf u_c$ de $\mathbf v_w$ (signe $-$) et éloigne les négatifs. Les gradients de la question 2 ne touchent que $K + 2$ lignes : $\mathbf v_w$ dans $\mathbf{E}$, $\mathbf u_c$ et les $K$ négatifs dans $\mathbf{E}'$ (moins si un mot est tiré deux fois).
4. Scores : $s_c = 2 - 1 = 1$, $s_1 = 1 - 0{,}5 = 0{,}5$, $s_2 = -2 - 2 = -4$. $L = -\log \sigma(1) - \log \sigma(-0{,}5) - \log \sigma(4) \approx 0{,}31326 + 0{,}97408 + 0{,}01815 \approx 1{,}3055$ (1,30549 : additionner des termes arrondis à 3 ou 4 décimales donne 1,305 ou 1,306, d'où les 4 décimales de l'énoncé). Avec $\sigma(1) \approx 0{,}731$, $\sigma(0{,}5) \approx 0{,}622$ et $\sigma(-4) \approx 0{,}018$ : $\frac{\partial L}{\partial \mathbf u_c} \approx -0{,}269 \times (2, -1) = (-0{,}538 ;\ 0{,}269)$ ; $\frac{\partial L}{\partial \mathbf u_{n_1}} \approx 0{,}622 \times (2, -1) = (1{,}245 ;\ -0{,}622)$ ; $\frac{\partial L}{\partial \mathbf u_{n_2}} \approx (0{,}036 ;\ -0{,}018)$ ; $\frac{\partial L}{\partial \mathbf v_w} \approx -0{,}269 \times (1, 1) + 0{,}622 \times (0{,}5, 0{,}5) + 0{,}018 \times (-1, 2) \approx (0{,}024 ;\ 0{,}078)$. Le pas sur $\mathbf u_{n_1}$ : $(0{,}5 ;\ 0{,}5) - 0{,}5 \times (1{,}245 ;\ -0{,}622) \approx (-0{,}122 ;\ 0{,}811)$, et $s_1$ passe de $0{,}5$ à $\approx -1{,}056$ : c'est $n_1$, le négatif au score positif, qui coûtait le plus (0,974), qui bouge le plus.
5. $\mathbf u_c$ reçoit $(\sigma(s_c) - 1) \cdot \mathbf v_w + \sigma(s_c) \cdot \mathbf v_w = (2\sigma(s_c) - 1) \cdot \mathbf v_w$, nul pour $s_c = 0$ : les deux termes tirent en sens contraires. Avec un vocabulaire de milliers de mots, une collision est rare et ne fait que freiner un peu l'apprentissage d'une paire : la vérifier coûterait plus qu'elle ne gêne.
6. $\ell'(x) = -\sharp(w, c) \cdot (1 - \sigma(x)) + \frac{K\thinspace\sharp(w)\thinspace\sharp(c)}{N} \cdot \sigma(x) = 0$ donne $\frac{\sigma(x)}{1 - \sigma(x)} = \frac{\sharp(w, c) \cdot N}{K\thinspace\sharp(w)\thinspace\sharp(c)}$. Or $\frac{\sigma(x)}{1 - \sigma(x)} = e^{x}$, d'où $x^\ast = \log \frac{\sharp(w, c) \cdot N}{\sharp(w)\thinspace\sharp(c)} - \log K = \operatorname{PMI}(w, c) - \log K$ (avec $p(w, c) = \sharp(w, c)/N$, $p(w) = \sharp(w)/N$, $p(c) = \sharp(c)/N$) : le skip-gram factorise une matrice de PMI décalée.
7. Pour $w$ fixé, chaque terme est la log-loss d'une régression logistique : l'entrée est $\mathbf v_w$, les « poids » sont les vecteurs de contexte $\mathbf{u}$, le label vaut 1 pour le vrai contexte et 0 pour chaque négatif ; et, symétriquement, $\mathbf v_w$ est appris comme les poids d'une régression dont les entrées sont les $\mathbf{u}$. Les deux tables s'apprennent ensemble.
**Erreurs fréquentes** : oublier le signe de $-\log \sigma(-s)$ ; dériver par rapport à $\mathbf v_w$ sans additionner les $K + 1$ termes ; écrire $\sigma'(s) = \sigma(s)$ ; confondre $\sigma(-s)$ et $-\sigma(s)$ ; à la question 6, oublier que les négatifs se comptent $K\thinspace\sharp(w)\thinspace\sharp(c)/N$ fois.
**Variante** : avec $K = 5$ négatifs, que vaut le score optimal de la paire (chat, le) de ✏️ B2.6 ? Réponse : $\operatorname{PMI} - \log 5 = \log 2{,}1 - \log 5 = \log 0{,}42 \approx -0{,}868$ : avec beaucoup de négatifs, même une paire associée a un score négatif ; c'est pourquoi on compare les mots par cosinus, pas par le signe du score.

### Ex B2.8 — Fermi : fertilité française et anglaise, pages dans 8 192 tokens, prix d'un roman traduit par API 🧮
**Réponse** : environ **25 pages** en anglais et **20 pages** en français dans 8 192 tokens ; **117 000** tokens d'entrée et **166 000** de sortie ; **36 appels** d'environ 10 pages ; **≈ 0,08 $\ast\ast avec le modèle économique et \ast\ast≈ 9,6$** avec le modèle haut de gamme, dont 84 à 87 % pour la sortie.
**Démarche** :
1. Anglais : $8\ 192 / 1{,}3 \approx 6\ 300$ mots, soit $\approx 25$ pages ; français : $8\ 192 / 1{,}6 = 5\ 120$ mots, soit $\approx 20$ pages.
2. Entrée : $90\ 000 \times 1{,}3 = 117\ 000$ tokens. Sortie : $90\ 000 \times 1{,}15 = 103\ 500$ mots français, $\times 1{,}6 = 165\ 600$ tokens.
3. La traduction d'un passage de $x$ tokens anglais fait $\frac{1{,}15 \times 1{,}6}{1{,}3} \cdot x \approx 1{,}415 \cdot x$ tokens : $300 + x + 1{,}415 \cdot x \le 8\ 192$ donne $x \le 3\ 267$ tokens, soit $\approx 2\ 500$ mots ou 10 pages. $117\ 000 / 3\ 267 \approx 35{,}8$ : 36 appels, et $36 \times 300 = 10\ 800$ tokens d'instructions.
4. Économique : entrée $127\ 800 \times 0{,}10 / 10^6 \approx 0{,}013$ dollar, sortie $165\ 600 \times 0{,}40 / 10^6 \approx 0{,}066$ dollar, total $\approx 0{,}08$ dollar (84 % pour la sortie). Haut de gamme : entrée $\approx 1{,}28$ dollar, sortie $165\ 600 \times 50 / 10^6 \approx 8{,}28$ dollars, total $\approx 9{,}56$ dollars (87 % pour la sortie).
5. Entrée $103\ 500 \times 1{,}6 = 165\ 600$ tokens (plus 36 appels d'instructions), sortie $90\ 000 \times 1{,}3 = 117\ 000$ : $\approx 1{,}76 + 5{,}85 \approx 7{,}6$ dollars. La sortie coûte 5 fois plus cher que l'entrée : c'est la langue produite, et sa fertilité, qui pèsent sur la facture.
6. Sortie $103\ 500 \times 2{,}2 = 227\ 700$ tokens (+ 37,5 %) ; un appel ne contient plus qu'environ 2 680 tokens anglais, d'où 44 appels ; prix $\approx 1{,}30 + 11{,}39 \approx 12{,}7$ dollars (+ 33 %). Génération : $165\ 600 / 40 \approx 69$ min, contre $227\ 700 / 40 \approx 95$ min, sans paralléliser les appels.
7. Les essais et les reprises (un appel qui échoue, une traduction refaite), le contexte répété d'un appel à l'autre pour garder des noms et un ton cohérents (un glossaire, un résumé des chapitres précédents), la relecture humaine, les tokens de « raisonnement » de certains modèles, les remises (API par batch à moitié prix, cache des prompts), et l'évolution des prix.
**Erreurs fréquentes** : compter les mots au lieu des tokens ; oublier que la traduction est plus longue que l'original ; oublier la sortie dans la fenêtre de contexte ; appliquer le prix d'entrée à la sortie ; confondre millions de tokens et tokens.
**Variante** : le modèle haut de gamme par son API de batch, à moitié prix chez OpenAI et Google. Réponse : $\approx 4{,}8$ dollars pour le roman ; on attend jusqu'à 24 heures, ce qui convient à une traduction, pas à une conversation.

### Ex B2.9 — Fermi : poids de la table d'embedding de GPT-2 et d'un LLM à 128 000 tokens 🧮
**Réponse** : a) **38 597 376** ; b) **31,0** % ; c) **154,4** Mo ; d) **525 336 576** ; e) **13,1** % ; f) **21** % ; g) **Vrai**.
**Démarche** : a) $50\ 257 \times 768$. b) $38\ 597\ 376 / 124\ 439\ 808 \approx 0{,}310$ : près d'un tiers de GPT-2, alors que la tête de sortie, liée, ne coûte rien de plus. c) $38\ 597\ 376 \times 4 = 154\ 389\ 504$ octets. d) $128\ 256 \times 4\ 096$. e) Deux matrices de cette taille, $1\ 050\ 673\ 152$ paramètres sur $8\ 030\ 261\ 248$ : $\approx 13{,}1$ %. f) $128\ 256 \times 2\ 048 = 262\ 668\ 288$ sur $1\ 235\ 814\ 400$ : $\approx 21{,}3$ %, arrondi à 21. g) $525\ 336\ 576 \times 2 \approx 1{,}05 \times 10^9$ octets. Dans ta copie : la table grandit comme $V \times d$, le reste du modèle comme le nombre de couches $\times\thinspace d^2$ ; à vocabulaire égal, un modèle plus large et plus profond dilue sa table. Sur 10 000 tokens, au plus 10 000 lignes distinctes de la table d'entrée de Llama 3.1 8B, soit 7,8 % de ses 128 256 lignes, reçoivent un gradient ; en pratique bien moins, puisque les mêmes tokens reviennent. Pour Llama 3.2 1B, aux poids liés, la table est aussi la tête de sortie : la softmax donne un gradient à ses 128 256 lignes, toutes, à chaque pas.
**Erreurs fréquentes** : additionner $V$ et $d$ ; compter deux tables pour un modèle aux poids liés, ou une seule pour un modèle qui ne les lie pas ; oublier les 4 octets d'un `float32` ; confondre Mo ($10^6$) et Mio ($2^{20}$) ; donner une proportion au lieu d'un pourcentage.
**Variante** : Mistral 7B, $V = 32\ 000$, $d = 4\ 096$, poids non liés, 7 241 732 096 paramètres. Réponse : $131\ 072\ 000$ par matrice, $262\ 144\ 000$ pour les deux, soit 3,6 % du modèle : un petit vocabulaire allège la table, au prix de textes plus longs en tokens.

<a id="reflexion"></a>

## 🗣️ ⚖️ 📄 Réflexion

### Ex B2.10 — BPE en cinq lignes, sans jargon 🗣️
**Réponse modèle** : (1) Un ordinateur ne lit que des nombres : on coupe le texte en morceaux, les tokens, et chacun reçoit un numéro ; des lettres seules feraient des textes très longs, des mots entiers un dictionnaire sans fin, où manqueraient toujours des mots. (2) On part donc des lettres, et l'on cherche dans un grand texte la paire de morceaux voisins qui revient le plus souvent, par exemple « e » suivi de « n » : on la colle en un seul morceau, c'est une fusion. (3) On recommence des milliers de fois, et les morceaux grossissent : « en », puis « ent », puis « ment » ; ils viennent du texte lui-même, comme les abréviations qu'on finit par inventer pour les mots qu'on écrit le plus. (4) Le vocabulaire, c'est la liste des fusions dans l'ordre où on les a apprises. (5) Un mot jamais vu se découpe en morceaux connus, jusqu'aux lettres, ou même aux octets : il n'y a jamais de mot inconnu.
**Ce qui compte** : pourquoi ni les lettres ni les mots ; la fusion de la paire la plus fréquente, répétée ; des morceaux appris du texte, pas choisis ; un mot nouveau découpé, jamais inconnu.
**Erreurs fréquentes** : du jargon non expliqué (« pré-tokenisation », « octet », « rang ») ; dire que BPE découpe selon la grammaire ou les syllabes ; oublier le mot jamais vu ; confondre fusion et suppression.
**Variante** : la même explication en une phrase, pour un recruteur. Réponse possible : « BPE part des caractères et fusionne, encore et encore, la paire voisine la plus fréquente du corpus ; la liste ordonnée de ces fusions découpe ensuite n'importe quel texte en morceaux connus, sans mot inconnu. »

### Ex B2.11 — Une taxe cachée sur certaines langues, des stéréotypes dans les vecteurs : tokenisation et biais ⚖️
**Réponse** :
1. Pour la même demande, un client tamoulophone paie environ **19 fois** plus de tokens qu'un anglophone (2 fois pour un francophone, 9 pour un hindiphone). Il attend aussi plus longtemps (un token généré à la fois), remplit 19 fois plus vite la fenêtre de contexte (moins d'historique, moins de documents dans le prompt), et reçoit souvent des réponses de moins bonne qualité, le modèle ayant vu moins de textes dans sa langue.
2. Personne ne l'a décidé : le surcoût vient du corpus du tokenizer, où l'anglais domine ; les fusions apprises servent l'anglais, et les autres écritures retombent sur des morceaux de quelques octets. Petrov et coll. (NeurIPS 2023) mesurent jusqu'à 15 fois sur FLORES-200, et recommandent d'entraîner des tokenizers **équitables entre les langues**, dont la longueur d'un texte et de sa traduction se rapprochent.
3. Choix du tokenizer : mesurer la fertilité de plusieurs modèles sur des textes réels de chaque langue cliente, et préférer un tokenizer multilingue (XLM-R, gpt-oss, Qwen3 selon les langues). Tarification : facturer au caractère, au mot ou à la demande, plutôt qu'au token, ou un prix par langue qui compense le surcoût. Évaluation : suivre par langue la qualité des réponses, la latence, la part des conversations tronquées, et le coût par demande.
4. Un embedding résume les co-occurrences de son corpus : si « ingénieur » apparaît surtout près de mots masculins, l'embedding d'un CV qui contient des indices du genre (prénom, accords, « capitaine de l'équipe féminine ») se rapproche ou s'éloigne de l'offre pour des raisons étrangères aux compétences. Bolukbasi et coll. montrent ces stéréotypes de métiers dans word2vec ; les embeddings de phrases, entraînés sur le web, en héritent aussi.
5. Un test contrefactuel : des paires de CV identiques où ne changent que les indices du genre (prénom, accords, activités), et l'on mesure l'écart de cosinus et de rang dans le classement ; on suit aussi, sur de vrais CV, le taux de sélection de chaque groupe parmi les $k$ premiers (rapport des taux, la « règle des quatre cinquièmes » du droit américain comme repère), avec des intervalles de confiance.
6. Non : neutraliser la direction de genre retire une composante, mais Gonen et Goldberg (« Lipstick on a Pig », NAACL 2019) montrent que les mots stéréotypés restent groupés entre eux et qu'un classifieur retrouve encore le genre ; le biais est caché, pas supprimé. Il faut mesurer le résultat final (le classement) plutôt que la géométrie seule, et garder un humain dans la décision.
7. Le tri de candidatures relève de l'annexe III (point 4, emploi) du règlement 2024/1689 : système d'IA à haut risque. Il impose une gestion des risques, des données d'entraînement et de test pertinentes et examinées pour leurs biais, une documentation technique, la journalisation, la transparence envers les déployeurs, un contrôle humain, et une exactitude mesurée ; l'entreprise qui le déploie doit aussi informer les personnes concernées (candidats, représentants du personnel). Calendrier (vérifié le 1ᵉʳ novembre 2026) : ces obligations devaient s'appliquer le 2 août 2026 ; l'omnibus numérique sur l'IA (règlement 2026/1744) les repousse au 2 décembre 2027. Fiche modèle, par exemple : « Classe des CV par le cosinus de leur embedding (modèle X, révision Y) avec l'offre. Testé sur 2 000 paires contrefactuelles : écart de rang moyen de N places selon le genre (tableau). Non testé sur d'autres langues que le français et l'anglais. Outil d'aide au tri : chaque décision est relue par un recruteur, aucun rejet automatique. »
**Erreurs fréquentes** : croire que le surcoût est voulu ou qu'il ne touche que le prix ; ne mesurer que l'anglais ; croire que retirer le prénom suffit (le genre se lit dans les accords et les activités) ; présenter le *debiasing* comme une solution ; oublier la réglementation et l'information des candidats.
**Variante** : le même assistant en birman avec gpt-oss, dont le surcoût est de 4,3 (fiche §202.6). Réponse : 4,3 fois le prix de l'anglais au lieu de 22 avec GPT-2 ; le choix du tokenizer réduit le surcoût sans l'effacer, et c'est la langue la plus éloignée de l'anglais qui en garde le plus.

### Ex B2.12 — Sennrich, Haddow et Birch (2016) : les sous-mots pour traduire les mots rares 📄
**Réponse** :
1. Une traduction doit lire et produire des mots que le modèle n'a jamais vus (noms, mots composés, emprunts) : le vocabulaire est ouvert, alors que les modèles neuronaux de l'époque gardent 30 000 à 50 000 mots. La référence WDict remplace un mot inconnu par sa traduction dans un dictionnaire bilingue appris par alignement, ou le **recopie** ; cela marche pour un nom entre l'anglais et l'allemand, mais pas vers le russe, où il faut translittérer (changer d'alphabet), et pas pour un composé allemand sans équivalent mot à mot.
2. Sur 100 tokens rares (hors des 50 000 plus fréquents) : 56 mots composés, 21 noms propres, 6 emprunts d'origine commune (*emancipate* → *emanzipieren*), 5 affixations transparentes, 1 nombre et 1 identifiant de langage informatique. Hypothèse : la plupart se traduisent à partir d'unités plus petites que le mot, qu'un réseau peut apprendre à traduire, puis à recombiner pour des mots jamais vus.
3. Un symbole de fin de mot, « · » (`</w>` dans le code), qui distingue un morceau en fin de mot du même morceau au milieu (« er· » de « er ») et permet de restaurer les espaces. Le seul hyperparamètre est le nombre de fusions (le vocabulaire final vaut l'alphabet plus ce nombre). Sur le dictionnaire de la figure 1 (chaque mot une fois), cinq paires ont le compte maximal de 2 au premier tour : « l o », « o w », « w e », « e r », « r · ». `max(pairs, key=pairs.get)` rend la **première** paire de compte maximal dans l'ordre du dictionnaire : depuis Python 3.7, l'ordre d'insertion, ce qui donne lo, low, er, er· ; en 2015, l'ordre d'un dictionnaire Python dépendait du hachage des clés, ce qui peut expliquer l'ordre de la figure (r·, lo, low, er·). Aucune des deux n'est la règle de `BpeTrainer` (la plus petite paire d'identifiants, alphabet trié par point de code) : appliquée aux symboles de l'article, « · » étant un symbole à part rangé après les lettres, elle donnerait er, lo, er·, low. Les trois découpent pourtant « lower » en « low er· » : le départage change les fusions, pas toujours le découpage. (`BpeTrainer` lui-même, avec `end_of_word_suffix="</w>"`, colle la marque à la dernière lettre, « r</w> » étant un symbole de l'alphabet : les comptes changent, et il apprend er·, lo, der·…)
4. Indépendant : un BPE par langue, plus compact (chaque morceau a été vu dans sa langue). Joint : un BPE appris sur la réunion des deux vocabulaires, qui découpe un même nom de la même façon des deux côtés, donc plus facile à recopier ou à aligner. Le russe s'écrit en cyrillique : pour que les fusions jointes rapprochent les deux alphabets, ils translittèrent le russe en latin (ISO-9), apprennent les fusions, puis les retranscrivent en cyrillique.
5. Sans découpage : 100 millions de tokens, 1 750 000 types, 1 079 tokens inconnus dans le test ; caractères : 550 millions, 3 000 types, 0 inconnu ; BPE : 112 millions, 63 000 types, 0 inconnu. Fertilité du BPE : $112 / 100 = 1{,}12$ token par mot ; les caractères font des séquences $550 / 112 \approx 4{,}9$ fois plus longues. 59 500 fusions pour le BPE indépendant, 89 500 pour le BPE joint.
6. De l'anglais vers l'allemand, le gain de 1,1 BLEU (ensembles de 8 modèles, 24,2 → 25,3) est celui de **C2-50k**, des bigrammes de caractères avec une liste de 50 000 mots gardés entiers, pas du BPE (24,5 et 24,7) ; vers le russe, 1,3 BLEU (22,8 → 24,1) pour BPE-J90k (et C2-50k, à égalité). Le F1 sur les mots rares monte nettement (36,8 → 41,8 vers l'allemand, 26,5 → 29,7 vers le russe), là où le BLEU, dominé par les mots fréquents, bouge peu. Vers l'allemand, beaucoup de mots absents de l'entraînement sont des noms qui s'écrivent pareil dans les deux langues : les recopier est une bonne stratégie (36,8 de F1 pour WDict, contre 33,6 pour BPE-J90k) ; vers le russe, la copie ne marche plus (6,6 contre 18,3).
7. « rakfisk » est translittéré « пра|ф|иск » par BPE-60k, avec un « п » ajouté et un « к » perdu : des segmentations incohérentes entre les deux langues dans les données (« p|rak|ri|ti » face à « пра|крит|и ») ont appris « rak » → « пра ». Le BPE joint découpe de façon cohérente et traduit correctement. Aujourd'hui : un BPE au niveau octet (aucun caractère inconnu, alors que l'article garde des caractères inconnus possibles) ; l'espace collée au début du mot suivant (« Ġ », « ▁ ») au lieu d'une marque de fin de mot ; une pré-tokenisation par expression régulière ; un seul vocabulaire pour des dizaines de langues et du code (128 256 tokens pour Llama 3), et un départage des égalités fixé par la bibliothèque.
**Erreurs fréquentes** : attribuer les +1,1 BLEU au BPE ; confondre types et tokens dans le tableau 1 ; croire que le BPE de l'article travaille sur des octets ; oublier que ses fusions ne franchissent pas les mots ; lire le F1 sur les OOV comme un échec du BPE vers l'allemand, alors qu'il reflète la copie des noms.
**Variante** : pourquoi les auteurs n'utilisent-ils pas tous les sous-mots appris dans le vocabulaire du réseau (fin de la section 4.1) ? Réponse : les ensembles de symboles contiennent du bruit (des caractères d'alphabets étrangers) ; ils retirent les sous-mots rares, si bien que les vocabulaires du tableau 2 sont un peu plus petits que les types du tableau 1.

<a id="entretien"></a>

## 💼 Entretien

### B2.E1 — Pourquoi les LLM découpent-ils le texte en sous-mots plutôt qu'en mots ou en caractères ?
**Réponse modèle en 60 secondes** : « C'est un compromis entre la taille du vocabulaire et la longueur des séquences. En caractères, le vocabulaire est minuscule, mais un texte devient 4 à 5 fois plus long, et l'attention d'un Transformer coûte le carré de la longueur : 16 à 25 fois plus de calcul, et une fenêtre qui contient beaucoup moins de texte. En mots, les séquences sont courtes, mais le vocabulaire explose (conjugaisons, composés, noms propres, code), et tout mot hors de la liste devient un token inconnu. Les sous-mots, appris par BPE, WordPiece ou Unigram, gardent les mots fréquents entiers et découpent les rares en morceaux connus ; au niveau octet, il n'y a plus aucun inconnu. Le prix : la fertilité dépend de la langue, environ 2 fois plus de tokens en français qu'en anglais avec GPT-2, bien plus pour certaines langues ; on paie au token ; et le modèle voit mal les lettres d'un mot et les chiffres d'un nombre. »
**Ce qui compte** : le compromis vocabulaire contre longueur ; le coût quadratique de l'attention ; les mots inconnus ; le niveau octet ; le prix des sous-mots (langues, chiffres, lettres).
**Relances possibles** : « Quelle taille de vocabulaire choisiriez-vous ? » (de 32 000 à 250 000 selon les langues visées : plus grand, des séquences plus courtes mais une table plus lourde et des tokens rares mal appris ; on mesure la compression sur ses données) · « Pourquoi les LLM se trompent-ils en comptant les lettres ? » (un mot est un ou quelques identifiants ; le modèle doit avoir appris de quelles lettres chaque token est fait, ce qu'il sait souvent, pas toujours)

### B2.E2 — Explique BPE, puis ce qui le distingue de WordPiece
**Réponse modèle en 60 secondes** : « BPE part d'un alphabet, les caractères du corpus ou les 256 octets, et découpe le corpus en mots par un pré-tokenizer. À chaque étape, il compte toutes les paires de tokens voisins, pondérées par la fréquence des mots, et fusionne la plus fréquente en un nouveau token ; à égalité, une règle fixe, la plus petite paire d'identifiants dans `tokenizers`. On s'arrête à la taille de vocabulaire voulue. Le modèle, c'est l'alphabet et la liste ordonnée des fusions. Pour encoder un mot nouveau, on part de ses caractères et l'on applique les fusions par rang, la plus ancienne d'abord, dans chaque pré-token ; décoder, c'est recoller les octets. WordPiece, le tokenizer de BERT, fusionne aussi, mais la paire au meilleur score, le compte de la paire divisé par le produit des comptes de ses éléments, qui favorise les éléments qui vont surtout ensemble ; il marque les suites de mot par `##`, encode de façon gloutonne, le plus long morceau connu d'abord, et rend `[UNK]` pour tout le mot si un morceau manque. »
**Ce qui compte** : l'entraînement (paire la plus fréquente, départage, arrêt) ; la liste ordonnée des fusions comme modèle ; l'encodage par rang ; les trois différences de WordPiece (score, `##`, encodage glouton et `[UNK]`).
**Relances possibles** : « Pourquoi le rang et pas l'ordre de lecture ? » (l'entraînement a fusionné dans cet ordre ; une autre règle produit des découpages que le modèle n'a jamais vus, par exemple « on » + « t » au lieu de « o » + « nt ») · « Et Unigram ? » (il part d'un grand vocabulaire et retire les tokens qui coûtent le moins à la vraisemblance ; il encode par le découpage le plus probable, algorithme de Viterbi, et peut en tirer d'autres pour régulariser)

### B2.E3 — Que se passe-t-il si l'on change de tokenizer sans ré-entraîner le modèle ?
**Réponse modèle en 60 secondes** : « Le modèle ne voit que des identifiants, et sa table d'embedding a appris une ligne par identifiant, pour un morceau de texte précis. Avec un autre tokenizer, l'identifiant 4 213 désigne un autre morceau, et le modèle lit la ligne d'un autre : c'est lui donner un texte chiffré avec une autre clé. Il n'y a pas d'erreur, juste des sorties qui n'ont plus de sens, et si le nouveau vocabulaire est plus grand, des identifiants qui dépassent la table et un `IndexError`. Ajouter quelques tokens au tokenizer existant se fait : `add_tokens`, `resize_token_embeddings`, puis un fine-tuning pour apprendre les nouvelles lignes. Mais pour un tokenizer plus économe en français, les vraies options sont de choisir un modèle entraîné avec un tel tokenizer, ou d'accepter un réentraînement coûteux ; il existe des méthodes de transfert de tokenizer qui initialisent les nouvelles lignes à partir des anciennes, mais elles demandent encore un entraînement et une évaluation. »
**Ce qui compte** : le tokenizer fait partie du modèle ; l'échec silencieux ; la différence entre ajouter des tokens et remplacer le tokenizer ; les options réalistes.
**Relances possibles** : « Et si le nouveau tokenizer a exactement le même vocabulaire, mais d'autres règles de normalisation ? » (les mêmes identifiants, mais des découpages différents des textes accentués : les entrées ressemblent moins à l'entraînement, et la qualité baisse sans message ; on teste l'égalité des encodages sur un corpus de non-régression) · « Comment initialiser la ligne d'un token ajouté ? » (par exemple la moyenne des lignes des tokens qui le composaient dans l'ancien découpage, plutôt qu'un vecteur aléatoire ; puis un fine-tuning)

### B2.E4 — Qu'est-ce qu'un embedding, et comment mesurer la similarité de deux textes ?
**Réponse modèle en 60 secondes** : « Un embedding est un vecteur dense qui représente un objet, un token, un mot, une phrase, de sorte que des objets de sens proche aient des vecteurs proches. Dans un modèle de langue, c'est d'abord une ligne de la table d'embedding, apprise par descente de gradient ; word2vec ou une PPMI réduite par SVD en construisent à partir des co-occurrences, puisqu'un mot se définit par ses contextes ; un Transformer donne des embeddings contextuels, un par occurrence. Pour deux textes, j'utilise un modèle d'embedding de phrases, comme MiniLM ou e5, qui fait la moyenne des vecteurs des tokens avec le masque d'attention, puis le cosinus des deux vecteurs normalisés. Trois précautions : respecter la recette du modèle, ses préfixes, son pooling et sa longueur maximale ; ne comparer que des vecteurs du même modèle, un seuil choisi pour l'un ne vaut rien pour l'autre ; et évaluer sur des paires jugées par des humains, parce que proche ne veut pas dire pertinent. »
**Ce qui compte** : la définition ; statique, distributionnel, contextuel ; le mean pooling avec masque ; le cosinus sur des vecteurs normalisés ; les précautions et l'évaluation.
**Relances possibles** : « Pourquoi le cosinus plutôt que la distance euclidienne ? » (il compare des directions, et la norme porte des informations étrangères au sens ; après normalisation, les deux classent pareil, car $\lVert\mathbf{a} - \mathbf{b}\rVert^2 = 2 - 2\cos$) · « Les embeddings ont-ils des biais ? » (oui : ils héritent des co-occurrences du corpus, stéréotypes compris ; on les mesure par des tests contrefactuels sur la tâche finale)

### B2.E5 — Comment construirais-tu une recherche sémantique sur des documents internes ?
**Réponse modèle en 60 secondes** : « Je commence par un jeu d'évaluation : une centaine de vraies requêtes, en français et en anglais, avec les documents qui y répondent, pour mesurer un recall@10 et le comparer à une recherche par mots-clés. Ensuite, le découpage : des passages de quelques centaines de tokens, sous la longueur maximale du modèle, avec leur titre et leurs métadonnées. Comme les documents sont bilingues, un modèle d'embedding multilingue, e5 par exemple, avec ses préfixes « passage: » et « query: », à une révision figée. J'indexe une fois les embeddings normalisés des 200 000 documents, quelques millions de passages, dans une base vectorielle qui trouve des voisins approchés. À la requête : son embedding, les cent plus proches, puis un cross-encoder qui reclasse les premiers, et souvent une recherche par mots-clés en parallèle pour les noms propres et les références. En production : les droits d'accès filtrés avant l'affichage, la mise à jour de l'index quand un document change, et le suivi des requêtes sans bon résultat. »
**Ce qui compte** : l'évaluation d'abord ; le découpage en passages ; un modèle multilingue et sa recette ; l'index et la recherche approchée ; le reclassement ; les droits d'accès et la maintenance.
**Relances possibles** : « Combien de mémoire pour l'index ? » (5 millions de passages × 384 dimensions × 4 octets ≈ 7,7 Go en `float32`, deux fois moins en `float16`, bien moins avec une quantification) · « La recherche renvoie des documents proches mais faux : que faites-vous ? » (je regarde les échecs du jeu d'évaluation, j'ajoute un cross-encoder ou une recherche par mots-clés hybride, je revois le découpage et les préfixes, et je n'adopte un changement que s'il améliore le recall sur le jeu d'évaluation)

<a id="notebook"></a>

## Exercices du notebook

Les solutions complètes, exécutées, sont dans `05_solutions.ipynb`. Les chiffres ci-dessous viennent de ce notebook (mode rapide, CPU à deux cœurs) et de `tools/chapters/history_chB2.py` (comptes des six tokenizers, rejeu du 🐛, temps, calibrage du 🔮 B2.26, du 📈 B2.27 et du défi) ; les extraits, les découpages et les révisions des tokenizers sont figés, donc tes chiffres sont les mêmes, sauf les durées, qui dépendent de la machine et sont données en fourchette.

### Ex B2.13 — Tokenizers réels : GPT-2, BERT et un tokenizer multilingue sur Holmes et Verne 📦
**Réponse** : a) **13 419** tokens de GPT-2 pour l'extrait de Holmes ; b) **16 944** tokens de BERT pour celui de Verne ; c) une fertilité de **1,3749** pour e5 sur Holmes ; d) **3,6045** octets par token pour e5 sur Verne. Le tableau complet (fertilité ; octets par token) : GPT-2 1,453 et 3,80 sur Holmes, 2,407 et 2,69 sur Verne ; BERT 1,276 et 4,33, puis 2,132 et 3,04 ; e5 1,375 et 4,01, puis 1,798 et 3,60. Sur Holmes, BERT est le plus économe ; sur Verne, e5.
**Démarche** : `AutoTokenizer.from_pretrained(dépôt, revision=commit)` lit les fichiers du tokenizer à un commit fixé (une mise à jour du dépôt ne change donc pas tes chiffres) ; `tok(text, add_special_tokens=False)["input_ids"]` compte le texte seul. BERT paraît très économe sur Verne parce que `bert-base-uncased` met en minuscules et retire les accents avant WordPiece : « Ça coûte cher, dit Passepartout. » revient en « ca coute cher, dit passepartout. ». Il gagne des tokens en perdant de l'information, et son décodage ne redonne pas le texte : sa compression ne se compare pas à celle d'un tokenizer sans perte. e5, appris sur une centaine de langues, coûte à peine plus sur Verne que sur Holmes (fertilité 1,80 contre 1,38) ; GPT-2, appris sur un Web surtout anglais, coûte 1,66 fois plus par mot. Les trois marques : « Ġ » est l'espace collée devant un mot (table octet → caractère de GPT-2, §202.4), « ## » marque la suite d'un mot chez WordPiece, « ▁ » le début d'un mot chez SentencePiece ; « Phileas Fogg paria » donne `['Ph', 'ile', 'as', 'ĠF', 'ogg', 'Ġpar', 'ia']`, `['phil', '##ea', '##s', 'fog', '##g', 'par', '##ia']` et `['▁Phil', 'e', 'as', '▁Fog', 'g', '▁pari', 'a']`.
**Erreurs fréquentes** : compter les tokens spéciaux (`tok(text)` ajoute `[CLS]` et `[SEP]` à BERT, `<s>` et `</s>` à e5 : 16 946 au lieu de 16 944) ; diviser des caractères au lieu d'octets (3,50 au lieu de 3,60 pour e5 sur Verne : une lettre accentuée prend deux octets) ; inverser la fertilité (mots / tokens) ; passer la révision en deuxième argument positionnel au lieu de `revision=` (elle est alors ignorée, sans erreur).
**Variante** : sur les extraits `[200000:250000]`, les fertilités sont presque les mêmes : GPT-2 1,469 sur Holmes et 2,411 sur Verne, BERT 1,277 et 2,143, e5 1,404 et 1,796 ; la fertilité est une propriété du tokenizer et de la langue plus que du passage choisi.

### Ex B2.14 — Prédire : quel texte coûte le plus de tokens, Holmes, Verne, des nombres ou des emoji ? 🔮
**Réponse** : a) **D**, les emoji : 1,58 octet par token avec GPT-2, contre 2,56 pour les nombres, 2,69 pour Verne et 3,80 pour Holmes ; b) **A** : avec CamemBERT, l'extrait de Verne coûte 12 741 tokens et celui de Holmes 16 806, un rapport de 0,76 ; c) **A** : BERT rend **un seul** token, `[UNK]`, pour les 1 200 emoji.
**Démarche** : a) un emoji prend 4 octets en UTF-8 (§202.2), et GPT-2 a vu peu d'emoji en 2019 : 🙂 lui coûte 2 tokens, 🚀, 🎉, 🐍 et ❤️ 3, 👍🏽 5, soit 19 tokens pour les six et 3 800 pour le texte, plus de 3 par emoji. Les nombres viennent ensuite : GPT-2 les découpe au gré de ses fusions (§202.6). b) En B2.13, GPT-2 coûtait 1,43 fois plus cher sur Verne que sur Holmes ; CamemBERT, appris sur du français, inverse l'écart : c'est l'anglais qui lui coûte 1,32 fois plus. Le « surcoût » d'une langue vient des textes sur lesquels le tokenizer a appris, pas de la langue elle-même ; la table montre aussi e5 (1,13), plus équilibré. c) Le pré-tokenizer de BERT coupe aux espaces et à la ponctuation ; les emoji ne sont pas de la ponctuation (catégorie Unicode « So »), et le texte n'a aucune espace : c'est **un seul mot** de 1 600 points de code. WordPiece remplace un mot qu'il ne sait pas découper (ou de plus de 100 caractères) par un seul `[UNK]` (§202.5). CamemBERT rend 2 tokens, `▁` et `<unk>`. Un tokenizer au niveau octet (GPT-2, Qwen3, SmolLM2) ne perd rien : Qwen3 et e5 ont un token par point de code d'emoji (1 600), SmolLM2 en prend 4 200.
**Erreurs fréquentes** : croire que les nombres sont le pire cas parce que Qwen3 et SmolLM2 les découpent chiffre par chiffre (1 octet par token pour eux, mais GPT-2 groupe les chiffres) ; transposer le « deux fois plus cher » de la fiche à tout tokenizer, sans regarder sur quoi il a appris ; attendre un `[UNK]` par emoji de BERT, ou un par octet.
**Variante** : les mêmes 1 200 emoji séparés par des espaces : BERT rend alors 1 200 `[UNK]`, un par emoji, et GPT-2 3 601 tokens (les espaces se collent aux emoji suivants).

### Ex B2.15 — get_pair_counts et merge_pair 🔨
**Réponse** : les 42 tests de l'exercice passent ; sur l'extrait de Verne, 3 069 mots distincts (pour 7 948 mots) donnent 873 paires de caractères voisins.
**Démarche** :
```python
def get_pair_counts(words):
    counts = {}
    for word, freq in words.items():
        if freq < 0:
            raise ValueError(f"word frequencies must be >= 0, got {freq} for the word {tuple(word)!r}")
        for pair in zip(word, word[1:]):            # adjacent pairs, overlapping ones included
            counts[pair] = counts.get(pair, 0) + freq
    return counts


def merge_pair(ids, pair, new_id):
    pair = tuple(pair)
    if len(pair) != 2:
        raise ValueError(f"pair must contain exactly two ids, got {pair!r}")
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2                                   # skip both: no overlap
        else:
            out.append(ids[i])
            i += 1
    return out
```
`zip(word, word[1:])` donne les paires voisines, chevauchements compris, sans jamais franchir la frontière d'un mot puisqu'on ne sort pas du tuple. Travailler sur les mots **distincts** avec leur fréquence divise le travail par 2,6 ici, et par 7,1 sur Holmes entier (104 506 mots séparés par des espaces, 14 648 formes) : chaque fusion ne parcourt que des mots différents. `merge_pair` rend une liste neuve même sans fusion, car `fit` garde les mots d'une étape à l'autre : une liste partagée modifiée plus tard changerait aussi l'ancienne.
**Erreurs fréquentes** : oublier la fréquence (compter chaque mot une fois) ; compter `(1, 1)` une seule fois dans `(1, 1, 1)` ; recoller tous les mots en une seule suite (des paires à cheval sur deux mots) ; dans `merge_pair`, avancer de 1 après une fusion (`[1, 1, 1]` donnerait `[5, 5]`) ; rendre l'entrée elle-même quand rien ne change, ou un tuple.
**Variante** : sur les mots de l'extrait de Holmes, 2 638 formes donnent 725 paires ; la plus fréquente est « h e », 1 109 fois : la première fusion d'un BPE de Holmes au niveau caractère.

### Ex B2.16 — BPETokenizer.fit : apprendre les fusions, au niveau caractère puis octet 🔨
**Réponse** : les 49 tests de l'exercice passent (dont les 5 de `pre_tokenize`) ; sur l'extrait de Verne, tes 400 tokens au niveau caractère sont ceux de `BpeTrainer`, dans le même ordre.
**Démarche** :
```python
def fit(self, texts):
    if self.level not in ("byte", "char"):
        raise ValueError(f"level must be 'byte' or 'char', not {self.level!r}")
    if self.pre_tokenizer not in ("whitespace", "gpt2", None):
        raise ValueError(f"pre_tokenizer must be 'whitespace', 'gpt2' or None, not {self.pre_tokenizer!r}")
    if self.unk_token is not None and self.level == "byte":
        raise ValueError("unk_token is for level='char' only")
    specials = list(dict.fromkeys(self.special_tokens))
    if self.unk_token is not None and self.unk_token not in specials:
        specials.append(self.unk_token)
    texts = [texts] if isinstance(texts, str) else texts
    freqs = Counter(piece for text in texts for piece in pre_tokenize(text, self.pre_tokenizer, specials)
                    if piece not in specials)                       # the special tokens are left out
    if self.level == "byte":
        vocab = {i: bytes([i]) for i in range(256)}
        words = {tuple(piece.encode("utf-8")): f for piece, f in freqs.items()}
    else:
        alphabet = sorted({ch for piece in freqs for ch in piece})  # sorted by code point
        vocab = {i: ch.encode("utf-8") for i, ch in enumerate(alphabet)}
        index = {ch: i for i, ch in enumerate(alphabet)}
        words = {tuple(index[ch] for ch in piece): f for piece, f in freqs.items()}
    n_base = len(vocab)
    if self.vocab_size < n_base + len(specials):
        raise ValueError(f"vocab_size={self.vocab_size} < {n_base} + {len(specials)} special token(s)")
    merges = []
    while n_base + len(merges) + len(specials) < self.vocab_size:
        counts = get_pair_counts(words)
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))           # most frequent, then the smallest pair
        if counts[best] < self.min_frequency:
            break
        new_id = n_base + len(merges)
        merges.append(best)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        words = {tuple(merge_pair(w, best, new_id)): f for w, f in words.items()}
    self.n_base_, self.merges_ = n_base, merges
    self.special_ids_ = {tok: n_base + len(merges) + i for i, tok in enumerate(specials)}
    for tok, i in self.special_ids_.items():
        vocab[i] = tok.encode("utf-8")
    self.vocab_ = vocab
    return self
```
Cette version recompte toutes les paires à chaque fusion : elle passe les tests en quelques secondes, mais met de 30 s à 2 min pour 2 000 tokens sur un roman entier. La référence (`solutions/mylearn_ref/tokenizer.py`) ne met à jour que les mots qui contiennent la paire fusionnée (un index paire → mots) et garde un tas `(-compte, paire)` dont les entrées périmées sont sautées : mêmes fusions, environ 1 s pour 2 000 tokens sur Verne. Le tri par point de code et le départage par la plus petite paire sont ceux de `BpeTrainer` : avec l'ordre d'apparition, les identifiants de l'alphabet changeraient, et avec eux le départage de chaque égalité. `vocab_size` compte les tokens spéciaux parce que c'est le nombre de lignes de la table d'embedding du modèle (§202.7).
**Erreurs fréquentes** : départager par `max(counts, key=counts.get)`, qui garde la première paire vue ; trier l'alphabet dans l'ordre d'apparition ; laisser les tokens spéciaux dans le comptage (leurs caractères entrent dans l'alphabet) ; ne pas compter `unk_token` dans `vocab_size` ; parcourir une `str` seule comme une liste de textes d'un caractère ; oublier `return self` ; ranger les fusions en listes.
**Variante** : sur l'extrait de Holmes, l'alphabet compte 79 caractères et les six premières fusions sont « he », « in », « the », « an », « er » et « ou ».

### Ex B2.17 — encode et decode : fusions appliquées par rang, aller-retour sans perte 🔨
**Réponse** : les 36 tests de l'exercice passent ; tes identifiants d'un passage de Verne sont ceux de `tokenizers`, et l'aller-retour d'un texte accentué avec un emoji et des idéogrammes est exact.
**Démarche** :
```python
def encode(self, text):
    if not all(hasattr(self, a) for a in ("merges_", "vocab_", "n_base_", "special_ids_")):
        raise ValueError("this BPETokenizer is not fitted yet: call fit() first")
    rank = {tuple(pair): r for r, pair in enumerate(self.merges_)}
    alphabet = None if self.level == "byte" else {self.vocab_[i].decode("utf-8"): i for i in range(self.n_base_)}
    unk = self.special_ids_.get(self.unk_token) if self.unk_token is not None else None
    out = []
    for piece in pre_tokenize(text, self.pre_tokenizer, list(self.special_ids_)):
        if piece in self.special_ids_:
            out.append(self.special_ids_[piece])
            continue
        if alphabet is None:
            ids = list(piece.encode("utf-8"))
        else:
            ids = []
            for ch in piece:
                if ch not in alphabet and unk is None:
                    raise ValueError(f"the character {ch!r} was not seen during fit and unk_token is None")
                ids.append(alphabet.get(ch, unk))
        while len(ids) > 1:
            best = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, float("inf")))   # the LOWEST rank first
            if best not in rank:
                break
            ids = merge_pair(ids, best, self.n_base_ + rank[best])
        out += ids
    return out


def decode(self, ids):
    if not hasattr(self, "vocab_"):
        raise ValueError("this BPETokenizer is not fitted yet: call fit() first")
    parts = []
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, numbers.Integral) or int(i) not in self.vocab_:
            raise ValueError(f"{i!r} is not a token id of this tokenizer")   # -1 included: not a list index
        parts.append(self.vocab_[int(i)])
    return b"".join(parts).decode("utf-8", errors="replace")      # join the bytes, THEN decode


def tokenize(self, text):
    return [self.vocab_[i].decode("utf-8", errors="replace") for i in self.encode(text)]
```
(`import numbers` en tête du fichier, pour `numbers.Integral` : un entier Python ou NumPy.) Les fusions par rang refont, dans chaque pré-token, ce que l'entraînement a fait : la fusion de rang 0 d'abord, partout où elle s'applique, puis la suivante (✏️ B2.4). Recoller les octets avant de décoder garde entiers les caractères coupés entre deux tokens, et `errors="replace"` change un octet seul en « � » au lieu de planter. Avec `'whitespace'`, `decode(encode("le chat dort"))` rend « lechatdort » : le pré-tokenizer a jeté les espaces, et aucun token ne les porte ; `'gpt2'` colle l'espace au mot suivant, qui la garde dans ses octets. Avec seulement 256 tokens, `tokenize("été")` rend `['�', '�', 't', '�', '�']` : un token par octet, et un octet de « é » seul n'est pas un caractère.
**Erreurs fréquentes** : fusionner la première paire connue de gauche à droite au lieu de la paire de plus petit rang ; décoder token par token (« é » coupé entre deux tokens devient « �� », ou lève `UnicodeDecodeError` sans `errors=`) ; lire `vocab_[i]` sans `try` (`KeyError`) ; indexer une liste, où −1 désigne le dernier token sans rien dire ; un seul `<unk>` pour une suite de caractères inconnus ; un cache posé par `fit`, absent du tokenizer rechargé par `load`.
**Variante** : avec le BPE caractère de 400 tokens appris sur l'extrait de Verne, « Passepartout » est un seul token (l'id 177), et « Phileas Fogg » deux ; au niveau octet avec 600 tokens, `tokenize("été")` rend `['é', 'té']`.

### Ex B2.18 — Le tokenizer qui abîme les accents : trois bugs d'Unicode et de fusions 🐛
**Réponse** : les trois erreurs, dans l'ordre des diagnostics :
1. `decode_18` décode chaque token **séparément**, en mode strict : un caractère de plusieurs octets coupé entre deux tokens (ici « « », « » » et 🙂, jamais fusionnés à 300 tokens) lève `UnicodeDecodeError`. Correction : `b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")`.
2. `clean_18` met le texte d'entraînement en **NFD** (« é » devient « e » + U+0301), alors que les textes encodés sont en NFC (« é » est U+00E9, les octets C3 A9) : les fusions apprises pour les accents ne servent jamais, et « é », 1 613 fois dans le texte d'entraînement, reste 2 tokens d'un octet. Correction : `unicodedata.normalize("NFC", text)`, la forme des fichiers.
3. `encode_18` fusionne la **première** paire connue de gauche à droite, au lieu de celle de plus petit rang : 675 des 5 337 mots distincts du texte d'entraînement ne sont pas découpés comme à l'entraînement, dont « les » (`[' l', 'es']` à l'entraînement, `[' le', 's']` par `encode`). Correction : `min(zip(ids, ids[1:]), key=lambda p: rank.get(p, math.inf))` à chaque tour.

Réparé, le tokenizer fait 1,43 octet par token sur 20 000 caractères de la validation de Verne (300 tokens seulement).
**Démarche** : les points s'enchaînent dans l'ordre où les erreurs se masquent : tant que `decode` plante, on ne voit rien d'autre. Le texte d'essai contient des caractères absents des fusions (🙂, les guillemets), pour que l'erreur 1 se montre même une fois les autres corrigées. L'erreur 1 aurait laissé passer un aller-retour sur un texte anglais sans accent ni emoji : chaque token y contient des caractères entiers. L'erreur 3 ne change jamais le texte rendu par `decode` (toute suite de fusions recolle les mêmes octets), seulement le découpage : sur 20 000 caractères, 14 395 tokens au lieu de 14 393, presque rien, mais des découpages que le modèle n'a jamais vus à l'entraînement. Rejoué sur les huit versions partiellement corrigées, chaque version s'arrête au premier point dont l'erreur reste (`history_chB2.py`).
**Erreurs fréquentes** : appliquer `clean_18` aussi dans `encode_18`, en NFD : le texte rendu s'affiche pareil mais n'a plus les mêmes points de code (le point 1 le dit) ; décoder token par token avec `errors="replace"` : plus d'erreur, mais « é » coupé devient « �� » ; recoller les octets mais décoder en mode strict : un octet seul plante encore ; retirer la normalisation sans comprendre pourquoi NFD gênait.
**Variante** : avec la seule erreur 2 laissée (1 et 3 corrigées), le même texte de validation fait 14 959 tokens au lieu de 14 393 (+3,9 %) : 1,37 octet par token au lieu de 1,43.

### Ex B2.19 — Ton BPE contre la bibliothèque tokenizers : mêmes fusions, autre vitesse 📦
**Réponse** : a) **101** caractères dans l'alphabet de base ; b) « Passepartout » naît à la fusion de **rang 96** (sa 97ᵉ fusion) ; c) **12 257** tokens pour `VERNE_VAL`. Ton BPE apprend les mêmes 1 899 fusions dans le même ordre, et donne les mêmes identifiants pour toute la validation. Temps d'entraînement mesurés sur deux cœurs : `tokenizers` 0,17 à 0,25 s ; la référence, à comptage incrémental, 0,6 à 0,8 s ; une version qui recompte toutes les paires à chaque fusion, de 30 à 80 s, soit 150 à 450 fois plus lente que `tokenizers` (une mesure, pas une réponse : elle dépend de la machine).
**Démarche** :
```python
def train_hf_19(text, vocab_size, min_frequency=2):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator([text], trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency,
                                                        show_progress=False))
    return tok


def hf_merges_19(hf_tok):
    vocab = hf_tok.get_vocab()
    merges = json.loads(hf_tok.to_str())["model"]["merges"]       # ["a", "b"] pairs ("a b" in older versions)
    return [(vocab[a], vocab[b]) for a, b in (m.split(" ", 1) if isinstance(m, str) else m for m in merges)]
```
La description JSON est le `tokenizer.json` de la fiche : son modèle contient le vocabulaire et la liste ordonnée des fusions. La comparaison exacte n'est possible que parce que les deux implémentations ont la même règle de départage (la plus petite paire d'identifiants) et le même ordre de l'alphabet (les points de code) : avec une autre règle, elles divergent dès la première égalité. « Passepartout » (451 occurrences, presque toujours entier) devient un token dès le rang 96, avant « Phileas » (rang 135) : un nom propre fréquent et toujours écrit pareil est une suite d'octets idéale pour BPE. L'écart de vitesse a deux causes : le langage (Rust contre Python, un facteur 3 à 5 entre `tokenizers` et la référence) et l'algorithme (recompter toutes les paires à chaque fusion rend l'entraînement 40 à 120 fois plus lent que la référence).
**Erreurs fréquentes** : laisser la barre de progression ; rendre des listes au lieu de tuples ; lire les fusions dans `get_vocab()` trié par identifiant (une fusion qui redonne un token existant n'aurait pas d'identifiant propre) ; découper `"a b"` sans limite (`split(" ", 1)`) ; conclure qu'un BPE est lent par nature, alors qu'un comptage incrémental en Python reste sous la seconde.
**Variante** : sur Holmes (`HOLMES_TRAIN`, 2 000 tokens), l'alphabet a 85 caractères, « Holmes » naît au rang 116, « Watson » au rang 484, et `HOLMES_VAL` fait 15 965 tokens.

### Ex B2.20 — Taille du vocabulaire : compression et entropie par token, de 300 à 8 000 tokens 🔬
**Réponse** (BPE octet `'gpt2'` appris sur `VERNE_TRAIN`, mesuré sur `VERNE_VAL`) :

| taille | octets par token | bits par token | bits par octet | ids utilisés |
|---|---|---|---|---|
| 300 | 1,422 | 6,124 | 4,306 | 132 |
| 500 | 2,045 | 7,499 | 3,667 | 319 |
| 1 000 | 2,560 | 8,298 | 3,241 | 770 |
| 2 000 | 3,001 | 8,715 | 2,904 | 1 410 |
| 4 000 | 3,382 | 8,857 | 2,619 | 2 023 |
| 8 000 | 3,641 | 8,843 | 2,429 | 2 342 |

**Démarche** : la compression croît de moins en moins vite : +0,62 octet par token de 300 à 500, +0,52 de 500 à 1 000, +0,44 de 1 000 à 2 000, +0,38 de 2 000 à 4 000, +0,26 de 4 000 à 8 000 ; chaque doublement rapporte moins, car les dernières fusions portent sur des suites rares. L'entropie par token monte (6,1 à 8,9 bits) : plus de tokens différents, chacun plus rare ; mais elle monte moins vite que la compression, si bien que les **bits par octet** baissent régulièrement, de 4,31 à 2,43 (rappel : bits par token = octets par token × bits par octet). Un code de Huffman sur les tokens de 8 000 coderait Verne avec environ 2,4 bits par octet (un peu plus que l'entropie), contre 4,3 avec 300 tokens. Le plafond de l'entropie à 4 000 et 8 000 tokens est en partie un effet de la petite validation : 42 203 caractères ne montrent que 2 342 des 8 000 tokens, et une entropie estimée sur peu d'occurrences est sous-estimée. À 300 tokens, seuls 132 identifiants servent : la plupart des 256 octets n'apparaissent jamais dans un texte français. Pour un petit modèle de Verne, 1 000 à 2 000 tokens est un bon compromis : au-delà, chaque doublement rapporte 8 à 13 % de compression mais double la table d'embedding et laisse beaucoup de tokens vus trop rarement pour être bien appris.
**Erreurs fréquentes** : diviser des caractères au lieu d'octets ; une entropie en logarithme naturel (en nats) ; mesurer sur le texte d'entraînement du tokenizer ; conclure de la seule courbe de compression qu'il faut le plus grand vocabulaire.
**Variante** : le pré-tokenizer `'whitespace'` donne 1,69, 2,95 et 3,48 octets par token à 300, 1 000 et 2 000 tokens (BPE appris de même) : mieux, puisqu'aucun token ne porte d'espace, mais le décodage perd les espaces et le texte rendu n'est plus le texte.

### Ex B2.21 — Tokenizer entraîné sur Holmes, appliqué à Verne (et l'inverse) : le coût de la langue 🔬
**Réponse** (octets par token sur la validation, 2 000 tokens) :

| tokenizer | Holmes | Verne |
|---|---|---|
| appris sur Holmes | 3,15 | 1,84 |
| appris sur Verne | 1,79 | 3,00 |
| mixte (les deux) | 2,97 | 2,74 |
| GPT-2 (50 257 tokens) | 3,72 | 2,62 |

**Démarche** : un tokenizer appliqué à l'autre roman perd environ 40 % de sa compression : 1,84 au lieu de 3,00 sur Verne (−39 %), 1,79 au lieu de 3,15 sur Holmes (−43 %). L'effet est **symétrique** : le surcoût ne vient pas du français, mais de l'écart entre les textes d'entraînement du tokenizer et le texte encodé. Le tokenizer mixte partage ses 2 000 tokens : il coûte 6 % à Holmes et 9 % à Verne par rapport à leur tokenizer « maison », bien moins qu'un tokenizer de l'autre langue ; le français paie un peu plus, car Holmes fournit plus de texte (505 966 caractères contre 379 133) et le français a des accents de deux octets. GPT-2, avec 25 fois plus de tokens, fait mieux que le tokenizer de Holmes sur Holmes (3,72), mais **moins bien sur Verne que le petit tokenizer de 2 000 tokens appris sur Verne** (2,62 contre 3,00) : des données d'entraînement de la bonne langue valent plus qu'un grand vocabulaire. Pour un modèle multilingue, c'est l'argument de la fiche (§202.6) : la « taxe » d'une langue se règle en la mettant dans les données du tokenizer, en proportion de son usage.
**Erreurs fréquentes** : mesurer sur le texte d'entraînement ; comparer des tokenizers de tailles différentes sans le dire (GPT-2) ; lire le tableau transposé ; conclure que le français « coûte plus » en général.
**Variante** : à 8 000 tokens, l'écart demeure : le tokenizer de Holmes fait 2,08 octets par token sur Verne (3,64 pour celui de Verne), celui de Verne 1,99 sur Holmes (3,73 pour celui de Holmes).

### Ex B2.22 — cooccurrence_matrix et ppmi 🔨
**Réponse** : les 36 tests de l'exercice passent ; sur 27 154 mots de Holmes (les 2 000 formes les plus fréquentes), ta matrice est celle d'un comptage par `scipy.sparse`, et la matrice chien / chat / os redonne les PPMI de la fiche (0,807 ; 0 ; 0,560 ; 0,823 avec $\alpha = 0{,}75$).
**Démarche** :
```python
def cooccurrence_matrix(ids, vocab_size, window=2, weighting="uniform", symmetric=True):
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError(f"ids must be 1-D, got {ids.ndim}-D of shape {ids.shape}")
    if ids.size and not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"ids must be integers, got {ids.dtype}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if weighting not in ("uniform", "harmonic"):
        raise ValueError(f"weighting must be 'uniform' or 'harmonic', not {weighting!r}")
    if ids.size and (ids.min() < 0 or ids.max() >= vocab_size):
        raise ValueError(f"every id must be in [0, {vocab_size}), got ids from {ids.min()} to {ids.max()}")
    C = np.zeros((vocab_size, vocab_size))
    for d in range(1, window + 1):
        w = 1.0 if weighting == "uniform" else 1.0 / d
        np.add.at(C, (ids[:-d], ids[d:]), w)        # the word and its context d positions to the right
        if symmetric:
            np.add.at(C, (ids[d:], ids[:-d]), w)    # ... and to the left
    return C


def ppmi(C, alpha=1.0):
    C = np.array(C, dtype=float)                    # a float copy: the input is never modified
    if C.ndim != 2:
        raise ValueError(f"C must be 2-D, got {C.ndim}-D of shape {C.shape}")
    if (C < 0).any():
        raise ValueError("C must not contain negative counts")
    total = C.sum()
    if total == 0:
        raise ValueError("C sums to 0: there is no co-occurrence to measure")
    p_w = C.sum(axis=1) / total
    c_alpha = C.sum(axis=0) ** alpha
    p_c = c_alpha / c_alpha.sum()                   # the smoothing is on the contexts (columns) only
    out = np.zeros_like(C)
    r, c = np.nonzero(C)                            # log only where C > 0: no log(0), no 0 / 0
    out[r, c] = np.maximum(0.0, np.log(C[r, c] / total / (p_w[r] * p_c[c])))
    return out
```
Les deux tableaux décalés `ids[:-d]` et `ids[d:]` donnent d'un coup toutes les paires à la distance `d` ; `np.add.at` ajoute le poids **autant de fois** qu'une paire apparaît, alors que `C[a, b] += w` avec des tableaux d'indices n'écrit qu'une fois chaque case (c'est un `C[a, b] = C[a, b] + w` en une passe). La PPMI ne calcule le logarithme que là où `C > 0` : une ligne nulle (un mot jamais vu) donne des zéros sans avertissement ni NaN. Sur les 4 000 mots de Holmes (fenêtre 2), 0,96 % seulement des cases de $\mathbf{C}$ sont non nulles : une matrice creuse. « the » porte à lui seul 5,4 % de tous les comptes, mais seulement 1 053 de ses 2 816 contextes ont une PPMI positive : la PPMI juge un contexte par rapport à ce que la fréquence de « the » laissait attendre.
**Erreurs fréquentes** : `C[a, b] += w` (3 au lieu de 4 pour `[0, 0, 0, 1]`, et des comptes de Holmes jusqu'à deux fois trop petits) ; une matrice d'entiers en `'uniform'` ; le lissage `alpha` aussi sur les lignes (0,839 au lieu de 0,823) ; `np.log2` (1,163 au lieu de 0,807) ; `np.log(C / ...)` sur toute la matrice, qui donne NaN pour une ligne nulle ; un id −1 accepté, qui lit silencieusement la dernière ligne.
**Variante** : « sherlock » et « holmes » se rencontrent 97 fois dans une fenêtre de 2 ; leur PPMI vaut 4,051 sans lissage et 4,397 avec $\alpha = 0{,}75$. Le lissage augmente la probabilité des contextes rares et baisse celle des contextes fréquents comme « holmes », dont la PPMI monte ; la plus grande PPMI de la matrice, celle d'un contexte rare, passe de 10,06 à 9,11.

### Ex B2.23 — cosine_similarity_matrix et most_similar 🔨
**Réponse** : les 26 tests de l'exercice passent ; sur 120 lignes dont 40 égales à la requête, `most_similar` rend les 5 plus petits indices des copies.
**Démarche** :
```python
def cosine_similarity_matrix(A, B=None, eps=1e-12):
    A = np.asarray(A, dtype=float)
    B = A if B is None else np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError(f"A and B must be 2-D, got shapes {A.shape} and {B.shape}")
    if A.shape[1] != B.shape[1]:
        raise ValueError(f"A and B must have the same number of columns, got {A.shape[1]} and {B.shape[1]}")
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return An @ Bn.T                                # every cosine in one matrix product


def most_similar(E, query, k=10, exclude=()):
    E, q = np.asarray(E, dtype=float), np.asarray(query, dtype=float)
    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be an int >= 1, got {k!r}")
    if q.ndim != 1 or q.shape[0] != E.shape[1]:
        raise ValueError(f"query must be a vector of length {E.shape[1]}, got shape {q.shape}")
    sims = cosine_similarity_matrix(E, q[None, :])[:, 0]
    keep = np.setdiff1d(np.arange(len(E)), np.asarray(list(exclude), dtype=int))   # removed BEFORE the top-k
    order = keep[np.argsort(-sims[keep], kind="stable")][:k]                       # ties: the smaller index
    return order, sims[order]
```
Normaliser chaque ligne une fois coûte $O(nd)$, puis un seul produit matriciel donne les $n \times m$ cosinus ; `eps` ajouté à la norme laisse une ligne nulle à 0 au lieu d'une division par zéro. Le tri **stable** garde, à égalité, l'ordre des indices ; le tri par défaut de NumPy (un tri rapide) ne le garantit pas : sur les 120 lignes de la vérification, il rend des copies dans le désordre. Retirer `exclude` avant de couper à `k` est ce qui rend l'analogie du ✏️ B2.2 juste : sans cela, les mots de la question prennent les premières places et il reste moins de `k` réponses.
**Erreurs fréquentes** : `eps` sous la racine (0,943 au lieu de 0,866 pour `[[3, 4]]` contre `[[6, 8]]` avec `eps = 0,5`) ; `np.argsort` ou `np.argpartition` sans tri stable ; `exclude` retiré après le top-k ; une liste au lieu de deux tableaux NumPy ; une requête `(1, d)` acceptée par diffusion.
**Variante** : les analogies sur les vecteurs PPMI + SVD de Holmes (la fonction de B2.24) : « he est à his ce que she est à ? » donne « her » (0,765), devant « and » et « my » ; sans exclusion, le premier mot rendu est « his », un mot de la question. « one est à two ce que three est à ? » donne « four » (0,604), et « three » sans exclusion. « mr est à sir ce que mrs est à ? » échoue (« yes », 0,432) : sur 106 000 mots, peu de relations sont assez régulières.

### Ex B2.24 — Embeddings PPMI + SVD sur Holmes : les voisins de « Holmes », « Watson » et « letter » 📦
**Réponse** (4 000 mots, fenêtre 2, $\alpha = 0{,}75$, $d = 100$, 8 voisins) :
- « holmes » : sherlock 0,80, said 0,73, he 0,61, mr 0,49, sir 0,48, then 0,47, yes 0,46, she 0,44 ;
- « watson » : doctor 0,50, now 0,45, laughing 0,43, you 0,42, dr 0,41, see 0,41, i 0,40, mister 0,40 ;
- « letter » : battered 0,46, hat 0,45, ceiling 0,44, bonnet 0,43, waistcoat 0,42, bag 0,41, mask 0,40, cooee 0,38.

**Démarche** : le code est celui de l'indice 3, complété :
```python
def ppmi_svd_24(words, n_words=4000, window=2, dim=100, alpha=0.75):
    stoi, itos = wbtext.top_vocab(words, n_words)
    v = len(itos)
    ids = wbtext.word_ids(words, stoi)                        # -1 for a word outside the vocabulary
    ids = np.where(ids < 0, v, ids)                           # one extra id for all of them: they keep their place...
    C = mylearn.embeddings.cooccurrence_matrix(ids, v + 1, window=window)[:v, :v]   # ...and their row and column go
    M = mylearn.embeddings.ppmi(C, alpha=alpha)
    svd = TruncatedSVD(n_components=dim, algorithm="arpack", random_state=0)
    E = svd.fit_transform(M) / np.sqrt(svd.singular_values_)  # U_d S_d / S_d^(1/2) = U_d S_d^(1/2)
    return E / np.linalg.norm(E, axis=1, keepdims=True), stoi, itos


def neighbours_24(E, stoi, itos, word, k=8):
    idx, sims = mylearn.embeddings.most_similar(E, E[stoi[word]], k=k, exclude=(stoi[word],))
    return [(itos[i], float(s)) for i, s in zip(idx, sims)]
```
L'id de plus pour les mots inconnus est le cœur de l'exercice : leurs paires tombent dans la ligne et la colonne `V`, qu'on jette, et deux mots qui les entourent restent à leur vraie distance. Les retirer du texte en ferait des voisins (le contrôle de la cellule s'écarte alors de 0,20). La SVD dense de la matrice 4 000 × 4 000 prend 5 à 10 s ; `scipy.sparse` et une matrice creuse (la référence) la ramènent à une seconde. Les voisins disent ce que mesure ce cosinus : des mots qui ont les **mêmes contextes**. « sherlock » précède « holmes » et partage avec lui « mr », « said », « he » ; « holmes » est un sujet de verbe de parole (« said Holmes », « Holmes said »), d'où « said », « he », « she ». « watson » est surtout appelé (« my dear Watson », « Doctor Watson ») : « doctor », « dr », « mister », et des mots de dialogue. « letter » (30 occurrences) a des voisins d'objets (« hat », « bonnet », « bag ») : des noms concrets précédés de « the », « a », « his » et suivis de « which », « of » ; avec si peu d'occurrences, le comptage ne sépare pas encore une lettre d'un chapeau. Un mot rare n'a pas assez de contextes pour un vecteur précis : les voisins de « holmes » (462 occurrences) sont les plus nets.
**Erreurs fréquentes** : retirer les mots inconnus du texte ; garder $\mathbf U_d\mathbf S_d$ (`fit_transform` seul) ; ne pas normaliser les lignes ; l'algorithme `'randomized'` (par défaut), qui donne une autre approximation (cosinus jusqu'à 0,17 de différence) ; oublier d'exclure le mot de ses propres voisins.
**Variante** : sans lissage ($\alpha = 1$), les voisins de « letter » deviennent bag 0,49, telegram 0,49, hat 0,48, issue 0,47, top 0,46 ; avec une fenêtre de 5, ils deviennent post 0,62, mail 0,62, boat 0,58, sailing 0,49, brought 0,44, et ceux de « holmes » said 0,79, sherlock 0,73, mr 0,52, very 0,50, friend 0,50 : une fenêtre plus large capte le **thème** (le courrier, le voyage), une fenêtre étroite la **fonction** grammaticale.

### Ex B2.25 — word2vec (skip-gram, échantillonnage négatif) en PyTorch sur Verne 📦
**Réponse** : 1 590 mots de vocabulaire, 60 979 mots dans le texte d'entraînement ; 10 epochs en 9 à 13 s sur deux cœurs, la loss moyenne passe de 2,774 à 2,084. Rang du second mot parmi les 1 589 voisins du premier : deux → trois 19, quatre → cinq 7, vingt → cent 11, heures → minutes 2, jours → heures 2, bombay → calcutta 1, yokohama → hong 9, train → wagon 71, paquebot → steamer 10, main → mains 59, tête → yeux 1 018, dit → répondit 1 ; rang médian 9,5 (au hasard : environ 795). Ces rangs dépendent de la graine et de l'ordre des calculs : les tiens seront différents, du même ordre.
**Démarche** :
```python
def keep_probability_25(counts, t=1e-3):
    counts = np.asarray(counts, dtype=float)
    f = counts / counts.sum()
    with np.errstate(divide="ignore"):                       # a count of 0: f = 0, kept with probability 1
        return np.minimum(1.0, np.sqrt(t / f))


def noise_distribution_25(counts, power=0.75):
    p = np.asarray(counts, dtype=float) ** power
    return p / p.sum()


def skipgram_pairs_25(ids, window=2):
    ids = np.asarray(ids, dtype=np.int64)
    centers, contexts = [], []
    for d in range(1, window + 1):                           # the context d positions to the right, then to the left
        centers += [ids[:-d], ids[d:]]
        contexts += [ids[d:], ids[:-d]]
    return np.concatenate(centers), np.concatenate(contexts)


class SkipGram25(nn.Module):
    def __init__(self, vocab_size, dim):
        super().__init__()
        self.center = nn.Embedding(vocab_size, dim)
        self.context = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.center.weight, -0.5 / dim, 0.5 / dim)   # as word2vec: small v_w,
        nn.init.zeros_(self.context.weight)                            # u_c = 0 at the start

    def forward(self, centers, contexts, negatives):
        v = self.center(centers)                                       # (B, d)
        pos = (self.context(contexts) * v).sum(dim=-1)                 # (B,): u_c . v_w
        neg = torch.bmm(self.context(negatives), v.unsqueeze(-1)).squeeze(-1)   # (B, K): u_n . v_w
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(dim=-1)).mean()


def train_word2vec_25(ids, counts, dim=100, window=2, negatives=5, t=1e-3, epochs=EPOCHS_25, batch_size=512, lr=0.01,
                      seed=0):
    ids = np.asarray(ids, dtype=np.int64)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = SkipGram25(len(counts), dim)
    keep = keep_probability_25(counts, t)
    noise = torch.as_tensor(noise_distribution_25(counts), dtype=torch.float)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        kept = ids[rng.random(len(ids)) < keep[ids]]                   # a new subsampling at each epoch
        centers, contexts = skipgram_pairs_25(kept, window)
        order = rng.permutation(len(centers))
        centers, contexts = torch.from_numpy(centers[order]), torch.from_numpy(contexts[order])
        total = 0.0
        for start in range(0, len(centers), batch_size):
            c, x = centers[start:start + batch_size], contexts[start:start + batch_size]
            neg = torch.multinomial(noise, len(c) * negatives, replacement=True).view(len(c), negatives)
            loss = model(c, x, neg)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(c)
        losses.append(total / len(centers))
    return model, losses
```
Au premier pas, `context` est nul : tous les scores valent 0, $\sigma(0) = 0{,}5$, et la loss d'une paire vaut $6 \log 2 \approx 4{,}159$ (un positif et cinq négatifs) ; la moyenne de la première epoch, 2,77, est déjà plus basse, car le modèle apprend dès les premiers mini-batches. Partir de zéro pour $\mathbf{u}$ et de petits $\mathbf{v}$ évite des scores énormes au départ : avec l'initialisation par défaut de `nn.Embedding` (une loi normale de variance 1), un produit scalaire de 100 termes vaut environ ±10 et la sigmoïde sature. Avec $t = 10^{-3}$, « fogg » est gardé une fois sur trois et « de » une fois sur sept : c'est ce qui laisse les mots moins fréquents peser. On garde la table `center`, celle que la fiche note $\mathbf{E}$ ; `context` sert à prédire. Sur tout le texte, environ 35 700 mots sont gardés à chaque epoch (l'espérance du tirage), sur 60 979.
**Erreurs fréquentes** : le signe des négatifs ($\log \sigma(s)$ au lieu de $\log \sigma(-s)$ : le modèle rapproche les mots tirés au hasard, rang médian 346,5 au lieu de 9,5 avec la graine 0) ; la somme au lieu de la moyenne sur le batch (le learning rate effectif est multiplié par 512) ; l'initialisation par défaut ; les contextes d'un seul côté ; une probabilité de garder supérieure à 1, qui ne change rien au tirage mais trahit la formule ; le même sous-échantillonnage à toutes les epochs.
**Variante** : avec $t = 10^{-5}$ (le réglage de l'article pour un milliard de mots), « fogg » n'est plus gardé que 3 fois sur 100 et chaque epoch ne voit qu'environ 5 500 mots : le rang médian monte à 108,5. Avec $d = 50$, il vaut 6,5 (en 8 s) ; avec $K = 15$ négatifs, 15,5 (en 19 s, la loss de départ plus haute, 4,20, puisqu'elle somme 15 termes de plus) : sur un si petit texte, ces réglages comptent moins que le sous-échantillonnage.

### Ex B2.26 — Prédire les voisins de « Fogg » et de « Passepartout » avant de les calculer 🔮
**Réponse** : a) **B** : les deux premiers voisins de « fogg » sont « mr » (0,76) et « phileas » (0,67) ; b) **False** : 3 noms de personnages seulement parmi les 10 voisins de « passepartout » (fix, fogg, phileas). Sur dix entraînements (quatre graines, trois autres réglages de la taille de batch et du learning rate, `history_chB2.py`), les deux premiers voisins de « fogg » sont toujours « phileas » et « mr », et « passepartout » n'a jamais plus de 4 personnages parmi ses 10 voisins.
**Démarche** : le cosinus de word2vec rapproche des mots qui ont les **mêmes contextes** (§202.8). « Mr. Phileas Fogg » revient sans cesse : « mr », « phileas » et « fogg » partagent leurs voisins de gauche (« dit », « répondit », « que ») et se servent de contexte les uns aux autres, si bien que leurs vecteurs s'alignent ; les autres personnages ne viennent qu'ensuite (fix 0,48, passepartout 0,46). « passepartout » est surtout un **sujet** (« Passepartout répondit », « … dit Passepartout ») : ses voisins sont des mots qui occupent les mêmes places grammaticales, « lui » (0,54), « il » (0,49), « son », « s », « un », « qui », presque tous parmi les 40 mots les plus fréquents du roman (rangs 5 à 41). Sur 72 000 mots, les mots-outils fréquents ont des contextes très variés et des vecteurs bien estimés ; un nom propre partage avec eux sa position dans la phrase plus que son sens. C'est le biais de fréquence des petits corpus : avec des milliards de mots, les voisins d'un nom seraient plus « sémantiques ».
**Erreurs fréquentes** : confondre « apparaître ensemble » (« Phileas » et « Passepartout » dans la même scène) et « avoir les mêmes contextes » ; croire que les embeddings d'un roman captent des rôles (héros, détective) ; juger sur une seule graine sans regarder la stabilité.
**Variante** : avec les mêmes vecteurs, les voisins de « aouda » sont mrs 0,88 (« Mrs. Aouda »), puis achever, soins, usage ; ceux de « fix » passepartout 0,55, fogg 0,48, son, attentivement, inspecteur, passeport : « Fix » et « Passepartout » sont souvent sujets des mêmes verbes, et « l'inspecteur Fix » a, lui, un titre de métier.

### Ex B2.27 — Lire une carte PCA/UMAP d'embeddings : groupes, axes et effet de la fréquence 📈
**Réponse** : a) **False** : sur la carte (1), les mots fréquents sont dispersés dans le nuage ; la corrélation de rang entre la fréquence et l'axe horizontal vaut 0,14 (l'axe vertical : −0,23). b) **True** : sur la carte (2), les mots fréquents forment une tache en bas à gauche ; les 10 voisins sur la carte des 100 mots les plus fréquents sont eux aussi parmi les 100 plus fréquents 48 fois sur 100, contre 6 au hasard. Sur les dix entraînements de B2.26, la corrélation avec le premier axe ne dépasse jamais 0,19 en valeur absolue, et cette part va de 21 à 56 sur 100.
**Démarche** : la PCA garde les deux directions de plus grande variance de 1 590 vecteurs de dimension 100 : elles mêlent beaucoup de facteurs, et la fréquence n'est que l'un d'eux, d'où une couleur sans gradient. UMAP, lui, préserve les **voisinages** (ch. 12) : comme les mots fréquents ont surtout des voisins fréquents (B2.26), ils se retrouvent ensemble sur la carte. Sur la carte (3), les nombres (part des 3 voisins du même groupe : 0,86), les lieux (0,77) et les parties du corps (0,71) se regroupent ; le temps (0,27) et les transports (0,29) se mêlent aux autres : « heures » et « jours » suivent des nombres (« vingt heures »), comme « minutes » dans la carte de la fiche, et « train » ou « mer » partagent des contextes de lieux (« à bord du », « le train de Calcutta »). Les distances **entre** les groupes d'un UMAP ne se lisent pas : l'algorithme ne les préserve pas.
**Erreurs fréquentes** : lire un gradient dans quelques points jaunes isolés ; conclure d'une tache sur l'UMAP que la fréquence est un axe de l'espace ; lire la distance entre deux taches d'un UMAP ; oublier que ces cartes dépendent de la graine (les tiennes sont différentes, pas leurs tendances).
**Variante** : avec `n_neighbors=5` ou 50 au lieu de 15, la part des voisins fréquents des mots fréquents reste de 50 et 49 sur 100 : l'effet de la fréquence n'est pas un artefact du réglage d'UMAP.

### Ex B2.28 — Embeddings de phrases (MiniLM, mean pooling) et recherche sémantique dans Holmes 📦
**Réponse** : `embed_28` redonne l'embedding de référence (écart au plus de l'ordre de $10^{-6}$), et les six requêtes trouvent toutes un premier passage du bon conte : la fiancée disparue → *The Noble Bachelor* (0,646), le serpent du ventilateur → *The Speckled Band* (0,649), les hommes roux → *The Red-Headed League* (0,468), la pierre bleue dans l'oie → *The Blue Carbuncle* (0,496), le mendiant → *The Man with the Twisted Lip* (0,570), la gouvernante aux cheveux coupés → *The Copper Beeches* (0,514). L'index des 1 055 passages se calcule en 20 à 30 s la première fois.
**Démarche** :
```python
def embed_28(texts, tok, model, batch_size=32, max_length=256):
    out = []
    for start in range(0, len(texts), batch_size):
        batch = tok(list(texts[start:start + batch_size]), padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt")
        with torch.inference_mode():
            h = model(**batch).last_hidden_state                    # (B, T, 384)
        m = batch["attention_mask"].unsqueeze(-1).float()           # (B, T, 1)
        out.append(F.normalize((h * m).sum(dim=1) / m.sum(dim=1), dim=1))
    return torch.cat(out).numpy()


def search_28(query, index, k=5):
    q = embed_28([query], SM_28.tokenizer, SM_28.model)[0]
    return mylearn.embeddings.most_similar(index, q, k=k)
```
Le masque retire le padding de la moyenne : sans lui, « Holmes smiled. » aurait un autre vecteur seul et au milieu de textes longs. Les premiers passages ne reprennent presque aucun mot de la requête (« ventilator » mis à part) : « vanished on the morning of the wedding » trouve « When did she vanish, then? At the wedding breakfast. », « a precious blue stone in the crop of a Christmas goose » trouve un dialogue sur « your hat » et « your bird ». Les cosinus de 0,47 à 0,65 n'ont pas d'échelle absolue : un seuil « pertinent au-dessus de 0,5 » rejetterait ici les bons passages des hommes roux et de l'oie, et e5 donne des cosinus tous au-dessus de 0,76 (§202.10). Seul le classement compte, et il s'évalue sur un jeu de requêtes.
**Erreurs fréquentes** : la moyenne sans le masque ; `max_length=512` (le modèle lit alors ce que sa fiche tronque) ; oublier la normalisation (le produit scalaire n'est plus un cosinus) ; `model.train()` ou un calcul avec gradient (plus lent, et du dropout) ; chercher avec `index @ q` puis `argsort` sans tri stable.
**Variante** : trois requêtes de plus : « a king afraid that a photograph will be used against him » trouve *A Scandal in Bohemia* (0,527), « a thumb cut off by a hydraulic press » *The Engineer’s Thumb* (0,423, le troisième passage vient d'un autre conte), « a coronet broken in the banker's house at night » *The Beryl Coronet* (0,600). Pour Verne, `wbtext.try_sentence_model("e5")` et `embed(textes, kind="passage")`, `kind="query"` : les mêmes fonctions, avec les préfixes de e5.

### Ex B2.29 — Statique contre contextuel : le même mot dans deux phrases 🔬
**Réponse** :

| mot | contextuel, même sens | contextuel, sens différents | statique |
|---|---|---|---|
| bank | 0,847 | 0,749 | 1 |
| match | 0,824 | 0,803 | 1 |
| ring | 0,885 | 0,838 | 1 |

**Démarche** :
```python
def contextual_vector_29(sentence, word, tok, model):
    start = re.search(rf"\b{re.escape(word)}\b", sentence).start()
    end = start + len(word)
    batch = tok(sentence, return_tensors="pt", return_offsets_mapping=True)
    offsets = batch.pop("offset_mapping")[0].tolist()                 # (start, end) of each token in the sentence
    keep = [k for k, (a, b) in enumerate(offsets) if b > a and a < end and b > start]   # special tokens: (0, 0)
    with torch.inference_mode():
        h = model(**batch).last_hidden_state[0]                       # (T, 384)
    return h[keep].mean(dim=0).numpy()


def static_vector_29(word, tok, model):
    ids = tok(word, add_special_tokens=False)["input_ids"]
    return model.get_input_embeddings().weight[ids].mean(dim=0).detach().numpy()


def sense_means_29(vectors, senses):
    V = np.asarray(vectors, dtype=float)
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = V @ V.T
    i, j = np.triu_indices(len(senses), k=1)                          # each pair of uses once
    same_sense = np.array(senses)[i] == np.array(senses)[j]
    return float(S[i, j][same_sense].mean()), float(S[i, j][~same_sense].mean())
```
Le vecteur statique est la même ligne de la table dans les six phrases : son cosinus vaut 1, quelle que soit la phrase, et ne mesure rien. Le vecteur contextuel change d'une phrase à l'autre, et pour les trois mots deux emplois du même sens sont en moyenne plus proches que deux emplois de sens différents : de 0,098 pour « bank », 0,047 pour « ring », mais seulement 0,021 pour « match ». Tous les cosinus restent élevés (au-dessus de 0,6 ; 0,63 au plus bas, entre deux emplois de « bank ») : la sortie de MiniLM garde beaucoup du mot lui-même et de la phrase entière, car il a été entraîné à résumer des phrases (§202.10), pas à distinguer les sens d'un mot ; un encodeur entraîné sur des tokens masqués (BERT) sépare d'ordinaire mieux les sens dans ses couches intermédiaires.
**Erreurs fréquentes** : prendre le token `[CLS]` ou le premier sous-mot seul (« Merryweather » en a plusieurs) ; le vecteur statique pris à la sortie de `model.embeddings` (positions et normalisation ajoutées : il change alors d'une phrase à l'autre) ; compter la diagonale ou chaque paire deux fois dans les moyennes ; conclure sur un seul couple de phrases.
**Variante** : la sortie du 4ᵉ bloc (`output_hidden_states=True`, `hidden_states[4]`) sépare un peu mieux « match » : 0,878 contre 0,849, et donne 0,892 contre 0,827 pour « bank », 0,945 contre 0,909 pour « ring ».

### Ex B2.30 — Sauvegarder un tokenizer en JSON et écrire son test de non-régression 🛠️
**Réponse** : `tokenizer.json` se recharge à l'identique, `golden.json` fige les 640 ids du texte de référence ; le test passe sur le tokenizer livré et échoue sur les trois copies abîmées.
**Démarche** :
```python
def deliver_30(tok, folder, reference_text):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tok_path, golden_path = folder / "tokenizer.json", folder / "golden.json"
    tok.save(tok_path)
    golden = {"text": reference_text, "ids": tok.encode(reference_text), "vocab_size": len(tok.vocab_)}
    golden_path.write_text(json.dumps(golden, ensure_ascii=False), encoding="utf-8")
    return tok_path, golden_path


def test_tokenizer_regression_30():
    tok = BPETokenizer.load(TOKENIZER_PATH)
    golden = json.loads(Path(GOLDEN_PATH).read_text(encoding="utf-8"))
    ids = tok.encode(golden["text"])
    assert len(tok.vocab_) == golden["vocab_size"], f"expected {golden['vocab_size']} tokens, got {len(tok.vocab_)}"
    first = next((k for k, (a, b) in enumerate(zip(ids, golden["ids"])) if a != b), None)
    assert ids == golden["ids"], f"expected the frozen ids; first difference at position {first}"
    assert tok.decode(ids) == golden["text"], "expected decode(encode(text)) == text"
```
À côté des poids, on committe `tokenizer.json` **et** `golden.json` : le test protège le couple modèle-tokenizer. Le texte de référence contient des accents, « € », un emoji et des idéogrammes pour exercer tous les chemins (octets de 2, 3 et 4, fusions et octets seuls). La copie sans la dernière fusion donne les mêmes ids pour presque tout texte (la 1 000ᵉ fusion est rare) : seule la taille du vocabulaire la trahit, d'où le premier `assert`. On régénère `golden.json` seulement quand on **veut** changer de tokenizer, avec un nouveau modèle entraîné dessus : c'est une décision d'équipe, consignée dans le commit, jamais un correctif pour faire passer le test.
**Erreurs fréquentes** : un test qui relit le tokenizer **en mémoire** au lieu du fichier ; un test qui recalcule les ids attendus avec le même tokenizer (il passe toujours) ; oublier la taille du vocabulaire, ou ne compter que les ids du texte (`len(ids)`, déjà vérifié par l'égalité des ids) ; `json.dumps` sans `ensure_ascii=False` (correct, mais illisible dans une revue de code) ; un chemin relatif, que le test, lancé ailleurs, ne trouve pas.
**Variante** : figer aussi l'empreinte SHA-256 de `tokenizer.json` (`hashlib.sha256(path.read_bytes()).hexdigest()`) : le test attrape alors toute modification du fichier, mais échoue aussi pour un simple changement d'indentation qui ne change aucun id. On garde les deux : l'empreinte dit « le fichier a changé », les ids disent si cela compte.

### Ex B2.31 — Défi : la meilleure compression sans perte de Verne avec 2 000 tokens, en moins de 2 min de CPU 🏆
**Réponse** (référence) : **3,437 octets par token** sur `VERNE_VAL` (12 602 tokens pour 43 315 octets), en 1 s environ, entraînement et encodage compris : 14,5 % de mieux que le BPE de B2.20 (3,001), et autant sur le texte tenu à l'écart du contrôle (14,4 %).
**Démarche** : deux idées, chacune mesurée seule.
1. **Pas de pré-tokenisation à l'intérieur d'une ligne.** Le pré-tokenizer `'gpt2'` interdit à un token de contenir deux mots ; sans lui, BPE apprend des tokens à cheval sur les espaces, qui sont les suites les plus fréquentes d'un roman. `tokenizers` le fait en une seconde : `pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)` ne découpe rien et code les octets comme GPT-2, et chaque ligne du texte est un « mot » de l'entraîneur. Seule, cette idée donne 3,376 octets par token avec les fusions appliquées par rang (+12,5 %). Les plus longs tokens appris : « Sir Francis Cromart », « brigadier génér », « Passepartout, », « Phileas Fogg, » ; 199 tokens contiennent une espace intérieure, et 1 535 des 2 000 servent sur la validation. Ton `BPETokenizer` fait la même chose en Python : `pre_tokenizer=None`, entraîné sur la liste des lignes (`text.splitlines(keepends=True)`), puis chaque ligne encodée à part : 14 s pour l'entraînement de la référence, 3,376 octets par token.
2. **La segmentation la plus courte.** À vocabulaire fixé, appliquer les fusions par rang ne donne pas forcément le moins de tokens ; une programmation dynamique sur les octets le garantit (`best[j] = min(best[i] + 1)` sur les tokens `data[i:j]`), en $O(n \times L)$ pour $n$ octets et des tokens d'au plus $L$ octets, moins d'une seconde ici. Seule, elle fait passer le BPE de B2.20 de 3,001 à 3,074 (+2,4 %).

Le code complet est dans `05_solutions.ipynb` (`gpt2_byte_table`, `LinesTokenizer31`, `method_31`). Sur quatre autres découpages de Verne (un dixième du texte en validation, le reste en entraînement), la méthode fait 3,288 à 3,399 octets par token, 14 à 16 % de mieux que le BPE de B2.20 sur chacun, et le BPE avec la seule segmentation la plus courte reste 2 à 3 % au-dessus : l'objectif de 3,20 demande une vraie idée sur ce que contiennent les tokens.
Ce qui gagne ici coûte ailleurs : des tokens de plusieurs mots rendent les séquences plus courtes, mais plus rares (une suite comme « de la » n'est plus apprise comme « de » puis « la ») ; un modèle de langue verrait des tokens peu fréquents, et la segmentation la plus courte peut changer brutalement quand une phrase change d'un caractère. C'est pourquoi les tokenizers des modèles gardent une pré-tokenisation : une bonne compression n'est qu'un critère parmi d'autres.
**Erreurs fréquentes** : plus de 2 000 tokens (256 octets **plus** 2 000 fusions) ; un pré-tokenizer `'whitespace'`, qui perd les espaces ; un vocabulaire sans les 256 octets, qui ne sait plus coder un caractère absent de l'entraînement ; un token qui dépend de ses voisins (un code « avec contexte » n'est plus un tokenizer) ; apprendre sur la validation, ce que le contrôle voit : la référence qui ajouterait `VERNE_VAL` à son texte d'entraînement passerait de 3,437 à 3,551 octets par token, sans gagner autant sur le texte tenu à l'écart, et le contrôle la refuse ; apprendre sur la validation seule ferait des tokens absents de `VERNE_TRAIN` (22 de 4 octets ou plus), que la règle 3 signale ; réutiliser un tokenizer appris d'avance dans une autre cellule : le contrôle, un texte que la méthode n'a jamais vu, la fait vraiment s'entraîner, et son temps compte aussi.
**Variante** : la même méthode à 1 000 tokens fait 2,777 octets par token (2,560 pour le BPE de B2.20), à 4 000 tokens 4,198 (3,382) : le gain grandit avec la taille, car un vocabulaire plus grand a la place d'apprendre plus de suites de mots.

### Ex B2.32 — Embeddings figés et régression logistique : une baseline, avec son intervalle 📦
**Réponse** : accuracy de test **0,835** (`acc_32` = 0,8350), intervalle bootstrap à 95 % **[0,7975 ; 0,8700]** ; l'accuracy d'entraînement est de 0,934. Les embeddings prennent environ 2 s sur deux cœurs, la régression logistique moins d'une seconde.
**Démarche** :
```python
def frozen_classifier_32(X_train, y_train):
    return LogisticRegression(C=10.0, max_iter=1000).fit(X_train, y_train)

X_TRAIN_32 = SM_CLF.embed(list(REVIEWS_TRAIN.text))
X_TEST_32 = SM_CLF.embed(list(REVIEWS_TEST.text))
pred_32 = frozen_classifier_32(X_TRAIN_32, Y_TRAIN).predict(X_TEST_32)
acc_32 = accuracy(Y_TEST, pred_32)
ci_32 = STATS.bootstrap_ci(accuracy, Y_TEST, pred_32, n_boot=1000, seed=0)
```
L'encodeur ne voit jamais les labels : il fournit des features, et seul un modèle linéaire apprend (la même idée que l'extraction de features de B1). Un intervalle d'environ ± 3,6 points autour de 0,835 correspond à ± 14 phrases sur 400 : la règle de pouce de B9, $\sqrt{p(1-p)/n} = \sqrt{0{,}835 \times 0{,}165 / 400} \approx 0{,}019$, fois 1,96, le redit. L'écart entre l'entraînement (0,934) et le test (0,835) vient en partie des adjectifs **nouveaux** du test : le modèle a appris des directions de l'espace des embeddings liées aux huit adjectifs de l'entraînement, et les adjectifs du test n'y tombent qu'à peu près. Le test sans adjectif commun mesure ce qui se généralise, pas ce qui se mémorise.
**Erreurs fréquentes** : rapporter l'accuracy d'entraînement ; garder le `C` par défaut (1) ; appeler `bootstrap_ci(accuracy(...), ...)` avec un nombre au lieu de la fonction ; rééchantillonner les embeddings au lieu des prédictions (l'intervalle porte sur le **test**, le modèle est fixé) ; mélanger l'ordre de `Y_TEST` et de `pred_32`.
**Variante** : avec `C = 1`, l'accuracy de test tombe à 0,7725 [0,732 ; 0,813] : la régularisation plus forte écrase des directions utiles quand il y a 384 features et seulement 800 phrases. Le choix de `C` se ferait sur une validation séparée, jamais sur ce test.

### Ex B2.33 — Fine-tuner le dernier bloc de MiniLM, le reste gelé 📦
**Réponse** : accuracy de test **0,958** après 8 epochs (≈ 20 à 30 s sur deux cœurs ; la référence précalculée, même recette et même graine, donne 0,9575), **1 775 234** paramètres apprennent (1 774 464 pour le dernier bloc, 770 pour la tête) sur 22 713 986, soit 7,8 %.
**Démarche** : la fonction complète est dans `05_solutions.ipynb` ; les trois points qui comptent :
```python
model = copy.deepcopy(model)                       # 1. a copy: SM_CLF.model stays the frozen encoder of B2.28-B2.32
for p in model.parameters():
    p.requires_grad_(False)
for p in model.encoder.layer[-1].parameters():     # 2. only the last block learns
    p.requires_grad_(True)
opt = torch.optim.AdamW([{"params": block.parameters(), "lr": lr_block},   # 3. two groups, nothing frozen in them
                         {"params": head.parameters(), "lr": lr_head}])
```
Pendant l'entraînement, `mean_pool_33` garde le graphe : le gradient part de la tête, traverse la moyenne et ne remonte que dans le dernier bloc, puisque les autres n'ont pas `requires_grad`. La passe avant traverse toujours les six blocs : le gain est en mémoire (pas d'activations à garder pour les blocs gelés, pas d'états d'AdamW pour leurs poids) et en calcul de la passe arrière. Un fine-tuning complet demanderait des états d'optimiseur pour 22,7 millions de paramètres au lieu de 1,8, et risquerait davantage de sur-apprendre 800 phrases.
**Erreurs fréquentes** : entraîner `SM_CLF.model` lui-même (les cellules suivantes et B2.34 n'ont plus l'encodeur d'origine) ; donner `model.parameters()` à AdamW (le weight decay modifie alors les poids gelés, même sans gradient) ; normaliser la moyenne (la tête apprend quand même, mais ce n'est plus le contrat) ; prédire en mode `train()` (le dropout rend les prédictions aléatoires) ; oublier la tête dans `n_trainable_33`.
**Variante** : relance avec `seed=1` puis `seed=2` (une autre tête de départ, un autre ordre des phrases). Réponse : 0,9525 et 0,955 sur le test, contre 0,9575 pour la graine 0 ; la courbe par epoch, elle, oscille (de 0,86 à 0,945 entre deux epochs voisines pour la graine 0). Une seule graine suffit à classer ces deux approches, mais pas à départager deux recettes de fine-tuning proches (B9).

### Ex B2.34 — Prédire : figé contre fine-tuné, l'écart dépasse-t-il le bruit ? 🔮
**Réponse** : a) **vrai** : l'écart apparié est de +0,123 (0,958 contre 0,835), intervalle à 95 % **[0,088 ; 0,160]**, loin de 0 ; McNemar compte 54 phrases que seul le fine-tuné réussit et 5 que seul le figé réussit (p ≈ 4 × 10⁻¹⁰). b) **C**, « mais » : 29 % d'erreurs pour le modèle figé (« bien que » 22 %, « négation » 15 %, « simple » 0 %).
**Démarche** : a) Le bruit d'un test de 400 phrases est de quelques points (B2.32) ; un écart apparié porte sur les **mêmes** phrases, et les 341 phrases sur lesquelles ils sont d'accord (329 réussies par les deux, 12 ratées par les deux) n'y ajoutent aucune variance : seuls les 59 désaccords comptent, et ils penchent à 54 contre 5. b) Dans « mais » comme dans « bien que », les deux avis opposés ont les **mêmes mots** (✋ de §202.11) : seule la construction dit lequel compte, et une moyenne de vecteurs la voit mal. « bien que » fait un peu moins d'erreurs : les vecteurs contextuels de MiniLM portent déjà un peu de la construction, inégalement selon le mot de liaison, et la mesure seule le dit. « not » est un mot, que la moyenne garde : la négation est plus facile qu'on ne le croit pour un encodeur contextuel, mais pas gratuite (15 % d'erreurs).
**Erreurs fréquentes** : juger l'écart avec deux intervalles séparés (ils se chevauchent moins qu'on ne le croit, mais la bonne mesure est appariée) ; croire que « not » est le cas le plus dur parce qu'il l'est pour un sac de mots **sans** contexte ; oublier qu'un écart mesurable ne dit rien du coût.
**Variante** : si l'écart n'avait été que d'un point, l'intervalle apparié aurait contenu 0 : on garderait le modèle figé, moins cher et sans copie à maintenir, et l'on chercherait d'abord plus de données de test (B9, `sample_size_for_gap`).

### Ex B2.35 — Lire les écarts par construction de phrase, avec leurs intervalles 📈
**Réponse** : `n_shown_35` = **3** (négation, mais, bien que), `largest_35` = **"C"** (mais, +0,24).

| construction | fine-tuné | figé | écart | intervalle à 95 % |
|---|---|---|---|---|
| simple | 1,00 | 1,00 | 0,00 | [0,00 ; 0,00] |
| négation | 1,00 | 0,85 | +0,15 | [0,08 ; 0,23] |
| mais | 0,95 | 0,71 | +0,24 | [0,16 ; 0,32] |
| bien que | 0,88 | 0,78 | +0,10 | [0,02 ; 0,18] |

**Démarche** : la même fonction de B9, sur 100 phrases au lieu de 400 : les intervalles sont environ deux fois plus larges ($\sqrt{4} = 2$). Sur « simple », les deux modèles font tout juste : il n'y avait rien à gagner, l'intervalle est réduit à 0. Le plus grand écart (« mais ») n'a pas l'intervalle le plus étroit : la largeur dépend du nombre de **désaccords**, pas de la taille de l'écart. Avec quatre sous-groupes, une correction de Bonferroni (α = 0,05 / 4) élargit chaque intervalle : « bien que », dont la borne basse n'est qu'à 0,02, est le seul verdict qui pourrait basculer ; « négation » et « mais » restent nets.
**Erreurs fréquentes** : compter les écarts positifs au lieu des intervalles qui excluent 0 ; calculer `paired_bootstrap_diff` sur tout le test au lieu des 100 phrases du groupe ; laisser pandas trier les constructions par ordre alphabétique (`groupby` le fait par défaut, `sort=False` l'évite) ; lire « bien que » comme un gain sûr sans dire que sa borne est près de 0.
**Variante** : le même tableau avec le fine-tuning de **ta** B2.33 (`predict_33(model_33, head_33, …)`) : avec la recette et la graine du contrat, tu retrouves les mêmes prédictions à l'arrondi près, donc le même tableau.
