# B2 · Tokenisation et embeddings — fiche de cours

> **Ce que tu sauras faire.** Un modèle de langue lit des nombres : la **tokenisation** découpe le texte en morceaux numérotés, les tokens, puis la **table d'embedding** remplace chaque numéro par un vecteur. Tu vas des octets d'un texte à ton propre tokenizer BPE et à ce que coûte un texte selon sa langue, puis des vecteurs de mots (PPMI et SVD, word2vec) à une recherche sémantique sur Holmes. Ce chapitre bonus est propre au workbook : cette fiche est le cours.

| | |
|---|---|
| **Livre** | — (chapitre propre au workbook ; sections 202.1 à 202.10, 202 = bonus B2) |
| **Temps total estimé** | ≈ 19 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 17,5 h, 18 flashcards ≈ 0,6 h ; parcours rapide ≈ 9 h |
| **Prérequis** | 0A (chaînes, UTF-8, `re`) · 0B (cosinus) · ch. 6 (entropie, Huffman) · ch. 12 (one-hot, PCA, SVD, information mutuelle) · ch. 13 (régression logistique) · ch. 17 (sigmoïde, log-sum-exp) · ch. 18 (règle de la chaîne) · ch. 20 (boucle PyTorch) · ch. 22 (vocabulaire, `encode`, `decode`) · ch. 24 (`nn.Embedding`) · B1 (embeddings pré-entraînés, fiches modèles) |
| **Fichiers du chapitre** | `02_exercices.md` (quiz, rappels, papier, réflexion, entretien) · `03_notebook.ipynb` · `04_indices.md` · `05_solutions.md` et `05_solutions.ipynb` · `06_mes_reponses.md` · `flashcards.csv` |
| **mylearn** | `tokenizer.py` : `get_pair_counts` et `merge_pair` (B2.15), `BPETokenizer.fit` (B2.16), `encode`, `decode` et `tokenize` (B2.17) ; `pre_tokenize`, `save` et `load` sont fournis · `embeddings.py` : `cooccurrence_matrix` et `ppmi` (B2.22), `cosine_similarity_matrix` et `most_similar` (B2.23). Le tokenizer resservira en B3 (un mini-GPT sur des tokens BPE), `most_similar` en B4 (recherche dense) |

**Dans l'ordre 2026** : ce chapitre vient après B7 (la mise en production) et ouvre la piste texte : il prépare B3 (attention et Transformers), dont le mini-GPT lit les tokens de ton `BPETokenizer`, puis B4 (les grands modèles de langage), dont la recherche dense reprend ton cosinus.

## Feuille de route

**Objectif en une phrase :** passer de « un modèle lit du texte » à « je sais en quels nombres il le lit, combien ça coûte, et comment ces nombres deviennent des vecteurs qui ont un sens ». **Temps :** ≈ 19 h ; parcours rapide ≈ 9 h.

1. ☐ **Lis** §202.1 et §202.2 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q3, rappel R2 → ✏️ B2.1.
2. ☐ **Lis** §202.3 et §202.4 (regarde l'animation des fusions) → quiz Q4 à Q6, rappel R3 → ✏️ B2.3, B2.4, 🗣️ B2.10, 📄 B2.12.
3. ☐ **Lis** §202.5 et §202.6 → quiz Q7, Q8 → 🧮 B2.8, ⚖️ B2.11 (la langue) → **notebook** parties A à C (B2.13 à B2.21 ; le bac à sable des tokenizers après le 🔮 B2.14).
4. ☐ **Lis** §202.7 et §202.8 → quiz Q9, Q10, rappel R1 → ✏️ B2.5, B2.6, ∂ B2.7, 🧮 B2.9 → **notebook** partie D (B2.22 à B2.27).
5. ☐ **Lis** §202.9 et §202.10 → quiz Q11, Q12 → ✏️ B2.2, ⚖️ B2.11 (les vecteurs) → **notebook** partie E (B2.28 à B2.31), §202.11 et partie F (parcours C), puis la **partie 0**.
6. ☐ **Entretien** B2.E1 à B2.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 202.1 Du texte aux nombres | Q1, R2 | | B2.13 | E1 |
| 202.2 Unicode, UTF-8, normalisation | Q2, Q3 | B2.1 | B2.18 | |
| 202.3 Byte Pair Encoding | Q4, R3 | B2.3, B2.4, B2.10, B2.12 | B2.15, B2.16, B2.17, B2.20, B2.31 | E1, E2 |
| 202.4 BPE au niveau octet, tokens spéciaux | Q5, Q6 | B2.4 | B2.16, B2.17, B2.18, B2.30 | E3 |
| 202.5 WordPiece, Unigram, SentencePiece | Q7 | | B2.13, B2.19, B2.30 | E2 |
| 202.6 Coûts et biais de la tokenisation | Q8, R3 | B2.8, B2.11 | B2.14, B2.20, B2.21, B2.31 | |
| 202.7 One-hot et `nn.Embedding` | Q9, R1 | B2.5, B2.9 | B2.25 | E3 |
| 202.8 Embeddings distributionnels | Q10 | B2.6, B2.7 | B2.22, B2.24, B2.25 | |
| 202.9 Géométrie des embeddings | Q11, Q12 | B2.2, B2.11 | B2.23, B2.24, B2.26, B2.27 | E4 |
| 202.10 Embeddings contextuels et de phrases | Q11, R1 | | B2.28, B2.29 | E4, E5 |
| 202.11 Classer des textes avec un encodeur | | | B2.32 à B2.35 | |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Expliquer** le compromis entre caractères, mots et sous-mots, et **manipuler** Unicode, UTF-8 et la normalisation d'un texte.
2. **Implémenter** BPE (entraînement, encodage, décodage) et le **valider** contre la bibliothèque `tokenizers`.
3. **Comparer** des tokenizers réels (BPE octet, WordPiece, Unigram) et **mesurer** leur coût selon la langue.
4. **Relier** `nn.Embedding` à un produit one-hot × matrice, et **entraîner** des embeddings word2vec en PyTorch.
5. **Construire** des embeddings par co-occurrences (PPMI et SVD) et les **interroger** (voisins, analogies).
6. **Utiliser** des embeddings de phrases pour une recherche sémantique, et **discuter** leurs biais.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** pas de mini-projet pour un bonus, mais ton `BPETokenizer` nourrit le mini-GPT de B3 (🔬 B3.26), `cosine_similarity_matrix` la recherche dense du RAG de B4, et le projet final s'il porte sur du texte.
> - **Entretien :** « pourquoi des sous-mots ? » (💼 B2.E1), « explique BPE, puis WordPiece » (B2.E2), « et si l'on change de tokenizer sans réentraîner ? » (B2.E3), « qu'est-ce qu'un embedding ? » (B2.E4), « une recherche sémantique sur tes documents » (B2.E5).
> - **Métier :** avant tout projet de LLM, compter ce que coûtent tes textes en tokens (la facture, la fenêtre de contexte, la latence) et brancher une recherche par le sens : deux gestes de la première semaine.
> - **Ce que tu sauras montrer :** un tokenizer BPE écrit de zéro qui apprend exactement les fusions de `tokenizers`, sauvegardé en JSON sous un test de non-régression, et une recherche sémantique sur les passages de Holmes.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ B2.1, 🔮 B2.14, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un modèle de langue ne voit que des **identifiants** : le **tokenizer** découpe le texte en tokens et les numérote ; modèle et tokenizer sont indissociables.
2. Caractères : séquences longues. Mots : vocabulaire énorme et **mots inconnus**. **Sous-mots** : les mots fréquents restent entiers, les rares se découpent.
3. Un texte est une suite de **points de code** Unicode, qu'UTF-8 écrit avec **1 à 4 octets** ; deux chaînes identiques à l'écran peuvent différer en mémoire (NFC, NFD).
4. **BPE** apprend une **liste ordonnée de fusions** : à chaque étape, la paire voisine la plus fréquente devient un token. Cette liste et l'alphabet **sont** le tokenizer.
5. Pour encoder, on applique les fusions **par rang** (la plus ancienne d'abord) à l'intérieur de chaque **pré-token** ; décoder, c'est recoller les octets.
6. Le **BPE au niveau octet** part des 256 octets : aucun texte n'a de token inconnu. Les **tokens spéciaux** (`<|endoftext|>`, `[CLS]`, `[PAD]`) ne sont jamais découpés.
7. La **fertilité** (tokens par mot) dépend de la langue : avec GPT-2, un texte coûte 2 fois plus de tokens en français qu'en anglais, plus de 20 fois dans certaines langues. Or on paie, on attend et on remplit le contexte **au token**.
8. `nn.Embedding` est une **table** de forme $(V, d)$ : lire la ligne $i$ revient à multiplier un one-hot par la table, et seules les lignes lues reçoivent un gradient.
9. **Un mot se définit par ses voisins** : la PPMI des co-occurrences réduite par SVD, ou word2vec, qui distingue les vrais contextes de mots tirés au hasard, rapprochent par le **cosinus** les mots de sens proche.
10. Ces vecteurs **statiques** ont un sens par mot et héritent des stéréotypes du corpus ; les Transformers donnent des embeddings **contextuels**, et un **embedding de phrase** (mean pooling) permet la recherche sémantique.

![La carte du chapitre : « Le chat dort. » devient cinq tokens de GPT-2 numérotés, chaque identifiant lit sa ligne de la table d'embedding, et l'on obtient cinq vecteurs](figures/carte.png)

*À regarder : les deux moitiés du chapitre ; la tokenisation s'arrête aux identifiants, les embeddings commencent à la table, et le modèle ne voit jamais le texte.*

> 📐 **Conventions de la fiche** — L'**identifiant** (*id*) d'un token est un entier de $0$ à $V - 1$, $V$ étant la taille du vocabulaire. $d$ est la dimension des embeddings et $\mathbf{E}$, de forme $(V, d)$, la table d'embedding ; $\mathbf{E}[i, :]$ est sa ligne $i$. $\log$ est le logarithme naturel ; $\sigma$ est la sigmoïde.
>
> <details><summary>Les autres notations, et les écarts au §6</summary>
>
> Pour les co-occurrences, $w$ est un mot, $c$ un mot de son contexte, $\sharp(w, c)$ un compte et $\mathbf{C}$ la matrice des comptes. Dans word2vec, $\mathbf v_w$ est la ligne du mot $w$ dans la table des mots $\mathbf{E}$, $\mathbf u_c$ celle du contexte $c$ dans une seconde table $\mathbf{E}'$, et $n_1, \dots, n_K$ sont les $K$ mots tirés au hasard. $\mathbf h_t$ est l'embedding contextuel du token $t$ et $m_t \in \lbrace 0, 1\rbrace$ son masque.
>
> **Écarts au §6.** > $d$ est la dimension d'un embedding (comme en B1), $K$ un nombre de tirages et non de classes, $V$ (en italique) une taille et non une matrice ; un batch compte $N$ séquences de $T$ tokens (comme au ch. 22), mais en 202.8 $N$ est le total des comptes de $\mathbf{C}$ ; $k$ est la demi-largeur de la fenêtre en 202.8 et un nombre de voisins en 202.9 et 202.10 ; les vecteurs de word2vec s'appellent $\mathbf{u}$ et $\mathbf{v}$, comme dans l'article de Mikolov et coll. (2013).
>
> </details>

---

## 202.1 · Du texte aux nombres : caractères, mots, sous-mots ⏩

### Un modèle ne lit que des identifiants

Au ch. 22, chaque caractère de Holmes recevait un numéro ; au ch. 24, chaque mot, et `nn.Embedding` remplaçait le numéro par un vecteur appris. Un **tokenizer** **découpe** le texte en **tokens**, **numérote** chaque token par son identifiant, et sait revenir des identifiants au texte. Le modèle ne voit que les identifiants. Deux conséquences :
- **le tokenizer fait partie du modèle** : la ligne 4 213 de la table d'embedding n'a de sens que pour le tokenizer qui a donné l'identifiant 4 213 à un certain morceau ; changer de tokenizer sans réentraîner, c'est donner au modèle un texte chiffré avec une autre clé (💼 E3) ;
- **la longueur d'un texte se compte en tokens** : la fenêtre de contexte, le temps de calcul et le prix d'une API aussi (202.6).

### Trois granularités

Où couper ? Trois réponses, illustrées sur une phrase de notre choix :

![La phrase « Les chatons s'endorment paisiblement. » découpée en 37 caractères, en 7 mots, puis en 11 tokens par GPT-2 et par CamemBERT, qui ne coupent pas aux mêmes endroits](figures/niveaux.png)

*À regarder : les deux lignes du bas ; les mots fréquents (« Les », « ment ») restent entiers, « paisiblement » se découpe, et les deux tokenizers ne coupent pas pareil.*

| Granularité | Vocabulaire | Longueur des séquences | Mots inconnus |
|---|---|---|---|
| **caractères** | petit : 88 caractères distincts dans Holmes (ch. 22) | longue : ≈ 562 000 identifiants pour Holmes | aucun, sauf un caractère jamais vu |
| **mots** | énorme : 7 819 mots distincts dans Holmes, des centaines de milliers sur le web | courte : ≈ 106 000 identifiants pour Holmes | nombreux : 13,5 % des mots de Verne hors des 2 000 plus fréquents (ch. 22) |
| **sous-mots** | choisi : de 30 000 à 250 000 tokens pour les modèles actuels (202.5) | entre les deux | aucun au niveau octet (202.4) |

Pourquoi pas les caractères ? Un Transformer (B3) compare chaque token à tous les autres : son coût croît comme le **carré** de la longueur. Une séquence 4 à 5 fois plus longue coûte 16 à 25 fois plus d'attention, et la fenêtre contient 4 à 5 fois moins de texte.

Pourquoi pas les mots ? Le vocabulaire explose : le français conjugue et élide, l'allemand compose, le code invente des noms. On garde les $V$ mots les plus fréquents, et les autres deviennent un même **token inconnu** (`<unk>`, *out of vocabulary*, OOV), que le modèle ne peut ni comprendre ni écrire ; c'est le choix du ch. 24 (8 000 mots).

Les **sous-mots** gardent les avantages des deux : un mot fréquent est un token, un mot rare se découpe en morceaux connus (« Ġpa », « isible », « ment » pour GPT-2). Le découpage est **appris** par un algorithme de compression (202.3), pas choisi par un linguiste.

### Le compromis, en un nombre

On résume un tokenizer par sa **fertilité**, le nombre moyen de tokens par mot (202.6).

> ✋ **Arrête-toi — la fertilité de la figure** — GPT-2 coupe « Les chatons s'endorment paisiblement. » en 11 tokens ; la phrase a 4 mots séparés par des espaces. Combien de tokens par mot ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 11 / 4 = 2,75 tokens par mot. La même idée en anglais, « The kittens fall asleep peacefully. », coûte 6 tokens pour 5 mots, soit 1,2 : le tokenizer de GPT-2 a appris sur un corpus presque entièrement anglais.
>
> </details>

Le 📦 B2.13 te fait mesurer Holmes et Verne avec trois tokenizers réels.

> 🔗 **Lien avec le ch. 22** — Un tokenizer BPE garde l'interface de `build_vocab` (`encode`, `decode`), mais son vocabulaire n'est plus une liste de symboles vus : c'est un **alphabet** plus une liste de **fusions** apprises (🔁 R2).

---

## 202.2 · Unicode, UTF-8 et normalisation ⏩

### Points de code et octets

Un texte est une suite de **points de code** (*code points*) Unicode : des entiers de 0 à 0x10FFFF, notés U+ et quatre à six chiffres hexadécimaux, pour plus de 150 000 caractères de toutes les écritures (« ç » est U+00E7, « 🙂 » U+1F642). Pour les écrire dans un fichier, un **encodage** les transforme en **octets** (0 à 255). **UTF-8**, celui du web et du workbook, utilise 1 à 4 octets :

| Points de code | Octets | Motif binaire | Exemple |
|---|---|---|---|
| U+0000 à U+007F (ASCII) | 1 | `0xxxxxxx` | « a » → `61` |
| U+0080 à U+07FF | 2 | `110xxxxx 10xxxxxx` | « ç » → `C3 A7` |
| U+0800 à U+FFFF | 3 | `1110xxxx 10xxxxxx 10xxxxxx` | « € » → `E2 82 AC` |
| U+10000 à U+10FFFF | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` | « 🙂 » → `F0 9F 99 82` |

Les `x` reçoivent les bits du point de code (le calcul pour « ç » est replié sous le ✋). Pour un tokenizer, UTF-8 a trois qualités : l'**ASCII reste un octet** ; **chaque octet dit son rôle** (début ou suite d'un caractère) ; et **256 symboles suffisent** pour tout texte, la base du BPE au niveau octet (202.4). Le prix : 2 octets pour une lettre accentuée du français, une lettre grecque, cyrillique ou arabe, 3 pour le hindi, le thaï, le chinois ou le japonais, 4 pour la plupart des emoji.

> ✋ **Arrête-toi — compter les octets** — « Ça coûte 15 € » a 13 points de code. Combien d'octets en UTF-8 ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 17 : les 10 caractères ASCII (lettres, chiffres, espaces) font 1 octet chacun, « Ç » et « û » 2 chacun, « € » 3 ; 10 + 4 + 3 = 17. `len(s)` compte les points de code, `len(s.encode("utf-8"))` les octets.
>
> Les bits, pour « ç » : $\text{0xE7} = 231 = 000 \times 1110 \times 0111$ sur 11 bits ; `00011` va dans `110 00011` = 0xC3, `100111` dans `10 100111` = 0xA7.
>
> </details>

<details>
<summary>🧮 Rappel outil — <code>str</code>, <code>bytes</code> et <code>encode</code> (≈ 1 min)</summary>

En Python 3, un `str` est une suite de points de code et `len` compte les points de code ; un `bytes` est une suite d'octets, écrite `b'...'`, et `len` compte les octets. `texte.encode("utf-8")` passe du premier au second, `donnees.decode("utf-8")` revient. `ord("ç")` donne le point de code (231), `chr(231)` le caractère, `f"U+{ord(c):04X}"` l'écriture U+. Un `bytes` se lit comme une liste d'entiers : `list(b"ab")` vaut `[97, 98]`. Décoder des octets qui ne forment pas de l'UTF-8 valide lève `UnicodeDecodeError`, sauf avec `errors="replace"`, qui met le caractère de remplacement « � » (U+FFFD) à la place de chaque morceau invalide.

</details>

```python
s = "Ça coûte 15 €"
b = s.encode("utf-8")
print(len(s), len(b))                     # 13 17: 13 code points, 17 bytes
print(b)                                  # b'\xc3\x87a co\xc3\xbbte 15 \xe2\x82\xac'
print(b[:1].decode("utf-8", errors="replace"))           # '�': the first byte of 'Ç' alone
```

Couper un `bytes` au milieu d'un caractère donne des octets invalides : c'est ce qui arrive quand on décode **un par un** les tokens d'un tokenizer au niveau octet (202.4, 🐛 B2.18).

### Un caractère affiché, plusieurs points de code

Un caractère affiché n'est pas toujours un point de code. Les **caractères combinants** (*combining characters*) s'ajoutent au précédent : U+0302, l'accent circonflexe combinant, fait de « u » un « û ». « û » s'écrit donc de **deux** façons, U+00FB ou « u » + U+0302, identiques à l'écran et différentes pour Python. La **normalisation** choisit une écriture :
- **NFC** (*forme de composition canonique*) compose tout ce qui peut l'être : c'est la forme du web, et le normaliseur du tokenizer de Qwen ;
- **NFD** (*forme de décomposition canonique*) décompose tout : pratique pour **retirer les accents** (on décompose, puis on supprime les combinants) ;
- **NFKC** et **NFKD** (*compatibilité*) remplacent aussi les variantes de présentation (« ﬁ » → « fi », « ² » → « 2 ») : plus agressives, elles perdent de l'information.

<details>
<summary>🧮 Rappel outil — <code>unicodedata</code>, avec un exemple (≈ 1 min)</summary>

Ce module de la bibliothèque standard connaît la table Unicode. `unicodedata.normalize("NFC", s)` (ou `"NFD"`, `"NFKC"`, `"NFKD"`) rend la chaîne normalisée ; `unicodedata.name(c)` donne le nom officiel d'un caractère (`'COMBINING CIRCUMFLEX ACCENT'`) ; `unicodedata.combining(c)` rend un entier non nul pour un caractère combinant ; `unicodedata.category(c)` sa catégorie (`'Ll'` lettre minuscule, `'Mn'` marque sans chasse, `'Nd'` chiffre…).

```python
import unicodedata

s = "Ça coûte 15 €"
d = unicodedata.normalize("NFD", s)
print(len(s), len(d), s == d)                            # 13 15 False: 'Ç' and 'û' are now two code points each
print(unicodedata.normalize("NFC", d) == s)              # True
print("".join(c for c in d if not unicodedata.combining(c)))   # 'Ca coute 15 €': accents removed
print("Straße".lower(), "Straße".casefold())             # straße strasse
print(unicodedata.normalize("NFKC", "ﬁn x²"))            # 'fin x2'
```

</details>

### Casse et accents

Mettre en minuscules et retirer les accents réunit « Élève » et « eleve », mais confond « où » et « ou ». Les tokenizers récents ne font ni l'un ni l'autre ; BERT *uncased* (2018) faisait les deux (« Ça coûte » devient « ca coute »).

> ⚠️ **Piège classique — normaliser à l'entraînement et pas à l'usage** — Corpus en NFD, textes des utilisateurs en NFC : les fusions apprises sur « u » + U+0302 ne s'appliquent jamais à U+00FB, et le texte se découpe en morceaux inattendus, voire en tokens inconnus. Normalise les deux **de la même façon**, et écris-le dans la configuration du tokenizer (🐛 B2.18).

---

## 202.3 · Byte Pair Encoding : apprendre et appliquer les fusions ⏩

### Un algorithme de compression devenu tokenizer

Le **Byte Pair Encoding** (BPE) est d'abord un algorithme de compression (P. Gage, 1994) : remplacer la paire d'octets voisins la plus fréquente par un octet inutilisé, et recommencer. R. Sennrich, B. Haddow et A. Birch l'ont adapté à la traduction (ACL 2016, 📄 B2.12) : chaque fusion crée un **sous-mot**. Huffman (ch. 6) donne des codes courts aux symboles fréquents ; BPE donne **un seul token** aux suites fréquentes (🔁 R3).

### L'entraînement

On part d'un corpus déjà **pré-tokenisé** : coupé en mots (ou en morceaux, 202.4), chaque mot étant compté avec sa fréquence. Les fusions ne franchissent jamais la frontière d'un mot. Regarde l'algorithme tourner sur cinq mots anglais :

![BPE sur low × 3, lower × 3, lowest × 1, newer × 5, wider × 2 : sept fusions, de e + r à lo + wer, s'ajoutent une à une à la table, et le corpus passe de 65 à 23 tokens](figures/anim_fusions_bpe.gif)

*Suis la paire entourée d'orange : elle devient un token dans tous les mots à la fois, la table des fusions s'allonge à droite et le compteur de tokens baisse ; « lower » finit en lo + wer, pas en low + er. — [version fixe](figures/anim_fusions_bpe.png) · [pas à pas](figures/anim_fusions_bpe_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

BPE ne connaît ni les racines ni les suffixes : il compte des paires. « wer » n'est pas un morceau de l'anglais, mais il revient dans « lower » et « newer », alors il devient un token. À chaque étape, le nouveau token reçoit l'identifiant suivant ; on s'arrête quand le vocabulaire atteint la taille voulue, ou quand la meilleure paire apparaît moins de `min_frequency` fois (le pseudo-code est replié en fin de section).

Une fusion BPE s'écrit

$$(a, b)^\ast = \arg\max_{(a, b)} \operatorname{count}(a, b), \qquad \text{puis } a \cdot b \rightarrow \text{un nouveau token},$$

où $\operatorname{count}(a, b)$ somme la fréquence des mots, une fois par occurrence de $a$ suivi de $b$.

**Exemple.** Le corpus contient cinq mots, avec leurs fréquences : « chat » × 5, « chats » × 2, « chaton » × 3, « rat » × 4, « raton » × 2. L'alphabet trié est a, c, h, n, o, r, s, t (identifiants 0 à 7).
- **Fusion 1.** La paire « a t » apparaît dans les cinq mots : $5 + 2 + 3 + 4 + 2 = 16$ fois. C'est la plus fréquente : « at » devient le token 8.
- **Fusion 2.** On recompte avec « at » : « c h » vaut $5 + 2 + 3 = 10$, mais « h at » aussi, 10.

> ✋ **Arrête-toi — une égalité** — « c h » (identifiants 1 et 2) et « h at » (2 et 8) valent 10 tous les deux. La bibliothèque `tokenizers` prend, à égalité, la plus petite paire d'identifiants. Laquelle fusionne ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> « c h » : $(1, 2) < (2, 8)$, on compare d'abord le premier identifiant. « ch » devient le token 9, et « h at » ne sera plus jamais compté (le « h » est pris dans « ch »).
>
> </details>

- **Fusion 3.** « ch at » vaut 10 : « chat », token 10.
- **Fusion 4.** « r at » vaut $4 + 2 = 6$ : « rat », token 11.
- **Fusions 5 et 6.** « o n » (5) donne « on », token 12 ; puis « chat on » (3) donne « chaton », token 13.

![Les six fusions BPE du corpus chat, chats, chaton, rat, raton, et le découpage des cinq mots après chacune](figures/fusions_bpe.png)

*À regarder : la ligne de la fusion 2, l'égalité départagée, puis « raton », qui reste « rat » + « on » faute d'une septième fusion.*

Avec `vocab_size=14` (8 caractères et 6 fusions), l'entraînement s'arrête là ; la bibliothèque `tokenizers` redonne exactement ces fusions (code replié en fin de section).

> 📐 **Conventions — le départage des fusions dans `tokenizers`** — `BpeTrainer` range ses candidats par compte décroissant ; à compte égal, c'est la **plus petite paire d'identifiants** qui sort la première (comparaison de `(a, b)` d'abord sur `a`, puis sur `b`). Les identifiants de l'alphabet suivent l'**ordre des points de code**, ceux des tokens fusionnés l'ordre de création. Sans cette règle, deux implémentations justes de BPE divergent dès la première égalité, et ton `BPETokenizer` ne pourrait pas se comparer exactement à `tokenizers` (📦 B2.19).
>
> <details><summary>Source</summary>
>
> [`tokenizers/src/models/bpe/trainer.rs`, tag v0.23.3](https://github.com/huggingface/tokenizers/blob/v0.23.3/tokenizers/src/models/bpe/trainer.rs) (`impl Ord for Merge` : « Here we want ascending order » ; `compute_alphabet` : `sort_unstable_by_key(|k| *k.0 as u32)`).
>
> </details>

### Encoder un mot nouveau : les fusions par rang

Le modèle appris n'est **pas** la liste des tokens : c'est la **liste ordonnée des fusions**. Pour encoder un mot, même jamais vu, on part de ses caractères et l'on applique les fusions **dans l'ordre où elles ont été apprises** : parmi les paires voisines présentes dans le mot, on fusionne celle de **plus petit rang**, puis on recommence, jusqu'à ce qu'aucune paire voisine ne soit une fusion connue.

> ✋ **Arrête-toi — un mot jamais vu** — Avec les six fusions du corpus « chat » (rangs 0 à 5 : a t, c h, ch at, r at, o n, chat on), comment se découpe « ratons » ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> **[rat, on, s]**. Départ r a t o n s ; parmi « r a », « a t » (rang 0), « t o », « o n » (rang 4), « n s », la plus petite est « a t » → r at o n s ; puis « r at » (rang 3) → rat o n s ; puis « o n » (rang 4) → rat on s ; « rat on » n'est pas une fusion : on s'arrête.
>
> </details>

Pourquoi le rang, et pas l'ordre de lecture ? Parce que l'entraînement a fusionné dans cet ordre-là. Avec deux fusions, « b c » au rang 0 et « a b » au rang 1, le mot « abc » donne **[a, bc]** par rang, mais **[ab, c]** si l'on fusionne la première paire trouvée de gauche à droite : un découpage que le modèle n'a jamais vu (✏️ B2.4, 🔨 B2.17).

Décoder, c'est recoller les chaînes (ou les octets, 202.4) des identifiants. Les 🔨 B2.15 à B2.17 te font écrire ce BPE dans `tokenizer.py` ; au niveau caractère, tes fusions doivent être **identiques** à celles de `tokenizers`.

<details>
<summary>📚 Pour aller plus loin — le pseudo-code, le même BPE avec <code>tokenizers</code>, le contrat de <code>tokenizer.py</code> et la vitesse (≈ 4 min)</summary>

**Le pseudo-code.**

```text
learn_bpe(word_counts, vocab_size):
    alphabet = sorted(set of all characters)            # ids 0 .. len(alphabet) - 1
    words    = {tuple(ids of the characters of w): count}
    merges   = []                                       # the ordered list: rank 0, 1, 2...
    while len(alphabet) + len(merges) < vocab_size:
        counts = for every pair (a, b) of adjacent ids: sum of the counts of the words that contain it
        (a, b) = the most frequent pair (ties: the smallest pair of ids)
        stop if its count < min_frequency
        new_id = len(alphabet) + len(merges)            # the merged token gets the next id
        replace (a, b) by new_id in every word, left to right, without overlap
        merges.append((a, b))
    return alphabet, merges
```

**Le corpus « chat » dans `tokenizers`.**

```python
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

corpus = ["chat"] * 5 + ["chats"] * 2 + ["chaton"] * 3 + ["rat"] * 4 + ["raton"] * 2
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.Whitespace()          # split into words, drop the spaces
trainer = trainers.BpeTrainer(vocab_size=14, min_frequency=2, show_progress=False)
tok.train_from_iterator([" ".join(corpus)], trainer)
print(tok.get_vocab_size())                              # 14
for w in ["ratons", "achat", "chatte"]:
    e = tok.encode(w)
    print(w, e.tokens, e.ids)
# ratons ['rat', 'on', 's'] [11, 12, 6]
# achat ['a', 'chat'] [0, 10]
# chatte ['chat', 't'] [10, 7]
```

**Le contrat de ta librairie.**
- `get_pair_counts(words)` reçoit `{mot en tuple d'identifiants: fréquence}` et rend `{(a, b): compte pondéré}` ; les paires d'un mot peuvent se chevaucher, et les comptes somment à $\sum \text{fréquence} \times (\text{longueur} - 1)$ ;
- `merge_pair(ids, pair, new_id)` remplace chaque occurrence de la paire, de gauche à droite et **sans chevauchement**, et rend une **nouvelle** liste ;
- `BPETokenizer.fit` apprend `merges_`, `vocab_` (les octets de chaque token), `n_base_` et `special_ids_`. Identifiants : l'alphabet (les 256 octets, ou les caractères vus triés par point de code), puis les fusions dans l'ordre, puis les tokens spéciaux (202.4) ; `vocab_size` compte **tout**, comme `BpeTrainer`. Arrêt à cette taille, faute de paire, ou quand la meilleure paire apparaît moins de `min_frequency` fois ; à égalité, la plus petite paire d'identifiants ;
- `encode` applique les fusions par rang dans chaque pré-token, `decode` recolle les octets et décode l'UTF-8 avec `errors="replace"`. `pre_tokenize`, `save` et `load` sont fournis. La docstring de la classe liste les deux seuls écarts permis avec `tokenizers` (où vont les tokens spéciaux, et une chaîne recréée par une seconde fusion).

**La vitesse.** Recompter toutes les paires après chaque fusion coûte cher. Deux astuces : travailler sur les mots **distincts** (Holmes a 105 849 mots, mais 7 819 mots différents, ch. 6), et ne recompter que les mots qui contenaient la paire fusionnée. Le 📦 B2.19 compare ta vitesse à celle de `tokenizers`, écrite en Rust.

</details>

---

## 202.4 · BPE au niveau octet, pré-tokenisation et tokens spéciaux ⏩

### Plus jamais de token inconnu

Au niveau caractère, un caractère jamais vu n'a pas d'identifiant : T5 (SentencePiece, 2019) transforme le « Ç » de « Ça » en `<unk>`. Le **BPE au niveau octet** (*byte-level BPE*), introduit pour GPT-2 (A. Radford et coll., 2019), part des **256 octets** de l'UTF-8 : tout texte s'écrit avec cet alphabet, **aucun token inconnu n'est possible** (🧠 Q5). Les fusions construisent des tokens de plusieurs octets (les deux octets de « é », puis « été », puis « Ġété ») ; GPT-2 compte $256 + 50\ 000 + 1 = 50\ 257$ tokens : les octets, 50 000 fusions et `<|endoftext|>`. Le revers : un caractère rare coûte **un token par octet**, qui ne veut rien dire seul.

> ✋ **Arrête-toi — un octet seul** — « Ç » s'écrit avec les octets 0xC3 0x87, et GPT-2 n'a pas de token pour « Ç » entier : il en fait deux tokens, un par octet. Que donne le décodage du premier token **seul** ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> « � » : 0xC3 seul n'est pas de l'UTF-8 valide (un octet de début sans sa suite), et `decode` le remplace. Les deux ensemble redonnent « Ç ».
>
> </details>

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
ids = tok.encode("Ça coûte 15 €")
print(ids)                               # [127, 229, 64, 763, 42324, 660, 1315, 10432]
print(tok.convert_ids_to_tokens(ids))    # ['Ã', 'ĩ', 'a', 'Ġco', 'Ã»', 'te', 'Ġ15', 'ĠâĤ¬']
print([tok.decode([i]) for i in ids])    # ['�', '�', 'a', ' co', 'û', 'te', ' 15', ' €']
print(tok.decode(ids))                   # 'Ça coûte 15 €': decoding the whole list is exact
```

On décode donc la **liste entière**, et un générateur qui affiche au fil de l'eau garde en attente les octets d'un caractère incomplet (🐛 B2.18).

### Pourquoi « Ġ » ? La table octet → caractère

Pour ranger ses tokens dans un fichier JSON sans octets invisibles, GPT-2 remplace chaque octet par un caractère imprimable : l'espace (0x20) devient « Ġ » (U+0120), le retour à la ligne « Ċ » ; « Ġco » signifie « espace, c, o », et « Ã» » les octets 0xC3 0xBB de « û ». Conséquence : **« Ġthe » n'est pas « the »** (🧠 Q6). Pour GPT-2, « the » en début de texte est le token 1169, précédé d'une espace le token 262 : une espace ajoutée en tête d'un prompt change le premier token.

### La pré-tokenisation

Le **pré-tokenizer** (*pre-tokenizer*) coupe d'abord le texte en morceaux, et **aucune fusion ne franchit la frontière de deux morceaux** ; sans lui, « chat. », « chat, » et « chat! » deviendraient trois tokens sans rapport. GPT-2 coupe par une expression régulière : des lettres, des chiffres ou d'autres signes, chacun précédé d'au plus une espace. L'espace reste **collée au mot suivant** (« ␣chat ») et chaque caractère appartient à un morceau : `decode(encode(s)) == s` est exact. Les tokenizers récents changent surtout les **chiffres** : Llama 3 les groupe par 1 à 3, Qwen et SmolLM2 les isolent (202.6).

<details>
<summary>📚 Pour aller plus loin — l'expression régulière de GPT-2, le pré-tokenizer de ta librairie et les offsets (≈ 2 min)</summary>

```text
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Dans l'ordre : les contractions anglaises, des lettres (`\p{L}`, toutes écritures), des chiffres (`\p{N}`), d'autres signes, chacun précédé d'au plus une espace, puis les espaces. Llama 3 remplace `\p{N}+` par `\p{N}{1,3}`.

Le module `re` ignore `\p{L}` et `\p{N}` : le pré-tokenizer `'gpt2'` de ta librairie les approche par `[^\W\d_]` (un caractère de mot ni chiffre ni tiret bas) et `\d` ; `'whitespace'` reprend le motif `\w+|[^\w\s]+` de `tokenizers`, qui jette les espaces.

```python
from tokenizers import pre_tokenizers

print(pre_tokenizers.Whitespace().pre_tokenize_str("Le chat, l'été !"))
# [('Le', (0, 2)), ('chat', (3, 7)), (',', (7, 8)), ('l', (9, 10)), ("'", (10, 11)), ('été', (11, 14)), ('!', (15, 16))]
print(pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str("Le chat, l'été !"))
# [('Le', (0, 2)), ('Ġchat', (2, 7)), (',', (7, 8)), ('Ġl', (8, 10)), ("'", (10, 11)), ('Ã©tÃ©', (11, 14)), ('Ġ!', (14, 16))]
```

Les couples de nombres sont les **offsets** (*décalages*), la position de chaque morceau dans le texte d'origine : ils permettent de surligner d'où vient un token.

</details>

### Les tokens spéciaux

Un **token spécial** (*special token*) est un signal pour le modèle : il a son identifiant, n'est jamais découpé et ne participe pas aux fusions.

Les plus courants : **BOS** et **EOS** (début et fin d'une séquence ; le modèle génère EOS pour s'arrêter), **PAD** (le remplissage des séquences courtes d'un batch), **UNK** (le token inconnu, si l'alphabet en a besoin), les **CLS**, **SEP** et **MASK** de BERT, et les balises de conversation des modèles de chat.

<details>
<summary>📚 Pour aller plus loin — les tokens spéciaux de quelques modèles (≈ 1 min)</summary>

| Token | Rôle | Exemples |
|---|---|---|
| **BOS** (*beginning of sequence*) | début d'une séquence | `<s>` (CamemBERT, XLM-R), `<|begin_of_text|>` (Llama 3) |
| **EOS** (*end of sequence*) | fin d'un document ; le modèle le génère pour s'arrêter | `<|endoftext|>` (GPT-2, id 50 256), `</s>` (T5) |
| **PAD** | padding des séquences courtes d'un batch (202.5) | `[PAD]` (BERT, id 0) |
| **UNK** | token inconnu, si l'alphabet en a besoin | `[UNK]` (BERT), `<unk>` (T5) |
| **CLS**, **SEP**, **MASK** | résumé de la phrase, séparation de deux phrases, mot masqué à deviner | `[CLS]`, `[SEP]`, `[MASK]` (BERT) |
| balises de conversation | début et fin d'un tour de parole dans un modèle de chat | `<|im_start|>`, `<|im_end|>` (Qwen) |

</details>

GPT-2 n'a que `<|endoftext|>`, qui sépare les documents et sert de début et de fin ; faute de token de padding, on le prend souvent à sa place. Les modèles de chat (B4) ajoutent des balises qui délimitent les messages.

> ⚠️ **Piège classique — un token spécial tapé par l'utilisateur** — Avec `transformers`, `"<|endoftext|>"` écrit **dans le texte** devient le token spécial : `tok.encode("hi<|endoftext|>")` rend `[5303, 50256]`, et un utilisateur peut glisser une fin de document ou une balise de conversation dans un prompt. `tiktoken` refuse par défaut un tel texte (`disallowed_special="all"`) ; avec `transformers`, filtre ces chaînes avant d'encoder.

Ton `BPETokenizer` fait comme `transformers` (tokens spéciaux isolés, puis placés en fin de vocabulaire) ; le 🛠️ B2.30 te fait le sauvegarder en JSON et le protéger par un test de non-régression.

---

## 202.5 · WordPiece, Unigram, SentencePiece ; la bibliothèque `tokenizers` et les tokenizers des modèles ⏩

### WordPiece : un autre critère de fusion

**WordPiece** (M. Schuster et K. Nakajima, 2012, repris par BERT) fusionne aussi, mais pas la paire la plus **fréquente** : dans la version que décrit le cours de Hugging Face, la paire au meilleur **score**

$$\text{score}(a, b) = \frac{\operatorname{count}(a, b)}{\operatorname{count}(a)\ \operatorname{count}(b)},$$

qui favorise les paires dont les éléments apparaissent **surtout ensemble** (le rapport ressemble à celui de la PMI, 202.8).

> ✋ **Arrête-toi — fréquente ou soudée ?** — La paire « q u » apparaît 50 fois, « q » 50 fois et « u » 500 fois ; la paire « e s » 300 fois, « e » 3 000 fois et « s » 1 000 fois. Laquelle BPE fusionne-t-il en premier ? Et WordPiece ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> BPE : « e s » (300 > 50). WordPiece : « q u », car $50 / (50 \times 500) = 0{,}002$ contre $300 / (3\ 000 \times 1\ 000) = 0{,}0001$ : « q » n'apparaît jamais sans « u ».
>
> </details>

Deux différences pratiques :
- **le préfixe `##`** marque un morceau qui **continue** un mot : « unbelievably » devient `un`, `##bel`, `##ie`, `##va`, `##bly` ;
- **l'encodage est glouton** : le plus long morceau connu au début du mot, puis on recommence sur le reste ; si un morceau est introuvable, **le mot entier** devient `[UNK]` (« café☕ » pour BERT *uncased*, qui ignore l'emoji).

### Unigram et SentencePiece

**Unigram** (T. Kudo, ACL 2018) prend le chemin inverse : partir d'un **grand** vocabulaire (les caractères et les sous-chaînes fréquentes) et l'**élaguer**, en gardant les tokens dont l'absence ferait le plus baisser la vraisemblance du corpus. Chaque token a une probabilité, et l'on encode par le découpage **le plus probable**.

**SentencePiece** (T. Kudo et J. Richardson, 2018) est une **bibliothèque** qui entraîne BPE ou Unigram **sur le texte brut**, sans supposer d'espaces entre les mots : l'espace devient un symbole ordinaire, « ▁ », collé au morceau qui suit (« ▁chaton »). T5, CamemBERT et XLM-R l'utilisent avec Unigram, Mistral 7B avec BPE et un **repli sur les octets** (*byte fallback*).

### Les tokenizers des modèles

Sur le Hub, le fichier `tokenizer.json` d'un modèle contient son normaliseur, son pré-tokenizer, son vocabulaire, ses fusions et ses tokens spéciaux. Les vocabulaires vont de 30 522 tokens (BERT) à 128 256 (Llama 3) et 250 002 (XLM-R) ; le tableau complet est replié ci-dessous.

<details>
<summary>📚 Pour aller plus loin — dix tokenizers de modèles et le détail d'Unigram (≈ 3 min)</summary>

Lus le 1ᵉʳ novembre 2026 avec transformers 5.21 (`len(tok)`, qui compte les tokens spéciaux) :

| Modèle (dépôt) | Méthode | Taille du vocabulaire | À savoir |
|---|---|---|---|
| GPT-2 (`openai-community/gpt2`, 2019) | BPE octet | 50 257 | 256 octets, 50 000 fusions, `<|endoftext|>` |
| BERT *uncased* (`google-bert/bert-base-uncased`, 2018) | WordPiece | 30 522 | met en minuscules et **retire les accents** |
| T5 (`google-t5/t5-small`, 2019) | SentencePiece Unigram | 32 100 | dont 100 tokens `<extra_id_…>` ; « Ç » est inconnu |
| CamemBERT (`almanach/camembert-base`, 2019) | SentencePiece Unigram | 32 006 | appris sur du français ; `config.json` : 32 005 |
| XLM-R et multilingual-e5 (`intfloat/multilingual-e5-small`) | SentencePiece Unigram | 250 002 | une centaine de langues |
| Mistral 7B (`mistralai/Mistral-7B-v0.1`, 2023) | SentencePiece BPE | 32 000 | repli sur les octets |
| SmolLM2 (`HuggingFaceTB/SmolLM2-135M`, 2024) | BPE octet | 49 152 | chiffres un par un |
| Llama 3 (`meta-llama/…`, 2024) | BPE octet | 128 256 | 128 000 appris, 256 réservés ; lu dans une copie publique (`unsloth/Llama-3.2-1B`) |
| Qwen3 (`Qwen/Qwen3-0.6B`, 2025) | BPE octet | 151 669 | NFC, chiffres un par un ; table d'embedding de 151 936 lignes |
| gpt-oss (`openai/gpt-oss-20b`, 2025) | BPE octet (`o200k_harmony`) | 200 019 | famille des tokenizers récents d'OpenAI |

Les dépôts de Gemma et de Llama sont à **accès contrôlé** (*gated*) : leur `tokenizer.json` ne se lit qu'après avoir accepté la licence.

**Unigram en détail.** Un découpage $x_1, \dots, x_m$ a la probabilité $\prod_i p(x_i)$. On alterne : estimer les $p(x)$ (algorithme EM, *expectation-maximization* : découper le corpus avec les probabilités du moment, puis les recompter) ; mesurer de combien la vraisemblance du corpus baisserait sans chaque token ; garder les plus utiles (par exemple 80 %), et toujours les caractères seuls. Pour encoder, l'algorithme de Viterbi trouve le découpage le plus probable sans énumérer tous les découpages ; Kudo en **tire** aussi au hasard pour régulariser un modèle de traduction (*subword regularization*).

**`tiktoken`.** OpenAI publie ses tokenizers dans `tiktoken` (0.14.0) : `tiktoken.encoding_for_model("gpt-4o")` ; GPT-4o, o1, o3 et GPT-5 utilisent `o200k_base`, GPT-4 `cl100k_base`. Préinstallée sur Colab, absente de l'environnement du workbook : le chapitre s'en passe (`openai/gpt-oss-20b` donne un tokenizer de la même famille dans `transformers`). Elle sert à compter les tokens d'un prompt avant d'appeler l'API d'OpenAI. *Source :* [dépôt `openai/tiktoken`, tag 0.14.0](https://github.com/openai/tiktoken/tree/0.14.0).

</details>

> 🕰️ **Mise à jour (2026) — la tokenisation des modèles de langue** — **En 2018 :** les réseaux de texte lisaient des caractères (le générateur de Holmes du ch. 22, 89 caractères) ou des mots (ch. 24 : les 8 000 plus fréquents, un même token pour tous les autres). · **Aujourd'hui :** tous les modèles de langue utilisent des sous-mots, et les vocabulaires grandissent d'une génération à l'autre (32 000 pour Llama 2, 128 256 pour Llama 3). · **Faut-il quand même l'apprendre ?** Oui : le coût, les limites (chiffres, langues) et des bugs d'un modèle viennent de son tokenizer. · *Source :* [annonce de Llama 3 par Hugging Face](https://huggingface.co/blog/llama3).

### Utiliser un tokenizer avec `transformers`

`AutoTokenizer.from_pretrained(nom)` télécharge les fichiers du tokenizer (quelques Mo, sans les poids) et rend un objet qui découpe, numérote, ajoute les tokens spéciaux, fait le **padding** des textes courts et **tronque** les longs :

```python
bert = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
enc = bert(["Ça coûte 15 €", "a short one"], padding=True)
print(bert.convert_ids_to_tokens(enc["input_ids"][0]))
# ['[CLS]', 'ca', 'co', '##ute', '15', '€', '[SEP]']
print(enc["attention_mask"])
# [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]]: two [PAD] at the end of the second text
```

`padding=True` complète les textes courts avec `[PAD]`, et le **masque d'attention** (`attention_mask`) vaut 1 sur les vrais tokens, 0 sur le padding (il servira en 202.10).

> 🕰️ **Mise à jour (2026) — les tokenizers dans transformers 5** — **En 2018 :** la bibliothèque naissait sous un autre nom ; ses versions 2 à 4 ont fait cohabiter des tokenizers « lents » (Python) et « rapides » (`…Fast`, Rust). · **Aujourd'hui :** la version 5 n'en garde qu'**un** par modèle, sans « Fast » dans son nom. · **Faut-il quand même l'apprendre ?** Oui, pour lire du code ancien, plein de `use_fast=True` et de `BertTokenizerFast`. · *Source :* [guide de migration vers transformers v5, tag v5.21](https://raw.githubusercontent.com/huggingface/transformers/v5.21/MIGRATION_GUIDE_V5.md).

### Entraîner son propre tokenizer avec `tokenizers`

`tokenizers` assemble un tokenizer en blocs (normaliseur, pré-tokenizer, modèle, entraîneur, décodeur) ; `BpeTrainer` place les tokens spéciaux **en tête** du vocabulaire (ton `BPETokenizer`, en fin), et `tok.save("tokenizer.json")` sauvegarde le tout (exemple replié ci-dessous).

> ⚠️ **Piège classique — un BPE qui jette des caractères** — `models.BPE()` sans `unk_token`, au niveau caractère, **supprime sans prévenir** les caractères jamais vus : avec le tokenizer « chat » de 202.3, `tok.encode("Le chat, le rat.").tokens` rend `['chat', 'rat']`. Déclare un `unk_token`, ou travaille au niveau octet.

<details>
<summary>📚 Pour aller plus loin — un BPE octet à la façon de GPT-2 avec <code>tokenizers</code> (≈ 1 min)</summary>

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)     # GPT-2 regex + byte -> char table
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=300, min_frequency=2, special_tokens=["<|endoftext|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),   # the 256 bytes
                              show_progress=False)
tok.train_from_iterator(["Le chat dort. Le rat dort aussi. Ça coûte cher."] * 3, trainer)
e = tok.encode("Ça coûte<|endoftext|>")
print(e.tokens, e.ids)                    # ['Ãĩ', 'a', 'ĠcoÃ»te', '<|endoftext|>'] [273, 65, 283, 0]
```

Le token spécial a l'identifiant 0. `Tokenizer.from_file` relit le fichier ; `PreTrainedTokenizerFast(tokenizer_object=tok)` le branche dans `transformers`.

</details>

---

## 202.6 · Coûts et biais de la tokenisation : fertilité, contexte, prix, chiffres ⏩

### Le même texte, un autre prix selon la langue

![Nombre de tokens nécessaires pour la Déclaration universelle des droits de l'homme dans quinze langues, rapporté au texte anglais, pour GPT-2, gpt-oss (o200k), Qwen3 et XLM-R : avec GPT-2, environ 2 fois plus en français, en espagnol et en allemand, 6,5 fois en russe, 9 fois en hindi, 19 fois en tamoul et 22 fois en birman ; avec les tokenizers multilingues, les écarts se réduisent, sans disparaître](figures/fertilite.png)

*À regarder : les barres bleues de GPT-2, qui montent jusqu'à 22 fois l'anglais, et les barres de XLM-R, presque toutes près de 1.*

**GPT-2**, appris sur de l'anglais, paie environ 2 fois plus en français, 6,5 fois en russe, 22 en birman : pour les écritures non latines, il retombe souvent sur un token par octet. **gpt-oss** (`o200k`) réduit beaucoup l'écart (1,33 pour le français), **Qwen3** est économe en chinois (0,91) mais pas en hindi (5,4), et **XLM-R** (250 000 tokens, une centaine de langues) est le plus égal, de 0,87 à 2,2, mais l'anglais lui coûte 10 à 13 % de plus qu'aux trois autres.

### Deux rapports

$$\text{fertilité} = \frac{\text{nombre de tokens}}{\text{nombre de mots}}, \qquad \text{compression} = \frac{\text{nombre d'octets}}{\text{nombre de tokens}}.$$

La **fertilité** dit combien de tokens coûte un mot ; elle dépend de la définition du mot, se compare donc sur le même texte, et n'a pas de sens sans espaces entre les mots (chinois, japonais). La **compression** dit combien d'octets UTF-8 transporte un token : plus elle est grande, plus le texte est court (ce n'est pas le **taux de compression** du ch. 6, plus petit que 1).

Sur la Déclaration, GPT-2 a une fertilité de 1,15 en anglais contre 2,07 en français, une compression de 5,3 contre 3,1 octets par token. A. Petrov et coll. (NeurIPS 2023) ont mesuré ce **surcoût** (*tokenization premium*) sur 200 langues, plus de 15 pour certaines, et appellent à des tokenizers **équitables entre les langues** (⚖️ B2.11). Le surcoût vient du corpus du tokenizer, où l'anglais domine, et il se paie trois fois :
- **en argent** : les API facturent au token ;
- **en temps** : un modèle génère un token à la fois ;
- **en contexte** : la fenêtre de 32 768 tokens de Qwen3-0.6B contient environ $32\ 768 / 1{,}12 \approx 29\ 000$ mots anglais, mais $32\ 768 / 1{,}57 \approx 21\ 000$ mots français (fertilités mesurées sur la Déclaration).

### Le prix d'un token

Les API facturent au million de tokens, un tarif pour l'**entrée** (le prompt, les documents), un pour la **sortie** (le texte généré). Le 1ᵉʳ novembre 2026, les pages d'[OpenAI](https://developers.openai.com/api/docs/pricing), d'[Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) et de [Google](https://ai.google.dev/gemini-api/docs/pricing) affichent de 0,10 dollar à 10 dollars par million de tokens d'entrée et de 0,40 dollar à 50 dollars en sortie, 4 à 8 fois plus. Ces prix changent souvent : relève-les le jour de ton estimation.

> ✋ **Arrête-toi — une facture** — Tu dois classer 10 000 tickets de support de 150 mots en anglais, avec une fertilité de 1,2. Combien de tokens d'entrée, et combien coûtent-ils à 0,10 dollar le million ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 10 000 × 150 = 1,5 million de mots, × 1,2 = 1,8 million de tokens, soit 0,18 dollar (et 18 dollars à 10 dollars le million). En français, avec une fertilité de 1,5 : 2,25 millions de tokens, 25 % de plus (🧮 B2.8).
>
> </details>

### Les chiffres et les lettres

Le tokenizer explique deux faiblesses célèbres des modèles de langue (🧠 Q8).

**Les nombres.** GPT-2 les découpe selon ses fusions : « 1234567 » devient « 123 », « 45 », « 67 », et « 1234656 » « 12 », « 34 », « 656 » : les chiffres d'un même rang ne tombent pas au même endroit, et poser une addition devient difficile. Llama 3 groupe par 1 à 3 chiffres depuis la gauche, Qwen3 et SmolLM2 vont chiffre par chiffre : plus de tokens, mais toujours les mêmes identifiants.

**Les lettres.** « Ġpeacefully » est un seul identifiant pour GPT-2, opaque comme un numéro de série : compter ses « l » demande au modèle d'avoir appris de quelles lettres chaque token est fait.

> 💼 **En entreprise** — Avant de choisir un modèle pour une autre langue que l'anglais, on mesure la fertilité de son tokenizer sur **ses** textes : trois lignes de code, et souvent 30 % d'écart ou plus sur la facture et la fenêtre de contexte, bien plus pour du code, des nombres ou une langue peu dotée.

---

## 202.7 · Embeddings : de one-hot à `nn.Embedding`, entraînement et poids liés ⏩

### Un numéro n'est pas une représentation

Un identifiant n'est qu'un index : le token 4 213 n'est pas « plus grand » que le token 12. Le **one-hot** (ch. 12) ne suppose aucun ordre, mais il est énorme (50 257 composantes pour GPT-2) et met tous les tokens à la même distance : « chat » n'est pas plus près de « chaton » que de « parlement ».

### Une couche dense sur un one-hot, c'est une lecture de table

Multiplions un one-hot par une matrice $\mathbf{E}$ de forme $(V, d)$ :

$$\mathbf{e} = \mathbf x_{\text{one-hot}}^\top \mathbf{E} = \sum_{j} x_j \cdot \mathbf{E}[j, :] = \mathbf{E}[i, :].$$

Le produit **lit la ligne $i$** de la table (la carte du chapitre, ch. 24). `nn.Embedding(V, d)` le fait sans construire le one-hot : des entiers de forme $(N, T)$ donnent des vecteurs de forme $(N, T, d)$. La table `emb.weight` est un paramètre, initialisé selon une loi normale centrée réduite et appris par descente de gradient : ses lignes sont les **embeddings** des tokens (🧠 Q9).

```python
import torch
from torch import nn

torch.manual_seed(0)
emb = nn.Embedding(6, 2)                        # V = 6 tokens, d = 2
ids = torch.tensor([4, 1, 4])                   # token 4 appears twice
x = nn.functional.one_hot(ids, num_classes=6).float()
print(torch.allclose(x @ emb.weight, emb(ids)))  # True: one-hot times the table = reading rows

emb(ids).sum().backward()                       # any loss: here the sum of the outputs
print(emb.weight.grad[[0, 1, 4]])               # rows 0, 1 and 4 of the gradient of the table
# tensor([[0., 0.],
#         [1., 1.],
#         [2., 2.]])
```

Le gradient de la table est **creux** : seules les lignes lues dans le batch en reçoivent un, et une ligne lue deux fois reçoit la **somme** des deux (règle de la chaîne, ch. 18). Un token **jamais vu** garde sa ligne aléatoire, sauf par le momentum ou le weight decay (✏️ B2.5). `padding_idx=0` met la ligne 0 à zéro et ne lui donne jamais de gradient.

### Le poids de la table

Une table d'embedding a $V \times d$ paramètres, et ce n'est pas un détail : 82 % des 117,7 millions de paramètres de `intfloat/multilingual-e5-small` sont sa table (250 037 × 384), qui donne un vecteur à ses 250 000 tokens. Un grand vocabulaire raccourcit les séquences (202.6) mais alourdit la table, dont beaucoup de lignes servent rarement (🧮 B2.9).

<details>
<summary>📚 Pour aller plus loin — trois tables lues dans les fichiers de poids (≈ 1 min)</summary>

| Modèle | $V$ | $d$ | Table d'embedding | Part du modèle |
|---|---|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | 30 522 | 384 | 11 720 448 | 52 % de 22 713 216 |
| `intfloat/multilingual-e5-small` | 250 037 | 384 | 96 014 208 | 82 % de 117 653 760 |
| `Qwen/Qwen3-0.6B` | 151 936 | 1 024 | 155 582 464 | 26 % de 596 049 920 (sans la copie de la table, `lm_head.weight`, que le fichier range aussi) |

</details>

### Les poids liés

Un modèle de langue a une table d'entrée $\mathbf{E}$, de forme $(V, d)$, et une couche de sortie qui transforme un vecteur $\mathbf{h}$ en $V$ logits : une matrice $\mathbf W_{\text{out}}$ de forme $(V, d)$ elle aussi. Les **poids liés** (*weight tying*, O. Press et L. Wolf, 2017) imposent $\mathbf W_{\text{out}} = \mathbf{E}$ : les logits $\mathbf{E}\mathbf{h}$ comparent $\mathbf{h}$ à l'embedding de chaque token. On économise $V \times d$ paramètres, souvent avec une meilleure perplexité.

```python
class TinyLM(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.head = nn.Linear(d, V, bias=False)
        self.head.weight = self.emb.weight           # one shared Parameter of shape (V, d)

m = TinyLM(1000, 64)
print(sum(p.numel() for p in m.parameters()))       # 64000, not 128000: parameters() lists it once
```

GPT-2 et Qwen3-0.6B lient leurs poids (`"tie_word_embeddings": true`), Mistral 7B et gpt-oss non ; sans poids liés, la tête de Qwen3-0.6B ajouterait 155,6 millions de paramètres.

> ⚠️ **Piège classique — changer de tokenizer sans changer la table** — Ajouter des tokens (`tok.add_tokens([...])`) sans agrandir la table fait lire des lignes inexistantes (`IndexError`) : `model.resize_token_embeddings(len(tok))`, puis un fine-tuning pour apprendre les nouvelles lignes. Remplacer tout le tokenizer revient à réentraîner le modèle (💼 E3).

---

## 202.8 · Embeddings distributionnels : co-occurrences, PPMI, SVD, word2vec ⏩

### L'hypothèse distributionnelle

Comment rapprocher « chat » de « chaton » sans dictionnaire ? L'**hypothèse distributionnelle** (Z. Harris, 1954 ; J. R. Firth, 1957 : « you shall know a word by the company it keeps ») dit que des mots aux contextes semblables ont des sens semblables (🧠 Q10) : « thé » et « café » se boivent, se servent, refroidissent. On compte donc les voisins.

### La matrice de co-occurrences

On parcourt le texte avec une **fenêtre** de $k$ positions de chaque côté : pour chaque mot $w$ et chaque mot $c$ à une distance de 1 à $k$, on ajoute 1 à $\sharp(w, c)$. C'est la **matrice de co-occurrences** $\mathbf{C}$, de forme $(V, V)$, une ligne par mot, une colonne par contexte. Dans « le vieux phare éclaire la côte », avec une fenêtre de 2, « phare » a pour contextes « le », « vieux », « éclaire » et « la ». Variante : une pondération **harmonique** (un contexte à la distance $\delta$ ajoute $1/\delta$).

Une ligne de $\mathbf{C}$ est déjà un vecteur du mot, mais un mauvais : immense, presque vide, et dominé par les mots fréquents (« le », « the »), voisins de tout le monde.

### PMI et PPMI

On ne veut pas savoir si $c$ est **souvent** près de $w$, mais s'il y est **plus souvent que par hasard**.

> 🧮 **Rappel maths — l'information mutuelle ponctuelle (PMI)** — Avec $N = \sum_{w, c} \sharp(w, c)$, on estime $p(w, c) = \sharp(w, c) / N$, $p(w) = \sum_c \sharp(w, c) / N$ (somme de la ligne) et $p(c) = \sum_w \sharp(w, c) / N$ (somme de la colonne). L'**information mutuelle ponctuelle** compare la probabilité de voir $w$ et $c$ ensemble à celle de l'indépendance :
> $$\operatorname{PMI}(w, c) = \log \frac{p(w, c)}{p(w) \cdot p(c)}, \qquad \operatorname{PPMI}(w, c) = \max\big(0, \operatorname{PMI}(w, c)\big).$$
> PMI $> 0$ : plus souvent que par hasard ; $< 0$ : moins ; $-\infty$ si $\sharp(w, c) = 0$, d'où la **PPMI** (*positive PMI*), qui vaut alors 0. La moyenne de la PMI pondérée par $p(w, c)$ est l'**information mutuelle** $I(W; C)$ des ch. 12 et 13, c'est-à-dire la divergence KL (ch. 6) entre la loi jointe et le produit des marginales, nulle exactement à l'indépendance.
>
> <details><summary>Un exemple chiffré : chien, chat, os</summary>
>
> *Exemple.* Trois mots, « chien », « chat », « os », et la matrice de comptes (lignes et colonnes dans cet ordre) :
>
> $$\begin{pmatrix} 0 & 4 & 1 \cr 4 & 0 & 1 \cr 1 & 1 & 2 \end{pmatrix}.$$
>
> Son total vaut $N = 14$. Les sommes des lignes valent 5, 5 et 4. $\operatorname{PMI}(\text{chien}, \text{chat}) = \log \frac{4/14}{(5/14)(5/14)} = \log \frac{4 \times 14}{25} = \log 2{,}24 \approx 0{,}807$ ; $\operatorname{PMI}(\text{chien}, \text{os}) = \log \frac{1 \times 14}{5 \times 4} = \log 0{,}7 \approx -0{,}357$, donc PPMI $= 0$ ; $\operatorname{PMI}(\text{os}, \text{os}) = \log \frac{2 \times 14}{16} \approx 0{,}560$.
>
> </details>

La PMI exagère les contextes **rares** : un contexte vu une fois, justement à côté de $w$, a une PMI énorme. O. Levy, Y. Goldberg et I. Dagan (2015) reprennent un réglage de word2vec : **lisser** la loi des contextes avec $\alpha = 0{,}75$,

$$p_\alpha(c) = \frac{\sharp(c)^{\alpha}}{\sum_{c'} \sharp(c')^{\alpha}}, \qquad \sharp(c) = \sum_w \sharp(w, c) \text{ (somme de la colonne)},$$

qui remplace $p(c)$ dans la PMI : la probabilité des contextes rares augmente, leur PMI diminue. `ppmi(C, alpha)` et `cooccurrence_matrix` de ta librairie calculent tout cela (🔨 B2.22).

### Réduire : la SVD tronquée

La matrice PPMI reste immense et creuse. On la **factorise** par une **SVD tronquée**, une PCA (ch. 12) **sans centrage** (centrer rendrait pleine une matrice creuse) : $\mathbf{M} \approx \mathbf U_d\mathbf S_d\mathbf V_d^\top$, et chaque ligne de $\mathbf U_d\mathbf S_d^{\thinspace 1/2}$ est l'embedding d'un mot (Levy et ses coauteurs trouvent $p = 1/2$ nettement meilleur que $\mathbf U_d\mathbf S_d$). La carte de 202.9 a été faite ainsi, sur Holmes, en deux secondes (📦 B2.24).

<details>
<summary>📚 Pour aller plus loin — la SVD tronquée avec scikit-learn (≈ 1 min)</summary>

`sklearn.decomposition.TruncatedSVD(n_components=d)` accepte une matrice creuse de `scipy.sparse` ; sa méthode `fit_transform` rend $\mathbf U_d \mathbf S_d$, et `singular_values_` les valeurs singulières. `np.linalg.svd(M, full_matrices=False)` fait la SVD complète d'une petite matrice dense.

```python
import numpy as np
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(n_components=100, random_state=0)
US = svd.fit_transform(M)                 # M: the sparse PPMI matrix, shape (V, V); US = U_d S_d
E = US / np.sqrt(svd.singular_values_)    # U_d S_d^(1/2): one 100-d vector per word
```

</details>

### word2vec : prédire plutôt que compter

En 2013, T. Mikolov et ses collègues de Google proposent **word2vec** : au lieu de compter puis factoriser, on **apprend** les vecteurs par une tâche de prédiction. En **skip-gram**, chaque mot $w$ doit prédire les mots $c$ de sa fenêtre. Deux tables : $\mathbf{E}$, dont la ligne $\mathbf v_w$ représente $w$ au centre, et $\mathbf{E}'$, dont la ligne $\mathbf u_c$ représente $c$ en contexte ; le score de la paire est $\mathbf u_c^\top \mathbf v_w$.

Une softmax sur les $V$ mots demanderait $V$ produits scalaires par paire. L'**échantillonnage négatif** (*negative sampling*, Mikolov et coll., NeurIPS 2013) la remplace par une **régression logistique** (ch. 13) : distinguer la vraie paire $(w, c)$ de $K$ paires $(w, n_k)$ où $n_k$ est un mot tiré au hasard, le **négatif**.

![Le skip-gram avec échantillonnage négatif : le vecteur de « éclaire » est comparé à deux vrais contextes, phare et côte (sigmoïde vers 1), et à trois mots tirés au hasard (sigmoïde vers 0)](figures/skipgram.png)

*À regarder : les deux couleurs de flèches ; le même vecteur de « éclaire » doit avoir un grand score avec ses vrais voisins, un petit avec les mots tirés au hasard.*

La loss d'une paire est

$$L = -\log \sigma(\mathbf u_c^\top \mathbf v_w) - \sum_{k=1}^{K} \log \sigma(-\mathbf u_{n_k}^\top \mathbf v_w).$$

Le premier terme pousse $\sigma(\mathbf u_c^\top \mathbf v_w)$ vers 1 : le vrai contexte doit avoir un grand score. Chaque terme de la somme pousse $\sigma(\mathbf u_{n_k}^\top \mathbf v_w)$ vers 0, puisque $\sigma(-s) = 1 - \sigma(s)$. Chaque pas ne touche que $K + 2$ lignes des tables (∂ B2.7 te fait calculer les gradients).

> ✋ **Arrête-toi — qui coûte le plus ?** — Le vrai contexte a un score de 1,5 ; un négatif a un score de 1. Lequel des deux termes de la loss est le plus grand : $-\log \sigma(1{,}5)$ ou $-\log \sigma(-1)$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le négatif : $-\log \sigma(-1) \approx 1{,}313$ contre $-\log \sigma(1{,}5) \approx 0{,}201$. Un mot tiré au hasard qui a un score positif est l'erreur la plus chère ; c'est lui que le gradient corrige le plus.
>
> </details>

Trois réglages de l'article font la qualité des vecteurs : la loi des négatifs (la fréquence à la puissance 3/4, qui tire plus souvent les mots rares), leur nombre ($K$ de 5 à 20 sur de petits corpus) et le **sous-échantillonnage** des mots fréquents (« le », « the » sont jetés la plupart du temps) ; le détail chiffré est replié en fin de section.

L'autre version, **CBOW** (*continuous bag of words*), prédit le mot central à partir de la moyenne de ses contextes. On garde $\mathbf{E}$ (parfois $\mathbf{E} + \mathbf{E}'$). Le 📦 B2.25 te fait entraîner un skip-gram en PyTorch sur Verne.

> 🕰️ **Mise à jour (2026) — word2vec et les embeddings statiques** — **En 2018 :** word2vec, GloVe et fastText, **un** vecteur par mot, étaient les embeddings de référence de tout réseau de texte. · **Aujourd'hui :** ils ont été supplantés par les embeddings **contextuels** des Transformers (202.10) pour presque toutes les tâches ; ils restent utiles pour comprendre les embeddings, pour des systèmes très légers, et comme point de comparaison. · **Faut-il quand même l'apprendre ?** Oui : l'échantillonnage négatif est le cousin des losses contrastives de CLIP (B1) et des modèles d'embedding de phrases. · *Source :* [Levy, Goldberg et Dagan, TACL 2015](https://aclanthology.org/Q15-1016/).

<details>
<summary>📚 Pour aller plus loin — un exemple chiffré, les trois réglages, GloVe et la PMI cachée de word2vec (≈ 3 min)</summary>

**Un exemple chiffré** ($d = 3$, $K = 2$). $\mathbf v_w = (0{,}5 ;\ -1 ;\ 2)$, le vrai contexte $\mathbf u_c = (1 ;\ 0 ;\ 0{,}5)$, deux négatifs $\mathbf u_{n_1} = (0 ;\ 1 ;\ 0)$ et $\mathbf u_{n_2} = (-1 ;\ 0{,}5 ;\ 1)$. Scores : $\mathbf u_c^\top \mathbf v_w = 0{,}5 + 0 + 1 = 1{,}5$, puis $-1$ et $-0{,}5 - 0{,}5 + 2 = 1$. $L = -\log \sigma(1{,}5) - \log \sigma(1) - \log \sigma(-1) \approx 0{,}201 + 0{,}313 + 1{,}313 = 1{,}828$. `F.logsigmoid` calcule $\log \sigma$ sans débordement (le log-sum-exp du ch. 17) :

```python
import torch
import torch.nn.functional as F

v_w = torch.tensor([0.5, -1.0, 2.0])
u_c = torch.tensor([1.0, 0.0, 0.5])
u_neg = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.5, 1.0]])         # K = 2 negatives
loss = -F.logsigmoid(u_c @ v_w) - F.logsigmoid(-(u_neg @ v_w)).sum()
print(round(loss.item(), 3))                                       # 1.828
```

**Les trois réglages.**
- **la loi des négatifs** : la fréquence à la puissance 3/4, nettement meilleure que la fréquence brute ou l'uniforme. Deux mots vus 100 fois et 1 fois passent de 0,990 et 0,010 à 0,969 et 0,031 ($100^{0{,}75} \approx 31{,}6$) : le rare est tiré trois fois plus souvent ;
- **le nombre de négatifs** : $K$ de 5 à 20 sur de petits corpus, de 2 à 5 sur de très grands ;
- **le sous-échantillonnage des mots fréquents** : chaque occurrence d'un mot de fréquence $f(w)$ est **jetée** avec la probabilité $1 - \sqrt{t / f(w)}$, $t \approx 10^{-5}$ ; un mot qui fait 1 % du texte est jeté 97 fois sur 100.

**GloVe** (J. Pennington, R. Socher et C. Manning, EMNLP 2014) part des comptes, mais apprend les vecteurs par descente de gradient : il ajuste le produit scalaire de deux vecteurs (plus deux biais) au **logarithme** du compte $X_{ij}$, par moindres carrés pondérés par $f(X_{ij}) = \min\big(1, (X_{ij} / 100)^{3/4}\big)$, qui limite le poids des paires très fréquentes ; ses comptes utilisent la pondération harmonique.

O. Levy et Y. Goldberg (2014) ont montré que le skip-gram à $K$ négatifs **factorise implicitement** la PMI décalée : à l'optimum, $\mathbf u_c^\top \mathbf v_w = \operatorname{PMI}(w, c) - \log K$. Compter et prédire apprennent au fond la même chose ; leur article de 2015 montre qu'avec les mêmes réglages (le lissage $\alpha = 0{,}75$, le sous-échantillonnage, la pondération de la SVD), les méthodes par comptage font jeu égal avec word2vec sur plusieurs tâches : une bonne part de l'avance de word2vec venait de ses réglages. Le lissage, chiffré sur l'exemple de la PMI : $p_\alpha$ vaut 0,351 pour « chien » et « chat » (au lieu de 0,357) et 0,297 pour « os » (au lieu de 0,286).

**Le sous-échantillonnage, chiffré.** $1 - \sqrt{10^{-5} / 10^{-2}} = 1 - \sqrt{10^{-3}} \approx 0{,}968$ ; un mot de fréquence $10^{-5}$ n'est jamais jeté : moins de paires inutiles avec « le » ou « the », un entraînement plus rapide, de meilleurs vecteurs pour les mots rares. fastText (2017) ajoute des n-grammes de caractères pour les mots rares. *Source :* [Pennington, Socher et Manning, GloVe, EMNLP 2014](https://aclanthology.org/D14-1162.pdf).

</details>

---

## 202.9 · Géométrie des embeddings : cosinus, voisins, analogies, visualisation, biais ⏩

### Le cosinus

On compare deux embeddings par la **similarité cosinus** (0B, B1) :

$$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert\mathbf{a}\rVert\thinspace\lVert\mathbf{b}\rVert} \in [-1, 1].$$

Elle compare des **directions** : la norme d'un embedding de mot dépend aussi de sa fréquence et de l'entraînement, pas seulement du sens.

> ✋ **Arrête-toi — cosinus et distance** — Deux vecteurs de norme 1 ont un cosinus de 0,5. Que vaut le carré de leur distance euclidienne ? (Développe $\lVert\mathbf{a} - \mathbf{b}\rVert^2$.)
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> 1 : $\lVert\mathbf{a} - \mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2 \cdot \mathbf{a} \cdot \mathbf{b} = 2 - 2 \times 0{,}5$. Pour des vecteurs normalisés, la distance classe les voisins dans le même ordre que le cosinus.
>
> </details>

Pour des vecteurs **normalisés**, le cosinus est un produit scalaire, et la distance euclidienne classe les voisins dans le même ordre, puisque $\lVert\mathbf{a} - \mathbf{b}\rVert^2 = 2 - 2\cos(\mathbf{a}, \mathbf{b})$ (🧠 Q12). On normalise donc les lignes une fois, puis un produit matriciel donne tous les cosinus : c'est `cosine_similarity_matrix(A, B)` de ta librairie, avec un petit $\varepsilon$ ajouté aux normes pour qu'un vecteur nul ait un cosinus de 0 (🔨 B2.23).

### Les plus proches voisins

Les **voisins** d'un mot sont les lignes de plus grand cosinus avec la sienne. Sur les vecteurs PPMI + SVD de Holmes de la carte ci-dessous, ceux de « father » sont « sister », « son » et « wife » ; ceux de « three », « four », « hundred », puis un intrus, « smack », qui vient d'une seule phrase (« Smack! smack! smack! Three gone… ») : un mot rare, vu à côté de « three », garde une forte PPMI malgré le lissage. `most_similar(E, query, k, exclude)` de ta librairie rend les $k$ plus proches (🔨 B2.23).

### Les analogies

Mikolov et coll. (2013) ont rendu célèbres les **analogies vectorielles** : $\mathbf v_{\text{Madrid}} - \mathbf v_{\text{Espagne}} + \mathbf v_{\text{France}}$ est plus proche de $\mathbf v_{\text{Paris}}$ que de tout autre vecteur. Pour « $a$ est à $b$ ce que $c$ est à ? », la méthode **3CosAdd** cherche

$$x^\ast = \arg\max_{x \notin \lbrace a, b, c\rbrace} \cos(\mathbf{x}, \mathbf{b} - \mathbf{a} + \mathbf{c}).$$

La différence $\mathbf{b} - \mathbf{a}$ capte une **relation** (« capitale de »), qu'on ajoute à $\mathbf{c}$.

L'exclusion n'est pas un détail : sur de vrais embeddings, le plus proche de $\mathbf{b} - \mathbf{a} + \mathbf{c}$ est souvent $\mathbf{c}$ ou $\mathbf{b}$ lui-même, et des analogies spectaculaires ne tiennent que grâce à elle (✏️ B2.2).

<details>
<summary>📚 Pour aller plus loin — une analogie sur des vecteurs jouets (≈ 1 min)</summary>

*Exemple* (des vecteurs jouets en dimension 3, dont les axes seraient « être une ville », « être français », « être italien ») : France $= (0{,}1 ;\ 1 ;\ 0)$, Paris $= (1 ;\ 1 ;\ 0{,}1)$, Italie $= (0{,}1 ;\ 0 ;\ 1)$, Rome $= (1 ;\ 0{,}1 ;\ 1)$, Milan $= (0{,}6 ;\ 0 ;\ 1)$, Lyon $= (0{,}6 ;\ 1 ;\ 0)$. Pour « France est à Paris ce que Italie est à ? », la requête vaut Paris − France + Italie $= (1 ;\ 0 ;\ 1{,}1)$. Cosinus : Rome 0,996, Milan 0,981, Italie 0,803, Paris 0,527, Lyon 0,346, France 0,067. On **exclut** France, Paris et Italie, les trois mots de la question : la réponse est Rome, de justesse devant Milan.

</details>

### Visualiser

Une PCA ou un UMAP en 2D (ch. 12) montre des groupes, avec les précautions du ch. 12 : la projection perd presque toute l'information.

![Carte PCA d'embeddings PPMI + SVD de Holmes : cinq groupes de mots anglais, nombres, moments, famille, corps et couleurs, presque séparés](figures/carte_embeddings.png)

*À regarder : cinq groupes qui se séparent presque, sans aucun label ; puis « minutes » et « year », rangés près des nombres.*

« minutes » est près des nombres parce qu'un nombre précède près de la moitié de ses 46 occurrences (« ten minutes »). Le 📈 B2.27 te fait lire une carte de tes vecteurs word2vec de Verne.

### Les biais des embeddings

Un embedding résume les cooccurrences d'un corpus : il en hérite les **stéréotypes**. T. Bolukbasi et coll. (NeurIPS 2016) l'ont montré sur les vecteurs word2vec de Google News : les analogies sur la direction « he → she » reproduisent des stéréotypes de métiers, jusqu'au titre de leur article (« l'homme est au programmeur ce que la femme est à la femme au foyer »). Leur correction, retirer à certains mots leur composante sur une **direction de genre**, **cache** le biais plus qu'elle ne le supprime (H. Gonen et Y. Goldberg, 2019) : les mots stéréotypés restent groupés entre eux. Ces biais passent dans tout système qui classe par cosinus, un moteur de recrutement par exemple (⚖️ B2.11, B6).

> 💼 **En entreprise** — Les analogies impressionnent en démonstration ; en production, ce qui sert, ce sont les **voisins** (synonymes, regroupement de produits, doublons), évalués sur des paires que l'équipe juge proches ou non.

---

## 202.10 · Embeddings contextuels et embeddings de phrases ; recherche sémantique ⏩

### Un mot, plusieurs sens

Un embedding statique donne **un seul** vecteur à « glace », à la vanille ou de salle de bains : une moyenne de ses emplois (🧠 Q11). Un Transformer (B3) calcule pour chaque token un vecteur qui dépend de **toute** la phrase, la sortie de son dernier bloc $\mathbf h_t$ : un **embedding contextuel**. Dans « la glace a fondu » et « il se regarde dans la glace », « glace » part de la même ligne de la table mais sort avec deux vecteurs différents (🔬 B2.29). Un **encodeur** comme BERT rend ces vecteurs dans `last_hidden_state`, de forme $(N, T, d)$.

### D'une suite de vecteurs à un vecteur de phrase

Pour comparer deux phrases, il faut **un** vecteur par phrase.

> ✋ **Arrête-toi — la moyenne et le padding** — Dans un batch, une phrase de 3 tokens est complétée par 2 `[PAD]` pour s'aligner sur une phrase de 5 tokens. Si tu fais la moyenne de ses 5 vecteurs de sortie, qu'est-ce qui cloche ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Les deux `[PAD]` entrent dans la moyenne : le vecteur de la phrase dépend alors de la longueur de sa voisine dans le batch. Il faut ne moyenner que les vrais tokens, grâce au masque d'attention.
>
> </details>

Le plus courant est le **mean pooling** (*moyenne des tokens*) : la moyenne des $\mathbf h_t$, en ignorant le padding grâce au masque d'attention,

$$\mathbf{s} = \frac{\sum_t m_t \cdot \mathbf h_t}{\sum_t m_t},$$

où $m_t = 1$ pour un vrai token et 0 pour un `[PAD]`. D'autres modèles prennent le token `[CLS]` ou le dernier token ; chacun est entraîné pour **un** pooling, écrit dans sa fiche modèle.

Un BERT ordinaire, moyenné ainsi, donne de mauvais embeddings de phrases ; N. Reimers et I. Gurevych (Sentence-BERT, EMNLP 2019) l'ont fine-tuné **en siamois** : le même réseau encode deux phrases, et la loss rapproche celles de même sens.

### Deux modèles d'embedding de phrases

Le notebook utilise `sentence-transformers/all-MiniLM-L6-v2` (anglais, $d = 384$, textes tronqués à 256 tokens) ; `intfloat/multilingual-e5-small` couvre une centaine de langues, mais demande des **préfixes** obligatoires (« query: », « passage: »).

<details>
<summary>📚 Pour aller plus loin — les deux modèles en détail (≈ 1 min)</summary>

| | `sentence-transformers/all-MiniLM-L6-v2` | `intfloat/multilingual-e5-small` |
|---|---|---|
| Langues | anglais | une centaine de langues |
| Paramètres | 22 713 216 | 117 653 760 (dont 82 % de table, 202.7) |
| Dimension $d$ | 384 | 384 |
| Couches | 6 | 12 |
| Longueur | textes tronqués à 256 tokens (fiche modèle) | 512 tokens |
| Pooling | moyenne avec masque | moyenne avec masque |
| Préfixes | aucun | **obligatoires** : « query: » pour une requête, « passage: » pour un document (« query: » pour les autres tâches) |
| Licence | Apache 2.0 | MIT |

Lus le 1ᵉʳ novembre 2026 sur les fiches modèles et les fichiers de poids. MiniLM a été fine-tuné sur un milliard de paires de phrases avec une loss contrastive, comme CLIP (B1).

Sentence-BERT trouve la paire la plus proche parmi 10 000 phrases en 5 secondes environ, contre ≈ 65 heures pour un BERT qui lit les deux phrases ensemble : chaque phrase n'est encodée qu'**une fois**.

</details>

### Une recherche sémantique en trois gestes

La **recherche sémantique** retrouve des documents par le **sens**, pas par les mots : **indexer** (l'embedding normalisé de chaque document, calculé une fois), **interroger** (l'embedding de la requête, puis ses cosinus avec tous les documents, un produit matriciel), **classer** (les $k$ plus grands cosinus). Avec MiniLM, la requête « I can't log in to my account » trouve en tête « How do I reset a forgotten password? » (cosinus 0,502), devant une phrase sur un ordinateur qui ne démarre plus (0,293) : aucun mot de la requête n'est dans le document trouvé. Le code, vingt lignes, est replié ci-dessous.

Avec e5 multilingue, les cosinus sont tous élevés (de 0,76 à 0,86 sur ces phrases traduites en français), et l'ordinateur passe juste devant le mot de passe. Seul le **classement** compte, un seuil choisi pour un modèle ne vaut rien pour un autre, et l'on évalue sur ses propres requêtes (📦 B2.28 : des passages de Holmes avec MiniLM).

Sur des millions de documents, une **base de données vectorielle** (ch. 7) trouve des voisins approchés, et un **cross-encoder**, qui lit la requête et le document ensemble, reclasse souvent les premiers résultats : c'est la recherche d'un RAG (B4, 💼 E5).

<details>
<summary>📚 Pour aller plus loin — la recherche sémantique en vingt lignes (≈ 1 min)</summary>

```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

name = "sentence-transformers/all-MiniLM-L6-v2"
rev = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"             # a fixed revision of the repository (ch. 29, B1)
tok = AutoTokenizer.from_pretrained(name, revision=rev)
model = AutoModel.from_pretrained(name, revision=rev).eval()

def embed(texts):
    batch = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    with torch.inference_mode():
        h = model(**batch).last_hidden_state                   # (N, T, 384): one vector per token
    m = batch["attention_mask"].unsqueeze(-1).float()          # (N, T, 1): 1 for real tokens, 0 for padding
    s = (h * m).sum(dim=1) / m.sum(dim=1)                      # mean pooling with the mask
    return F.normalize(s, dim=1)                               # norm 1: cosine = dot product

docs = ["The train to Lyon leaves at nine.", "My laptop will not start after the update.",
        "Our cat sleeps all day on the sofa.", "How do I reset a forgotten password?",
        "The bakery sells fresh bread every morning."]
D = embed(docs)                                                # (5, 384), computed once
sims = embed(["I can't log in to my account"]) @ D.T           # (1, 5) cosines
for i in sims[0].argsort(descending=True)[:3]:
    print(round(sims[0, i].item(), 3), docs[i])
# 0.502 How do I reset a forgotten password?
# 0.293 My laptop will not start after the update.
# 0.042 The bakery sells fresh bread every morning.
```

</details>

> 🕰️ **Mise à jour (2026) — les embeddings de phrases** — **En 2018 :** pour un vecteur de phrase, on moyennait des vecteurs word2vec ou GloVe, ou les sorties d'un réseau sans fine-tuning pour cette tâche. · **Aujourd'hui :** des modèles dédiés (all-MiniLM-L6-v2, e5, BGE, GTE…), comparés sur le benchmark MTEB ; beaucoup demandent des **préfixes** dont l'oubli dégrade la recherche sans message d'erreur ; `sentence-transformers` les emballe en une ligne, mais `transformers` et un mean pooling suffisent. · **Faut-il quand même l'apprendre ?** Oui : c'est la brique de toute recherche sémantique et de tout RAG. · *Sources :* [fiche modèle de multilingual-e5-small, révision `614241f`](https://huggingface.co/intfloat/multilingual-e5-small/blob/614241f622f53c4eeff9890bdc4f31cfecc418b3/README.md) ; [Reimers et Gurevych, arXiv:1908.10084](https://arxiv.org/abs/1908.10084).

> ⚠️ **Piège classique — la longueur maximale** — Pour all-MiniLM-L6-v2, `tok.model_max_length` vaut 512, mais la fiche modèle tronque à 256 tokens : passe `max_length=256`, et découpe les longs documents en passages avant de les indexer, sinon leur fin est ignorée sans prévenir.

## 202.11 · Classer des textes avec un petit encodeur

MiniLM **figé** ou **fine-tuné** : la partie F du notebook compare ces deux usages.

<details>
<summary>📚 Deux façons de se servir d'un encodeur (≈ 2 min ; parcours C)</summary>

*Figé* : chaque phrase devient son embedding (la moyenne masquée de §202.10), calculé une fois, et une régression logistique (ch. 13) apprend à séparer les classes. C'est l'extraction de features de B1, en texte : quelques secondes de calcul, rien à régler, et un résultat déjà bon quand les classes se lisent dans les **mots**. *Fine-tuné* : on ajoute une tête `nn.Linear(384, 2)` sur la moyenne, et on laisse apprendre le **dernier bloc** de l'encodeur avec elle, les cinq autres gelés. Le gradient ne traverse qu'un bloc sur six, moins d'un dixième des paramètres apprennent, et l'entraînement tient en une minute de CPU pour 800 phrases. Le fine-tuning de tous les blocs coûte plus de calcul, de mémoire et de données, pour un gain souvent faible sur une petite tâche.

</details>

> ✋ **Arrête-toi — les mêmes mots** — « The food was great, but the service was awful. » et « The food was awful, but the service was great. » : avec des vecteurs de tokens figés, que vaut la différence de leurs moyennes ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Zéro : ce sont les mêmes tokens dans un autre ordre, donc la même moyenne, pour deux avis opposés. Les vecteurs contextuels de MiniLM diffèrent un peu, mais la moyenne dilue ce qui distingue les deux phrases.
>
> </details>

<details>
<summary>📚 Pourquoi le fine-tuning peut gagner, et comment le vérifier (≈ 3 min ; parcours C)</summary>

**Ce que la moyenne oublie.** Une moyenne compte les mots ; elle oublie leurs rôles. Dans « A était bon, mais B était mauvais », c'est la proposition après « but » qui porte l'avis ; avec « although », c'est l'autre. Un bloc d'attention qui apprend peut faire porter à chaque token ce que dit la construction de sa phrase, avant la moyenne ; une régression logistique sur une moyenne figée ne le peut pas.

**Une comparaison honnête.** Les deux modèles se jugent sur le **même** test, et la différence se mesure **appariée**, phrase par phrase (`paired_bootstrap_diff` et McNemar, bonus B9) : sur 400 phrases, l'intervalle d'une accuracy fait quelques points de large. Le test utilise des adjectifs **jamais vus** à l'entraînement : un modèle qui n'aurait appris que la liste des mots ne passerait pas. On rapporte le coût à côté du gain : une minute de CPU et une copie du modèle, contre quelques secondes.

Pour la suite : B4 (§204.9) compare un encodeur fine-tuné, un LLM en zéro-shot et une baseline TF-IDF sur une vraie tâche de classification.

</details>

<details>
<summary>À ouvrir après le 🔮 B2.34 : le fine-tuning en images</summary>

![Les 400 phrases de test projetées sur deux axes, de l'encodeur tel quel (epoch 0) à la fin du fine-tuning du dernier bloc (epoch 8) : les points bleus (avis positifs) et orange (négatifs) se séparent le long de l'axe horizontal, les phrases en « but » et « although » en dernier](figures/anim_fine_tuning.gif)

*Regarde les gros points, les phrases à deux propositions : au départ, mêlés au milieu ; ils rejoignent leur camp au fil des epochs. — [version fixe](figures/anim_fine_tuning.png) · [pas à pas](figures/anim_fine_tuning_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

</details>

---

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Les quatorze pièges du chapitre, en un tableau (≈ 3 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Compter les caractères avec `len` sur des octets, ou l'inverse | `len("Ça coûte 15 €".encode())` vaut 17, pas 13 | savoir si l'on manipule un `str` (points de code) ou un `bytes` (octets) |
| Normaliser autrement à l'entraînement et à l'usage | corpus en NFD, textes des utilisateurs en NFC | une même normalisation (NFC en général), écrite dans la configuration du tokenizer |
| Décoder les tokens un par un | `[tok.decode([i]) for i in ids]` affiche « � » au milieu des accents | décoder la liste entière ; en génération, garder les octets d'un caractère incomplet |
| Appliquer les fusions dans l'ordre de lecture | la première paire trouvée de gauche à droite, au lieu de la plus petite par rang | fusionner toujours la paire voisine de plus petit rang |
| Croire que « the » et « Ġthe » sont le même token | une espace ajoutée en tête de prompt change le premier identifiant | regarder `convert_ids_to_tokens` ; garder les espaces telles qu'à l'entraînement |
| Un BPE au niveau caractère sans `unk_token` | `models.BPE()` jette sans prévenir « L », « e » et la ponctuation inconnus | déclarer un `unk_token`, ou travailler au niveau octet |
| Laisser passer un token spécial écrit par un utilisateur | `"<|endoftext|>"` dans un texte reçu devient l'identifiant 50 256 | filtrer ces chaînes avant `encode` (`tiktoken` les refuse par défaut) |
| Comparer des perplexités entre tokenizers | deux modèles aux vocabulaires différents | comparer à tokenizer égal, ou en bits par caractère (ch. 22) |
| Estimer un coût d'API en mots | « 1 000 mots = 1 000 tokens », pour un texte en français | mesurer la fertilité sur ses textes, avec le tokenizer du modèle |
| Ajouter des tokens sans agrandir la table | `tok.add_tokens([...])`, puis `IndexError` dans `nn.Embedding` | `model.resize_token_embeddings(len(tok))`, puis un fine-tuning |
| Une analogie sans exclusion | le mot le plus proche de $\mathbf{b} - \mathbf{a} + \mathbf{c}$ est $\mathbf{c}$ | exclure $a$, $b$ et $c$, et le dire en présentant le résultat |
| Un mean pooling sans masque | le vecteur d'une phrase change avec la longueur des autres phrases du batch | multiplier par le masque d'attention avant de sommer, diviser par sa somme |
| Oublier les préfixes d'un modèle d'embedding | des requêtes e5 sans « query: » | lire la fiche modèle : préfixes, pooling, longueur maximale |
| Comparer des cosinus entre modèles | « 0,8 est pertinent » choisi pour un modèle, appliqué à un autre | ne regarder que le classement, ou recalibrer le seuil sur des exemples annotés |

</details>

## Liens avec les autres chapitres 🔗

<details>
<summary>D'où vient chaque notion, et où elle resservira (≈ 1 min)</summary>

- **0A et 0B** : chaînes, UTF-8, expressions régulières ; produit scalaire, norme, similarité cosinus.
- **Ch. 6** : Huffman et la compression sans perte (BPE est un compresseur), la perplexité, la divergence KL.
- **Ch. 12, 13 et 17** : one-hot, PCA et SVD, UMAP ; l'information mutuelle, dont la PMI est la version ponctuelle ; régression logistique, sigmoïde et log-sum-exp, au cœur de l'échantillonnage négatif.
- **Ch. 18, 20, 22 et 24** : la règle de la chaîne (gradient d'une ligne lue deux fois), la boucle d'entraînement ; le vocabulaire, `encode`, `decode` et le token inconnu ; `nn.Embedding` et la génération mot par mot.
- **B1** : des embeddings d'images comparés par cosinus ; fiche modèle, licence et révision figée ; la loss contrastive de CLIP.
- **B3** : le mini-GPT **réutilise ton `BPETokenizer`** sur Holmes et Verne, ajoute des encodages de **position** aux embeddings de tokens et discute les poids liés.
- **B4** : la recherche dense d'un RAG avec `cosine_similarity_matrix` de ta librairie et un modèle d'embedding de phrases ; les tokens spéciaux des modèles de chat ; le coût en tokens d'un prompt.
- **B6** : les biais des modèles, dont ceux des embeddings.

</details>

## Guide de lecture et de travail

Ce chapitre est son propre cours : **tous les parcours lisent la fiche**, d'où ses dix sections marquées ⏩ ; les encadrés repliés sont facultatifs. Le notebook télécharge quelques tokenizers (quelques Mo, sans les poids), puis all-MiniLM-L6-v2 (≈ 90 Mo) ; tout tourne sur CPU.

**Parcours rapide** : toute la fiche, les quiz Q1, Q2 et Q4 à Q11, les trois rappels, ✏️ B2.1, B2.3, B2.5, 🧮 B2.8, 🗣️ B2.10, ⚖️ B2.11 ; dans le notebook B2.13 à B2.18, B2.23, B2.28 et B2.30 ; les entretiens (liste exacte : `docs/PARCOURS.md`).

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- Le [cours LLM de Hugging Face, chapitre 6](https://huggingface.co/learn/llm-course/fr/chapter6/1) (en français) : la bibliothèque `tokenizers`, et une page par algorithme (BPE, WordPiece, Unigram), avec le code de chaque entraînement.
- A. Karpathy, [`minbpe`](https://github.com/karpathy/minbpe) et sa vidéo « Let's build the GPT Tokenizer » (2024) : un BPE au niveau octet en quelques centaines de lignes de Python, jusqu'au tokenizer de GPT-4.
- D. Jurafsky et J. H. Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/), 3ᵉ édition en ligne (version du 19 août 2026) : chapitre 2 (*Words and Tokens*), chapitre 5 (*Embeddings*) et annexe J (*PPMI*).
- A. Petrov, E. La Malfa, P. Torr et A. Bibi, « [Language Model Tokenizers Introduce Unfairness Between Languages](https://proceedings.neurips.cc/paper_files/paper/2023/hash/74bb24dca8334adce292883b4b651eda-Abstract.html) », NeurIPS 2023 : le surcoût de la tokenisation dans 200 langues.
- R. Sennrich, B. Haddow et A. Birch, « [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) », ACL 2016 : l'article qui a fait de BPE un tokenizer (📄 B2.12).
- T. Bolukbasi et coll., NeurIPS 2016, et H. Gonen et Y. Goldberg, 2019 : la direction de genre (la première composante principale des différences de dix paires, « she » − « he », « mother » − « father »…), neutraliser, égaliser, et pourquoi cela cache le biais.

</details>
