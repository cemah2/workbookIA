# B2 · Tokenisation et embeddings — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [202.1](#2021--du-texte-aux-nombres--caractères-mots-sous-mots-) · [202.2](#2022--unicode-utf-8-et-normalisation-) · [202.3](#2023--byte-pair-encoding--apprendre-et-appliquer-les-fusions-) · [202.4](#2024--bpe-au-niveau-octet-pré-tokenisation-et-tokens-spéciaux-) · [202.5](#2025--wordpiece-unigram-sentencepiece--la-bibliothèque-tokenizers-et-les-tokenizers-des-modèles-) · [202.6](#2026--coûts-et-biais-de-la-tokenisation--fertilité-contexte-prix-chiffres-) · [202.7](#2027--embeddings--de-one-hot-à-nnembedding-entraînement-et-poids-liés-) · [202.8](#2028--embeddings-distributionnels--co-occurrences-ppmi-svd-word2vec-) · [202.9](#2029--géométrie-des-embeddings--cosinus-voisins-analogies-visualisation-biais-) · [202.10](#20210--embeddings-contextuels-et-embeddings-de-phrases--recherche-sémantique-) · [202.11](#20211--classer-des-textes-avec-un-petit-encodeur)

## 202.1 · Du texte aux nombres : caractères, mots, sous-mots ⏩

→ Dans la fiche : [202.1](01_fiche.md#2021--du-texte-aux-nombres--caractères-mots-sous-mots-)

![La phrase « Les chatons s'endorment paisiblement. » découpée en 37 caractères, en 7 mots, puis en 11 tokens par GPT-2 et par CamemBERT, qui ne coupent pas aux mêmes endroits](figures/niveaux.png)

*À regarder : les deux lignes du bas ; les mots fréquents (« Les », « ment ») restent entiers, « paisiblement » se découpe, et les deux tokenizers ne coupent pas pareil.*

## 202.2 · Unicode, UTF-8 et normalisation ⏩

→ Dans la fiche : [202.2](01_fiche.md#2022--unicode-utf-8-et-normalisation-)

![En haut, une chaîne : un str, une suite de points de code ; encode en UTF-8 donne un bytes, une suite d'octets ; decode refait le str. En bas, le caractère ê sous deux formes : NFC, un seul point de code, U+00EA ; NFD, la lettre e, U+0065, suivie de l'accent combinant U+0302. unicodedata.normalize passe de l'une à l'autre.](schemas/points_octets.png)

*À regarder : exemple choisi pour l'image (ê), sans compte d'octets : il est dans ✏️ B2.1.*

## 202.3 · Byte Pair Encoding : apprendre et appliquer les fusions ⏩

→ Dans la fiche : [202.3](01_fiche.md#2023--byte-pair-encoding--apprendre-et-appliquer-les-fusions-)

![BPE sur low × 3, lower × 3, lowest × 1, newer × 5, wider × 2 : sept fusions, de e + r à lo + wer, s'ajoutent une à une à la table, et le corpus passe de 65 à 23 tokens](figures/anim_fusions_bpe.gif)

*Suis la paire entourée d'orange : elle devient un token dans tous les mots à la fois, la table des fusions s'allonge à droite et le compteur de tokens baisse ; « lower » finit en lo + wer, pas en low + er. — [version fixe](figures/anim_fusions_bpe.png) · [pas à pas](figures/anim_fusions_bpe_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Les six fusions BPE du corpus chat, chats, chaton, rat, raton, et le découpage des cinq mots après chacune](figures/fusions_bpe.png)

*À regarder : la ligne de la fusion 2, l'égalité départagée, puis « raton », qui reste « rat » + « on » faute d'une septième fusion.*

## 202.4 · BPE au niveau octet, pré-tokenisation et tokens spéciaux ⏩

→ Dans la fiche : [202.4](01_fiche.md#2024--bpe-au-niveau-octet-pré-tokenisation-et-tokens-spéciaux-)

![Une chaîne : le texte ; le pré-tokenizer le coupe en morceaux, et aucune fusion ne franchit leur frontière ; chaque morceau devient des octets, donc jamais de token inconnu ; les fusions apprises les regroupent ; des identifiants sortent. Dessous, les tokens spéciaux : BOS, EOS, PAD, UNK, et CLS, SEP, MASK, jamais découpés.](schemas/bpe_octets.png)

*À regarder : schéma de principe, sans fusions chiffrées.*

## 202.5 · WordPiece, Unigram, SentencePiece ; la bibliothèque `tokenizers` et les tokenizers des modèles ⏩

→ Dans la fiche : [202.5](01_fiche.md#2025--wordpiece-unigram-sentencepiece--la-bibliothèque-tokenizers-et-les-tokenizers-des-modèles-)

![Quatre cartes. BPE : fusionner la paire la plus fréquente. WordPiece : fusionner la paire dont les morceaux vont surtout ensemble, et marquer la suite d'un mot par deux dièses. Unigram : partir d'un grand vocabulaire et l'élaguer. SentencePiece : une bibliothèque qui entraîne BPE ou Unigram sur le texte brut, l'espace compris.](schemas/quatre_methodes.png)

*À regarder : ce sont les critères de la §202.5, sans le choix de l'exemple du ✋.*

## 202.6 · Coûts et biais de la tokenisation : fertilité, contexte, prix, chiffres ⏩

→ Dans la fiche : [202.6](01_fiche.md#2026--coûts-et-biais-de-la-tokenisation--fertilité-contexte-prix-chiffres-)

![Nombre de tokens nécessaires pour la Déclaration universelle des droits de l'homme dans quinze langues, rapporté au texte anglais, pour GPT-2, gpt-oss (o200k), Qwen3 et XLM-R : avec GPT-2, environ 2 fois plus en français, en espagnol et en allemand, 6,5 fois en russe, 9 fois en hindi, 19 fois en tamoul et 22 fois en birman ; avec les tokenizers multilingues, les écarts se réduisent, sans disparaître](figures/fertilite.png)

*À regarder : les barres bleues de GPT-2, qui montent jusqu'à 22 fois l'anglais, et les barres de XLM-R, presque toutes près de 1.*

## 202.7 · Embeddings : de one-hot à `nn.Embedding`, entraînement et poids liés ⏩

→ Dans la fiche : [202.7](01_fiche.md#2027--embeddings--de-one-hot-à-nnembedding-entraînement-et-poids-liés-)

![À gauche, un one-hot : un 1 à la position i, des 0 ailleurs. Il multiplie une table E de V lignes et d colonnes ; le résultat est la ligne i de la table, surlignée. nn.Embedding fait cette lecture sans construire le one-hot. À droite, les poids liés : la même table sert à l'entrée et, transposée, à la couche de sortie qui rend les logits.](schemas/lecture_table.png)

*À regarder : schéma de principe, sans valeurs ni tailles.*

## 202.8 · Embeddings distributionnels : co-occurrences, PPMI, SVD, word2vec ⏩

→ Dans la fiche : [202.8](01_fiche.md#2028--embeddings-distributionnels--co-occurrences-ppmi-svd-word2vec-)

![Le skip-gram avec échantillonnage négatif : le vecteur de « éclaire » est comparé à deux vrais contextes, phare et côte (sigmoïde vers 1), et à trois mots tirés au hasard (sigmoïde vers 0)](figures/skipgram.png)

*À regarder : les deux couleurs de flèches ; le même vecteur de « éclaire » doit avoir un grand score avec ses vrais voisins, un petit avec les mots tirés au hasard.*

## 202.9 · Géométrie des embeddings : cosinus, voisins, analogies, visualisation, biais ⏩

→ Dans la fiche : [202.9](01_fiche.md#2029--géométrie-des-embeddings--cosinus-voisins-analogies-visualisation-biais-)

![Carte PCA d'embeddings PPMI + SVD de Holmes : cinq groupes de mots anglais, nombres, moments, famille, corps et couleurs, presque séparés](figures/carte_embeddings.png)

*À regarder : cinq groupes qui se séparent presque, sans aucun label ; puis « minutes » et « year », rangés près des nombres.*

## 202.10 · Embeddings contextuels et embeddings de phrases ; recherche sémantique ⏩

→ Dans la fiche : [202.10](01_fiche.md#20210--embeddings-contextuels-et-embeddings-de-phrases--recherche-sémantique-)

![Une chaîne : indexer, l'embedding normalisé de chaque document, calculé une fois ; chercher, l'embedding de la requête et son cosinus avec chaque document ; rendre les k documents les plus proches. Au-dessus, un rappel : un embedding contextuel donne à « glace » un vecteur différent selon la phrase, à la vanille ou de salle de bains.](schemas/recherche.png)

*À regarder : schéma de principe ; sur des millions de documents, une base vectorielle trouve des voisins approchés.*

## 202.11 · Classer des textes avec un petit encodeur

→ Dans la fiche : [202.11](01_fiche.md#20211--classer-des-textes-avec-un-petit-encodeur)

![Deux lignes. Figé : chaque phrase devient son embedding, calculé une fois, et une régression logistique apprend les classes. Fine-tuné : le dernier bloc de l'encodeur et une tête apprennent ensemble. Les deux mènent au même test, et la différence se mesure appariée, phrase par phrase, avec un intervalle.](schemas/fige_finetune.png)

*À regarder : schéma de principe ; quel écart attendre est le 🔮 B2.34.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
