"""Schémas des fiches de schémas des bonus B1 et B2.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : la hiérarchie des
filtres du ✋ de la §201.1, le poids d'un fichier de poids (✋ de la §201.2), les comptes de paramètres et les voisins
cosinus (✏️ B1.2, B1.4), les formes d'un ResNet selon la résolution (✏️ B1.1, ✋ de la §201.5), ce qu'un ResNet fait des
images de CIFAR-10 et la courbe d'apprentissage selon la taille du train (🔮 B1.12, B1.20), les prototypes chiffrés du
✋ de la §201.6 ; les octets d'un texte (✏️ B2.1, ✋ de la §202.2), le décodage d'un octet seul (✋ de la §202.4), le
choix des fusions BPE et WordPiece (✏️ B2.3, B2.4, ✋ de la §202.5), la table d'embedding chiffrée (✏️ B2.5, 🧮 B2.9),
la moyenne avec du padding (✋ de la §202.10) et l'écart entre figé et fine-tuné (🔮 B2.34, ✋ de la §202.11).
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, schema

B1, B2 = "b1_transfer", "b2_tokenisation"


# ═══════════════════════════════════════════════════ B1 ═════════════════════════════════════════════════════════

@schema(B1, "ce_qui_bouge", "201.1", "Backbone et tête, et trois façons de réutiliser : ce qu'on laisse bouger",
        "En haut, un classifieur pré-entraîné coupé en deux : le backbone, toutes les couches jusqu'à l'avant-dernière, "
        "qui transforme une image en embedding, et la tête, qui rend les classes. Dessous, trois lignes : extraction de "
        "features, tout le backbone gelé ; fine-tuning partiel, les derniers blocs dégelés ; fine-tuning complet, tout "
        "s'entraîne en partant des poids pré-entraînés.",
        "Gris : gelé ; orange : entraîné. Le choix dépend du nombre d'images étiquetées et de leur ressemblance avec le "
        "pré-entraînement.", 282)
def b1_ce_qui_bouge(d):
    d.text(390, 36, "le backbone", size=10, weight="bold")
    d.text(652, 36, "la tête", size=10, weight="bold")
    rows = (("extraction de features", "gggggo"), ("fine-tuning partiel", "ggggoo"), ("fine-tuning complet", "oooooo"))
    for r, (name, mask) in enumerate(((None, "gggggo"),) + rows):
        y = 52 + r * 52
        if name:
            d.text(180, y + 12, name, size=9.5, ha="right", weight="bold")
        for i, m in enumerate(mask):
            x = 192 + i * 80 + (20 if i == 5 else 0)
            d.rect(x, y, 66 if i < 5 else 80, 24, "orange" if (m == "o" and name) else "gray", radius=4)
            if r == 0:
                d.text(x + (33 if i < 5 else 40), y + 12, "tête" if i == 5 else f"bloc {i + 1}", size=9)
    d.note(266, "Gris : gelé ; orange : entraîné.")


@schema(B1, "sources", "201.2", "Où trouver un modèle pré-entraîné, et la fiche à lire avant de le prendre",
        "En haut, trois sources : torchvision.models, des classifieurs d'images entraînés sur ImageNet-1k ; le Hugging "
        "Face Hub, les modèles de fondation avec leur fiche et leur licence ; timm, des centaines d'architectures de "
        "vision. Dessous, les six réponses qu'on cherche dans une fiche modèle : licence, données d'entraînement, usage "
        "prévu, prétraitement, performances, limites.",
        "Les trois sources et les six questions de la §201.2 ; public ne veut pas dire libre.", 262)
def b1_sources(d):
    d.cards(44, 92, [("blue", "torchvision.models", ["des classifieurs", "entraînés sur ImageNet-1k"]),
                     ("blue", "Hugging Face Hub", ["DINOv2, CLIP, SigLIP 2…", "fiche et licence"]),
                     ("gray", "timm", ["des centaines", "d'architectures"])], gap=14, step=16)
    d.text(WIDTH / 2, 156, "la fiche modèle : six réponses avant de télécharger", size=10, weight="bold")
    for i, s in enumerate(("licence", "données", "usage prévu", "prétraitement", "performances", "limites")):
        d.box(20 + i * 115, 172, 105, 38, s, color="yellow", size=9.5)
    d.note(240, "Un modèle téléchargeable sans compte n'est pas pour autant libre d'usage.")


@schema(B1, "extraction", "201.3", "L'extraction de features : calculer les embeddings une fois, puis classer",
        "Une chaîne : les images passent une seule fois dans le backbone gelé, en mode eval, et l'on garde leurs "
        "embeddings dans un cache. Deux classifieurs simples se branchent dessus : un linear probe, une régression "
        "logistique sur les embeddings, et les k plus proches voisins au sens du cosinus. Une note : la tête est "
        "remplacée par nn.Identity pour récupérer l'embedding.",
        "Schéma de principe, sans dimensions ni comptes de paramètres.", 250)
def b1_extraction(d):
    d.chain(56, [("les images", None, "gray"), ("le backbone gelé", "model.eval()", "gray"),
                 ("les embeddings", "calculés une fois", "orange")], x0=20, x1=520, h=56, gap=30)
    d.box(560, 30, 146, 50, "linear probe", "logistique", color="blue", size=10)
    d.box(560, 100, 146, 50, "k voisins", "au sens du cosinus", color="blue", size=10)
    d.arrow(522, 84, 556, 58, head=7)
    d.arrow(522, 84, 556, 122, head=7)
    d.code(100, 168, ["model.fc = nn.Identity()   # la tête rend son entrée : l'embedding"], w=520, size=9.5)
    d.note(226, "Le backbone ne bouge jamais : chaque image a toujours le même embedding.")


@schema(B1, "adapter", "201.5", "Adapter l'entrée et la sortie d'un modèle pré-entraîné",
        "Quatre cartes. La résolution : ce que le réseau a appris dépend de l'échelle des objets. Les canaux : trois "
        "attendus, on répète un canal gris. La normalisation : la moyenne et l'écart-type du pré-entraînement, pas ceux "
        "de ton dataset. La nouvelle tête : K sorties pour le même nombre d'entrées. Dessous, une règle : créer "
        "l'optimiseur après avoir remplacé la tête.",
        "Ce sont les quatre réglages de la §201.5, sans formes de tenseurs.", 236)
def b1_adapter(d):
    d.cards(44, 118, [("blue", "la résolution", ["le réseau a appris", "une échelle"]),
                      ("blue", "les canaux", ["trois attendus :", "répéter le gris"]),
                      ("blue", "la normalisation", ["les statistiques", "du pré-entraînement"]),
                      ("orange", "la nouvelle tête", ["K sorties,", "mêmes entrées"])], gap=12, step=17)
    d.note(196, "Créer l'optimiseur après avoir remplacé la tête : sinon il met à jour l'ancienne.", weight="bold",
           color="#0b0b0b")


@schema(B1, "prototypes", "201.6", "Le few-shot : un prototype par classe, la moyenne de ses exemples",
        "Un plan d'embeddings. Deux classes, chacune avec quelques exemples étiquetés, le support : des ronds bleus et "
        "des carrés orange. Pour chaque classe, une croix marque son prototype, la moyenne de ses exemples. Une nouvelle "
        "image, une étoile, va dans la classe du prototype le plus proche.",
        "Positions choisies pour l'image ; ajouter une classe, c'est calculer un prototype de plus.", 262)
def b1_prototypes(d):
    d.rect(40, 50, 330, 190, "pale", radius=6)
    blue = [(100, 100), (130, 150), (90, 170)]
    orange = [(270, 90), (310, 130), (290, 170)]
    for x, y in blue:
        d.dot(x, y, color="blue", r=6)
    for x, y in orange:
        d.rect(x - 6, y - 6, 12, 12, "orange", solid=True, radius=1)
    for pts, color in ((blue, "blue"), (orange, "orange")):
        cx = sum(p[0] for p in pts) / 3
        cy = sum(p[1] for p in pts) / 3
        d.line(cx - 9, cy - 9, cx + 9, cy + 9, color=color, lw=2.6)
        d.line(cx - 9, cy + 9, cx + 9, cy - 9, color=color, lw=2.6)
    d.text(150, 200, "★", size=16, color="#0b0b0b")
    d.text(150, 224, "une nouvelle image", size=9, color=MUTED)
    d.lines(540, 80, ["ronds et carrés : le support", "(quelques exemples par classe)", "",
                      "croix : le prototype,", "la moyenne des exemples", "",
                      "étoile : classée avec", "le prototype le plus proche"], step=17, size=10, color="#0b0b0b")


# ═══════════════════════════════════════════════════ B2 ═════════════════════════════════════════════════════════

@schema(B2, "points_octets", "202.2", "Points de code, octets, et un caractère qui en cache deux",
        "En haut, une chaîne : un str, une suite de points de code ; encode en UTF-8 donne un bytes, une suite d'octets ; "
        "decode refait le str. En bas, le caractère ê sous deux formes : NFC, un seul point de code, U+00EA ; NFD, la "
        "lettre e, U+0065, suivie de l'accent combinant U+0302. unicodedata.normalize passe de l'une à l'autre.",
        "Exemple choisi pour l'image (ê), sans compte d'octets : il est dans ✏️ B2.1.", 262)
def b2_points_octets(d):
    d.box(30, 50, 200, 56, "str", "des points de code (len)", color="blue")
    d.box(490, 50, 200, 56, "bytes", "des octets (len)", color="orange")
    d.arrow(234, 70, 486, 70, head=9)
    d.text(360, 60, "encode('utf-8')", size=9.5, **MONO)
    d.arrow(486, 92, 234, 92, head=9)
    d.text(360, 104, "decode('utf-8')", size=9.5, **MONO)
    d.text(WIDTH / 2, 140, "un caractère affiché, un ou deux points de code", size=10, weight="bold")
    d.box(60, 158, 260, 56, "ê en NFC", "U+00EA : un point de code", color="aqua")
    d.box(400, 158, 260, 56, "ê en NFD", "U+0065 + U+0302 (combinant)", color="aqua")
    d.arrow(324, 186, 396, 186, head=7)
    d.arrow(396, 186, 324, 186, head=7)
    d.note(240, "unicodedata.normalize(\"NFC\", s) : la même forme à l'entraînement et à l'usage.")


@schema(B2, "bpe_octets", "202.4", "Le BPE au niveau octet : pré-tokeniser, fusionner, numéroter",
        "Une chaîne : le texte ; le pré-tokenizer le coupe en morceaux, et aucune fusion ne franchit leur frontière ; "
        "chaque morceau devient des octets, donc jamais de token inconnu ; les fusions apprises les regroupent ; des "
        "identifiants sortent. Dessous, les tokens spéciaux : BOS, EOS, PAD, UNK, et CLS, SEP, MASK, jamais découpés.",
        "Schéma de principe, sans fusions chiffrées.", 252)
def b2_bpe_octets(d):
    d.chain(52, [("le texte", None, "gray"), ("pré-tokenizer", "des morceaux", "blue"), ("des octets", "pas d'inconnu", "blue"),
                 ("les fusions", "apprises", "orange"), ("des ids", None, "aqua")], x0=14, x1=706, h=56, gap=22)
    d.text(WIDTH / 2, 132, "aucune fusion ne franchit la frontière de deux morceaux", size=9.5, color=MUTED)
    d.text(WIDTH / 2, 160, "les tokens spéciaux : jamais découpés, hors des fusions", size=10, weight="bold")
    for i, s in enumerate(("BOS", "EOS", "PAD", "UNK", "CLS", "SEP", "MASK")):
        d.box(80 + i * 82, 176, 70, 34, s, color="yellow", size=9.5, mono=True)
    d.note(234, "On décode la liste entière : un octet seul peut ne pas être un caractère.")


@schema(B2, "quatre_methodes", "202.5", "BPE, WordPiece, Unigram et SentencePiece : quatre façons de couper",
        "Quatre cartes. BPE : fusionner la paire la plus fréquente. WordPiece : fusionner la paire dont les morceaux "
        "vont surtout ensemble, et marquer la suite d'un mot par deux dièses. Unigram : partir d'un grand vocabulaire et "
        "l'élaguer. SentencePiece : une bibliothèque qui entraîne BPE ou Unigram sur le texte brut, l'espace compris.",
        "Ce sont les critères de la §202.5, sans le choix de l'exemple du ✋.", 236)
def b2_quatre_methodes(d):
    d.cards(44, 130, [("blue", "BPE", ["fusionner la paire", "la plus fréquente"]),
                      ("blue", "WordPiece", ["la paire la plus", "« soudée » ;", "##suite d'un mot"]),
                      ("orange", "Unigram", ["partir grand,", "puis élaguer"]),
                      ("gray", "SentencePiece", ["une bibliothèque :", "texte brut,", "l'espace compris"])],
            gap=12, step=17)
    d.note(204, "Dans un modèle publié, tokenizer.json contient tout : normaliseur, pré-tokenizer, vocabulaire, fusions.")


@schema(B2, "lecture_table", "202.7", "Un one-hot fois une matrice, c'est lire une ligne de la table",
        "À gauche, un one-hot : un 1 à la position i, des 0 ailleurs. Il multiplie une table E de V lignes et d "
        "colonnes ; le résultat est la ligne i de la table, surlignée. nn.Embedding fait cette lecture sans construire "
        "le one-hot. À droite, les poids liés : la même table sert à l'entrée et, transposée, à la couche de sortie qui "
        "rend les logits.",
        "Schéma de principe, sans valeurs ni tailles.", 262)
def b2_lecture_table(d):
    d.cells(30, 116, ["0", "0", "1", "0", "0"], cw=26, ch=26, strong_at=(2,), size=9.5)
    d.text(95, 156, "one-hot (position i)", size=9, color=MUTED)
    d.text(176, 129, "×", size=14)
    rows = [[""] * 4 for _ in range(5)]
    fills = [[None] * 4 for _ in range(5)]
    fills[2] = ["orange"] * 4
    d.grid(200, 60, rows, c=24, fill="pale", fills=fills)
    d.text(248, 192, "la table E (V × d)", size=9, color=MUTED)
    d.text(318, 129, "=", size=14)
    d.cells(338, 116, [""] * 4, cw=24, ch=26, color="orange")
    d.text(386, 156, "la ligne i", size=9, color=MUTED)
    d.code(30, 214, ["nn.Embedding(V, d)(ids)   # sans one-hot"], w=420, size=9.5)
    d.box(500, 56, 200, 50, "entrée : E", "lire une ligne par token", color="blue", size=10)
    d.box(500, 150, 200, 50, "sortie : Eᵀ", "un logit par token", color="blue", size=10)
    d.arrow(600, 110, 600, 146, head=8)
    d.text(612, 128, "poids liés", size=9.5, weight="bold", ha="left")


@schema(B2, "recherche", "202.10", "La recherche sémantique en trois gestes",
        "Une chaîne : indexer, l'embedding normalisé de chaque document, calculé une fois ; chercher, l'embedding de la "
        "requête et son cosinus avec chaque document ; rendre les k documents les plus proches. Au-dessus, un rappel : un "
        "embedding contextuel donne à « glace » un vecteur différent selon la phrase, à la vanille ou de salle de bains.",
        "Schéma de principe ; sur des millions de documents, une base vectorielle trouve des voisins approchés.", 246)
def b2_recherche(d):
    d.box(60, 40, 270, 50, "« une glace à la vanille »", "un vecteur", color="aqua", size=10)
    d.box(390, 40, 270, 50, "« la glace de la salle de bains »", "un autre vecteur", color="aqua", size=10)
    d.text(WIDTH / 2, 104, "un embedding contextuel : le sens dépend de la phrase", size=9, color=MUTED)
    d.chain(124, [("indexer", "un embedding par document", "blue"), ("chercher", "cosinus avec la requête", "orange"),
                  ("rendre", "les k plus proches", "aqua")], x0=30, x1=690, h=60, gap=40)
    d.note(222, "Les embeddings normalisés : le cosinus devient un simple produit scalaire.")


@schema(B2, "fige_finetune", "202.11", "Classer des textes : encodeur figé ou fine-tuné, sur le même test",
        "Deux lignes. Figé : chaque phrase devient son embedding, calculé une fois, et une régression logistique apprend "
        "les classes. Fine-tuné : le dernier bloc de l'encodeur et une tête apprennent ensemble. Les deux mènent au même "
        "test, et la différence se mesure appariée, phrase par phrase, avec un intervalle.",
        "Schéma de principe ; quel écart attendre est le 🔮 B2.34.", 248)
def b2_fige_finetune(d):
    d.text(20, 60, "figé", size=10, weight="bold", ha="left")
    d.chain(42, [("MiniLM gelé", None, "gray"), ("embeddings", "une fois", "gray"), ("régression", "logistique", "blue")],
            x0=90, x1=470, h=40, gap=24)
    d.text(20, 128, "fine-tuné", size=10, weight="bold", ha="left")
    d.chain(110, [("MiniLM", "dernier bloc", "orange"), ("tête", None, "orange"), ("entraînés", "ensemble", "orange")],
            x0=90, x1=470, h=40, gap=24)
    d.box(520, 66, 186, 64, "le même test", "différence appariée,\navec un intervalle", color="yellow", size=10)
    d.arrow(472, 62, 516, 90, head=7)
    d.arrow(472, 130, 516, 106, head=7)
    d.note(196, "Juger les deux sur les mêmes phrases : un écart se lit avec son intervalle, pas seul.")


# ═══════════════════════════════════════════════════ B4 ═════════════════════════════════════════════════════════
# Écartés : les réglages cachés d'un appel sans argument (✋ de la §204.3), les dix générations à température 0
# (🔮 B4.13), le JSON du ✋ de la §204.4, l'intervalle du ✋ de la §204.5, la place du passage utile (✋ de la §204.7),
# le passage piégé du ✋ de la §204.10, les métriques de recherche chiffrées (✏️ B4.2).

B4, B5 = "b4_llm", "b5_diffusion"


@schema(B4, "generer", "204.3", "Des messages au texte généré : rôles, chat template, generate et arrêt",
        "Une chaîne : une liste de messages avec leurs rôles, system, user et assistant ; apply_chat_template avec "
        "add_generation_prompt, qui écrit le format que le modèle a vu à l'entraînement ; generate, qui répète passe "
        "avant, choix d'un token, ajout. Dessous, trois façons de s'arrêter : le token de fin, max_new_tokens, une chaîne "
        "d'arrêt ; et le streaming, qui affiche au fur et à mesure.",
        "Schéma de principe ; les réglages par défaut viennent de generation_config.json.", 262)
def b4_generer(d):
    d.rect(20, 46, 170, 96, "blue", radius=7)
    d.text(105, 62, "les messages", size=10, weight="bold")
    for i, r in enumerate(("system", "user", "assistant")):
        d.text(105, 86 + i * 17, r, size=9.5, **MONO)
    d.arrow(194, 94, 230, 94, head=8)
    d.box(234, 66, 220, 56, "apply_chat_template", "add_generation_prompt=True", color="yellow", size=10)
    d.arrow(458, 94, 494, 94, head=8)
    d.box(498, 66, 206, 56, "generate()", "passe avant, token, ajout", color="orange", size=10)
    d.text(WIDTH / 2, 166, "s'arrêter", size=10, weight="bold")
    for i, s in enumerate(("le token de fin (EOS)", "max_new_tokens", "une chaîne d'arrêt")):
        d.box(60 + i * 206, 180, 190, 36, s, color="pale", size=9.5)
    d.note(242, "Le streaming affiche les tokens au fur et à mesure : la réponse ne va pas plus vite, elle se lit plus tôt.")


@schema(B4, "anatomie", "204.4", "L'anatomie d'un prompt, de la première ligne à la question",
        "Une pile de cinq blocs, dans l'ordre : le rôle et les règles, dans le message système ; la tâche, précise, avec "
        "ce qu'il faut faire si l'information manque ; le contexte, entre délimiteurs ; des exemples et le format de "
        "sortie ; la question, à la fin. À droite, deux outils : un JSON qu'on vérifie avant de s'en servir, et "
        "l'auto-cohérence, un vote sur plusieurs réponses tirées.",
        "C'est l'ordre de la §204.4 ; un prompt est fragile et se teste comme du code.", 274)
def b4_anatomie(d):
    parts = (("le rôle et les règles", "message système", "blue"), ("la tâche", "et quoi faire s'il manque une info", "blue"),
             ("le contexte", "<texte> … </texte>", "gray"), ("exemples et format", "few-shot, JSON", "yellow"),
             ("la question", "à la fin", "orange"))
    for i, (t, s, c) in enumerate(parts):
        d.box(40, 44 + i * 42, 340, 36, f"{t} : {s}", color=c, size=9.5)
    d.box(440, 56, 260, 64, "une sortie structurée", "demander un JSON, puis le vérifier", color="aqua", size=10)
    d.box(440, 140, 260, 64, "l'auto-cohérence", "plusieurs réponses, un vote", color="aqua", size=10)
    d.note(264, "Une petite différence de forme peut changer beaucoup le score : on versionne et on teste un prompt.")


@schema(B4, "evaluer", "204.5", "Évaluer un LLM : un jeu de test, des métriques, deux pièges",
        "Une chaîne : un jeu de test, des questions représentatives avec leur réponse de référence ; des métriques, "
        "l'exact match après normalisation, le F1 de tokens, ou un juge LLM pour les réponses ouvertes ; un score avec "
        "son intervalle. Dessous, deux pièges : la contamination, quand le test est dans les données d'entraînement, et "
        "la variance, selon la graine, le prompt ou les versions.",
        "Schéma de principe ; l'intervalle d'un petit jeu de test se calcule dans le ✋ de la section.", 250)
def b4_evaluer(d):
    d.chain(46, [("le jeu de test", "questions et références", "blue"),
                 ("des métriques", "exact match, F1, juge LLM", "yellow"),
                 ("un score", "avec son intervalle", "aqua")], x0=30, x1=690, h=60, gap=40)
    d.cards(130, 96, [("red", "la contamination", ["le test était dans", "les données d'entraînement"]),
                      ("red", "la variance", ["graine, prompt, versions :", "on répète, on moyenne"])],
            x0=80, x1=640, gap=30, step=16)


@schema(B4, "rag", "204.7", "Le RAG en quatre étapes, et où il échoue",
        "Une chaîne : indexer une fois, découper et ranger chaque passage avec BM25 et les embeddings ; récupérer à chaque "
        "question les k meilleurs passages ; augmenter le prompt avec eux ; générer une réponse qui cite ses sources. "
        "Dessous, le diagnostic : regarder d'abord la recherche, avec le recall@k, puis la réponse.",
        "Ce sont les étapes de la §204.7 ; le placement des passages dans le contexte est le ✋ de la section.", 252)
def b4_rag(d):
    d.chain(48, [("indexer", "une fois : découper", "gray"), ("récupérer", "les k meilleurs", "blue"),
                 ("augmenter", "le prompt", "yellow"), ("générer", "et citer", "orange")], x0=14, x1=706, h=58, gap=24)
    d.text(WIDTH / 2, 136, "une mauvaise réponse ? deux endroits où regarder, dans cet ordre", size=10, weight="bold")
    d.box(80, 152, 260, 54, "1. la recherche", "le bon passage est-il dans le top-k ?", color="blue", size=10)
    d.box(380, 152, 260, 54, "2. la réponse", "le passage est là, la réponse fausse", color="orange", size=10)
    d.arrow(342, 179, 376, 179, head=8)
    d.note(232, "Pour ajouter des connaissances, le RAG passe avant le fine-tuning : les documents se mettent à jour.")


@schema(B4, "trois_approches", "204.9", "Classer des textes : trois approches, sur les mêmes données",
        "Trois cartes. Une baseline classique, TF-IDF et régression logistique, quelques secondes sur CPU et des "
        "coefficients lisibles. Un encodeur fine-tuné, MiniLM avec une tête de classification. Un LLM en zéro-shot, sans "
        "exemple d'entraînement, avec une réponse à analyser et sa latence. Dessous : les trois se comparent sur les "
        "mêmes données.",
        "Les trois approches de la §204.9 ; sur 20 Newsgroups, retirer les en-têtes qui trahissent la classe.", 232)
def b4_trois_approches(d):
    d.cards(44, 126, [("gray", "baseline", ["TF-IDF + logistique", "quelques secondes,", "coefficients lisibles"]),
                      ("blue", "encodeur fine-tuné", ["MiniLM + une tête", "formulations variées", "rapide"]),
                      ("orange", "LLM en zéro-shot", ["aucun exemple", "une réponse à analyser", "plus lent"])],
            gap=14, step=17)
    d.note(204, "Les trois sur les mêmes données, le même test et la même métrique.")


@schema(B4, "responsable", "204.10", "Usage responsable d'un LLM : six questions à se poser",
        "Six cartes. Les hallucinations : un LLM produit la suite plausible, pas la vraie. L'injection de prompt : "
        "consignes et données sont le même texte. Les données personnelles : le RGPD et la minimisation. Les licences : "
        "celle du modèle, celle des données. Les coûts : au token, ou en matériel. L'AI Act : des obligations selon "
        "l'usage.",
        "Les six rubriques de la §204.10 ; contre l'injection, il faut plusieurs parades à la fois.", 250)
def b4_responsable(d):
    items = (("red", "hallucinations", ["plausible n'est", "pas vrai"]), ("red", "injection", ["consignes et", "données mêlées"]),
             ("yellow", "données", ["RGPD,", "minimisation"]))
    d.cards(44, 86, list(items), gap=14, step=16)
    d.cards(142, 86, [("yellow", "licences", ["du modèle,", "des données"]), ("gray", "coûts", ["au token, ou", "en matériel"]),
                      ("blue", "AI Act", ["des obligations", "selon l'usage"])], gap=14, step=16)


# ═══════════════════════════════════════════════════ B5 ═════════════════════════════════════════════════════════
# Écartés : le posterior et l'image retrouvée du ✋ de la §205.3 (∂ B5.7), le pas DDIM chiffré et le temps gagné
# (✏️ B5.5, ✋ de la §205.6, 🧮 B5.8), le rapport du ✋ de la §205.8, la ligne droite du ✋ de la §205.9.


@schema(B5, "entrainer", "205.3", "Entraîner un modèle de diffusion : bruiter une image, prédire le bruit",
        "Une chaîne : une image propre x0 du dataset ; un pas t tiré au hasard et un bruit epsilon gaussien ; l'image "
        "bruitée x_t, mélange de x0 et du bruit selon le planning ; le réseau reçoit x_t et t et prédit le bruit ; la "
        "loss est l'erreur quadratique entre le vrai bruit et le bruit prédit. Une note : pour générer, on garde une "
        "moyenne exponentielle des poids.",
        "C'est l'algorithme d'entraînement de Ho et coll., sans valeurs.", 256)
def b5_entrainer(d):
    d.box(20, 50, 110, 56, "x0", "une image propre", color="gray", size=11)
    d.box(20, 126, 110, 56, "t, ε", "un pas, un bruit", color="yellow", size=11)
    d.arrow(134, 78, 170, 104, head=7)
    d.arrow(134, 154, 170, 120, head=7)
    d.box(174, 84, 200, 56, "x_t = √ᾱ_t · x0 + √(1−ᾱ_t) · ε", None, color="blue", size=9.5)
    d.arrow(378, 112, 410, 112, head=8)
    d.box(414, 84, 130, 56, "le réseau", "prédit ε", color="orange")
    d.arrow(548, 112, 580, 112, head=8)
    d.box(584, 84, 120, 56, "MSE", "vrai ε, ε prédit", color="red")
    d.note(222, "Ni adversaire ni terme KL à doser ; pour générer, une moyenne exponentielle des poids (EMA).")


@schema(B5, "ddim_sauts", "205.6", "DDIM remonte la chaîne par grands sauts, sans tirage",
        "Deux frises du bruit vers l'image. En haut, DDPM fait un pas par indice de la chaîne, avec un tirage à chaque pas. "
        "En bas, DDIM estime l'image propre puis saute vers un indice bien plus bas, en quelques grands sauts, sans "
        "tirage : à partir du même bruit, on obtient toujours la même image.",
        "Schéma de principe, sans nombre de pas ni temps : ils se calculent dans le ✋ et 🧮 B5.8.", 250)
def b5_ddim(d):
    for row, (name, step, color) in enumerate((("DDPM : un pas par indice, un tirage chacun", 1, "gray"),
                                               ("DDIM : estimer x̂0, puis sauter loin, sans tirage", 6, "orange"))):
        y = 76 + row * 104
        d.text(20, y - (26 if row == 0 else 50), name, size=10, weight="bold", ha="left")
        d.line(60, y, 660, y, color="#b8b6b0", lw=1.5)
        d.text(44, y, "x_T", size=9.5, ha="right", **MONO)
        d.text(676, y, "x0", size=9.5, ha="left", **MONO)
        n = 24
        for k in range(n + 1):
            d.dot(60 + k * 25, y, color="gray", r=2.5)
        for k in range(0, n, step):
            x1, x2 = 60 + k * 25, 60 + min(k + step, n) * 25
            d.arrow(x1 + 2, y - 4, x2 - 2, y - 4, color=color, head=6, rad=-0.3 if step > 1 else -0.6)
    d.note(234, "Du bruit (x_T) à l'image (x0) : DDIM avec η = 0 est déterministe.")


@schema(B5, "evaluer_gen", "205.8", "Évaluer un générateur : distance, fidélité et diversité, mémorisation",
        "Trois cartes. La distance de Fréchet : les features d'images réelles et générées, comparées par leurs moyennes "
        "et leurs covariances. Fidélité et diversité : la precision et le recall génératifs les séparent. La "
        "mémorisation : comparer chaque échantillon à son plus proche voisin dans le dataset d'entraînement, et à la "
        "distance de ce voisin aux siens.",
        "Ce sont les trois mesures de la §205.8 ; le seuil de copie se calcule dans le ✋ de la section.", 232)
def b5_evaluer(d):
    d.cards(44, 132, [("blue", "distance de Fréchet", ["features réelles", "et générées : moyennes", "et covariances"]),
                      ("aqua", "fidélité, diversité", ["precision et recall", "génératifs"]),
                      ("red", "mémorisation", ["le plus proche voisin", "dans le train : proche,", "ou anormalement ?"])],
            gap=14, step=17)
    d.note(206, "Un seul nombre mélange plusieurs qualités : regarder aussi les images.")


@schema(B5, "texte_image", "205.9", "Un générateur texte vers image moderne, pièce par pièce",
        "Une chaîne : un texte passe dans un encodeur de texte ; un transformer de diffusion, entraîné par flow matching, "
        "débruite un latent sous la guidance sans classifieur ; le décodeur de l'autoencodeur rend l'image. Dessous, deux "
        "façons de signaler une image générée : des métadonnées de provenance C2PA, qu'une capture d'écran efface, et un "
        "filigrane invisible dans les pixels, plus robuste.",
        "Les pièces de la §205.9 ; le DDPM du chapitre contient chaque idée, en petit.", 256)
def b5_texte_image(d):
    d.chain(46, [("un texte", None, "gray"), ("encodeur", "de texte", "blue"),
                 ("diffusion", "un transformer", "orange"), ("décodeur", "de l'autoencodeur", "violet"),
                 ("l'image", None, "gray")], x0=14, x1=706, h=58, gap=18)
    d.text(WIDTH / 2, 132, "signaler une image générée", size=10, weight="bold")
    d.box(90, 148, 250, 54, "métadonnées C2PA", "signées ; une capture les efface", color="yellow", size=10)
    d.box(380, 148, 250, 54, "un filigrane invisible", "dans les pixels, plus robuste", color="yellow", size=10)
    d.note(236, "Avec un axe de temps en plus, la même recette produit de la vidéo.")
