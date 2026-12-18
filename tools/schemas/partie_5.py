"""Schémas des fiches de schémas de la partie V : ch. 21 à 24.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : le détecteur de
jaune (✏️ 21.1, 🔮 21.13), les formes de sortie d'une convolution 1D ou 1 × 1 (🔮 21.20, ✋ de la §21.6 : la taille de
sortie n'est pas dessinée), le gradient chiffré du ✋ de la §21.7, les formes et les paramètres du convnet de MNIST et
de VGG16 (✏️ 21.4, 🧮 21.8 : le schéma n'a que les noms des couches), la cellule RNN déroulée de ✏️ 22.2, les nombres
de mises à jour (✏️ 23.5, ✋ de la §24.2), les trois bugs d'inférence de 🐛 23.17, les observations du 🔬 24.11.
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, schema

C21, C22, C23, C24 = "ch21_cnn", "ch22_rnn", "ch23_pytorch_1", "ch24_pytorch_2"


# ═══════════════════════════════════════════════════ Ch. 21 ══════════════════════════════════════════════════════

@schema(C21, "voisins", "21.1", "Une image tient à ses pixels voisins : la convolution en profite",
        "Deux panneaux. À gauche, une couche dense : chaque neurone regarde tous les pixels, sans savoir lesquels sont "
        "voisins, avec un poids différent pour chacun. À droite, une couche de convolution : un petit carré de poids "
        "regarde des pixels voisins, et le même carré glisse sur toute l'image.",
        "Schéma de principe : la forme que dessinent des pixels voisins compte plus que chaque pixel seul.", 260)
def c21_voisins(d):
    for i, (title, sub, color) in enumerate((("couche dense", "chaque neurone voit tous les pixels", "gray"),
                                             ("convolution", "un petit carré, partout le même", "blue"))):
        x0 = 30 + i * 350
        d.text(x0 + 150, 48, title, size=10.5, weight="bold")
        d.text(x0 + 150, 64, sub, size=9, color=MUTED)
        fills = [[None] * 6 for _ in range(6)]
        if i == 1:
            for r in range(1, 4):
                for c in range(2, 5):
                    fills[r][c] = "orange"
        d.grid(x0 + 20, 80, [[""] * 6 for _ in range(6)], c=22, fill="pale", fills=fills)
        if i == 0:
            d.circle(x0 + 250, 146, 18, "gray")
            for r in range(6):
                d.line(x0 + 20 + 22 * 5 + 11, 80 + r * 22 + 11, x0 + 232, 146, color="#b8b6b0", lw=0.8)
            d.text(x0 + 250, 178, "un neurone", size=9, color=MUTED)
        else:
            d.circle(x0 + 250, 146, 18, "orange")
            d.line(x0 + 20 + 22 * 5, 80 + 2 * 22 + 11, x0 + 232, 146, color="orange", lw=1.2)
            d.text(x0 + 250, 178, "le noyau 3 × 3", size=9, color=MUTED)
            d.arrow(x0 + 40, 226, x0 + 140, 226, color="orange", head=8)
            d.text(x0 + 90, 240, "il glisse partout", size=9, color=MUTED)


@schema(C21, "canaux", "21.2", "Canaux d'un tenseur, couches d'un réseau : les deux sens de « profondeur »",
        "À gauche, un mini-batch d'images en couleur dessiné comme une pile de trois plans, rouge, vert et bleu : ce sont "
        "les canaux, de forme N, C, H, W en PyTorch. À droite, un réseau dessiné comme une suite de couches : sa "
        "profondeur est son nombre de couches. Le workbook dit canaux pour le premier sens.",
        "Schéma de principe : le même mot « profondeur » désigne deux choses à séparer.", 256)
def c21_canaux(d):
    d.text(170, 48, "la profondeur d'un tenseur : ses canaux", size=10, weight="bold")
    for k, c in enumerate(("blue", "aqua", "orange")):
        d.rect(90 + k * 18, 66 + k * 14, 120, 92, c, radius=3, z=2 + k)
    d.text(200, 206, "(N, C, H, W)", size=10.5, **MONO)
    d.text(200, 224, "exemples, canaux, hauteur, largeur", size=9, color=MUTED)
    d.line(360, 44, 360, 240, color="#e0dfdb")
    d.text(540, 48, "la profondeur d'un réseau : ses couches", size=10, weight="bold")
    for k in range(5):
        d.rect(400 + k * 60, 90, 44, 90, "gray" if k in (0, 4) else "blue", radius=4)
        if k < 4:
            d.arrow(446 + k * 60, 135, 458 + k * 60, 135, head=6)
    d.text(540, 206, "5 couches : un réseau plus ou moins profond", size=9, color=MUTED)


@schema(C21, "conv1d", "21.5", "Une convolution 1D glisse le long d'une seule dimension",
        "Une suite de mots, chacun représenté par une ligne de nombres, son embedding. Un filtre couvre trois mots "
        "consécutifs sur toute la largeur de leurs embeddings, et glisse vers le bas, mot après mot. À chaque position, "
        "il calcule une seule somme pondérée.",
        "Schéma de principe, avec un filtre de trois mots choisi pour l'image ; les formes se calculent en 🔮 21.20.", 262)
def c21_conv1d(d):
    words = ["le", "chat", "dort", "sur", "le", "tapis"]
    for i, w in enumerate(words):
        y = 52 + i * 30
        d.text(150, y + 12, w, size=10, ha="right")
        for k in range(6):
            d.rect(164 + k * 26, y, 24, 24, "pale", radius=2)
    d.rect(158, 82, 168, 94, "none", edge="orange", lw=2.2, radius=4)
    d.arrow(346, 100, 346, 160, color="orange", head=9)
    d.text(358, 122, "le filtre glisse,", size=9.5, ha="left")
    d.text(358, 138, "mot après mot", size=9.5, ha="left")
    d.box(470, 70, 236, 62, "un filtre de trois mots", "toute la largeur de l'embedding", color="orange")
    d.box(470, 150, 236, 48, "une somme par position", color="aqua")
    d.text(242, 244, "chaque mot : son embedding", size=9, color=MUTED)


@schema(C21, "un_par_un", "21.6", "Une convolution 1 × 1 regarde un pixel, mais tous ses canaux",
        "Un pixel pris dans une pile de canaux : la colonne de ses C_in valeurs. Chaque filtre 1 × 1 en fait une somme "
        "pondérée ; avec C_out filtres, le pixel reçoit C_out nouvelles valeurs. C'est une couche dense appliquée à "
        "chaque pixel, avec les mêmes poids partout.",
        "Schéma de principe, sans tailles : le compte des paramètres et la forme de sortie sont dans le ✋ de la §21.6.",
        252)
def c21_un_par_un(d):
    for k in range(6):
        d.rect(60 + k * 12, 64 + k * 12, 120, 100, "blue", radius=3, z=2 + k)
    d.rect(60 + 5 * 12 + 50, 64 + 5 * 12 + 40, 14, 14, "orange", z=20)
    d.text(150, 236, "C_in canaux", size=9.5, color=MUTED)
    d.arrow(246, 136, 290, 136, head=9)
    d.text(268, 122, "un pixel", size=9, color=MUTED)
    d.cells(296, 70, [""] * 6, cw=22, ch=22, color="orange")
    d.text(362, 106, "ses C_in valeurs", size=9, color=MUTED)
    d.arrow(362, 120, 362, 150, head=8)
    d.box(286, 154, 152, 50, "C_out filtres", "une somme chacun", color="yellow", size=9.5)
    d.arrow(432, 179, 476, 179, head=8)
    d.box(480, 154, 220, 50, "C_out valeurs", "pour ce même pixel", color="aqua")
    d.text(590, 228, "une couche dense pixel par pixel,", size=9.5, color=MUTED)
    d.text(590, 243, "avec les mêmes poids partout", size=9.5, color=MUTED)


@schema(C21, "couche_conv", "21.7", "Décrire une couche de convolution, et initialiser ses filtres",
        "À gauche, les réglages d'une couche de convolution et la ligne PyTorch qui les reçoit : nombre de filtres, "
        "taille du noyau, stride, padding, puis nn.Conv2d avec in_channels, out_channels, kernel_size, stride et "
        "padding. À droite, deux cartes : des filtres tous identiques au départ resteraient identiques ; on les "
        "initialise donc au hasard, et PyTorch le fait par défaut.",
        "Ce sont les réglages de la §21.7 et sa §21.7.1 ; la rétropropagation d'une convolution suit dans la fiche.", 248)
def c21_couche(d):
    d.box(20, 50, 320, 92, "les réglages", "nombre de filtres, taille du noyau,\nstride, padding, activation",
          color="blue")
    d.code(20, 156, ["nn.Conv2d(in_channels, out_channels,", "          kernel_size, stride, padding)"], w=320,
           step=17, size=9.5)
    d.cards(50, 150, [("red", "des filtres identiques", ["restent identiques :", "ils n'apportent", "rien de plus"]),
                      ("aqua", "une initialisation", ["au hasard, qui", "les différencie ;", "PyTorch le fait seul"])],
            x0=370, x1=700, gap=14, step=16)


@schema(C21, "mnist_cnn", "21.9", "Le petit convnet de MNIST, couche après couche",
        "Une chaîne de couches : l'entrée, deux convolutions suivies d'une ReLU, un max pooling, un dropout, "
        "l'aplatissement, une couche dense avec ReLU, un dropout, la couche dense de sortie. Deux accolades : les "
        "convolutions font l'essentiel du travail ; la fin, aplatissement et couches denses, est celle de presque tous "
        "les classifieurs.",
        "Ce sont les couches du tableau de la §21.9, sans leurs formes : les exercices les calculent.", 236)
def c21_mnist(d):
    layers = [("entrée", None, "gray"), ("conv", "+ ReLU", "blue"), ("conv", "+ ReLU", "blue"), ("max", "pooling", "blue"),
              ("dropout", None, "pale"), ("aplatir", None, "orange"), ("dense", "+ ReLU", "orange"),
              ("dropout", None, "pale"), ("dense", None, "orange")]
    w, gap = 72, 6
    for i, (name, sub, color) in enumerate(layers):
        x = 14 + i * (w + gap)
        d.box(x, 80, w, 56, name, sub, color=color, size=9.5)
    d.line(14 + w + gap, 150, 14 + 5 * (w + gap) - gap, 150, color="blue", lw=2)
    d.text(14 + 3 * (w + gap), 166, "extraire des motifs", size=9.5, weight="bold")
    d.line(14 + 5 * (w + gap), 150, 14 + 9 * (w + gap) - gap, 150, color="orange", lw=2)
    d.text(14 + 7 * (w + gap), 166, "classer", size=9.5, weight="bold")
    d.note(210, "La fin, aplatissement puis couches denses, est celle de presque tous les classifieurs d'images.")


# ═══════════════════════════════════════════════════ Ch. 22 ══════════════════════════════════════════════════════

@schema(C22, "sequences", "22.1", "Un élément seul ne suffit pas : il faut lire la séquence",
        "Une phrase : Marie a fini son rapport ; elle l'envoie. Une flèche relie le pronom elle au prénom Marie, nommé "
        "plus tôt. Dessous, quatre cartes de séquences lues une valeur à la fois : la consommation d'électricité, les "
        "vibrations d'une machine, le bruit d'un micro, le mot suivant proposé par un clavier.",
        "Phrase choisie pour l'image ; les quatre séquences sont celles de l'encadré « En entreprise » de la §22.1.", 246)
def c22_sequences(d):
    words = ["Marie", "a", "fini", "son", "rapport", ";", "elle", "l'envoie"]
    x = 90
    pos = {}
    for w in words:
        width = len(w) * 9 + 18
        d.box(x, 52, width, 30, w, color="orange" if w in ("Marie", "elle") else "pale", size=10)
        pos[w] = x + width / 2
        x += width + 8
    d.path([(pos["elle"], 86), (pos["elle"], 104), (pos["Marie"], 104), (pos["Marie"], 86)], color="orange", head=8)
    d.text((pos["elle"] + pos["Marie"]) / 2, 116, "« elle » renvoie à un nom lu plus tôt", size=9, color=MUTED)
    d.cards(140, 70, [("blue", "électricité", ["la prochaine", "demi-heure"]), ("blue", "vibrations", ["une machine", "qui dérive"]),
                      ("blue", "un micro", ["le bruit du", "clavier"]), ("blue", "un clavier", ["le mot", "suivant"])],
            gap=12, step=15)


@schema(C22, "etat", "22.3", "L'état : un carnet que la même règle relit et réécrit à chaque entrée",
        "Une chaîne de trois cellules identiques, dépliées dans le temps. Chaque cellule reçoit une entrée x_t et l'état "
        "précédent h_t moins 1, et écrit le nouvel état h_t, qui passe à la cellule suivante. Une note : la même règle, "
        "avec les mêmes poids, sert à chaque pas ; la même entrée n'a pas le même effet si le carnet a changé.",
        "C'est l'image du comptable de la §22.3, sans ses montants.", 262)
def c22_etat(d):
    for t in range(3):
        x = 110 + t * 200
        d.box(x, 90, 120, 60, "la même cellule", "mêmes poids", color="orange")
        d.arrow(x + 60, 196, x + 60, 154, head=8)
        d.text(x + 60, 210, f"x_{t + 1}", size=10.5, **MONO)
        if t < 2:
            d.arrow(x + 124, 120, x + 196, 120, head=9)
            d.text(x + 160, 108, f"h_{t + 1}", size=10, **MONO)
    d.arrow(40, 120, 106, 120, head=9)
    d.text(70, 108, "h_0", size=10, **MONO)
    d.arrow(634, 120, 700, 120, head=9)
    d.text(668, 108, "h_3", size=10, **MONO)
    d.text(WIDTH / 2, 64, "h_t = f(x_t, h_t−1) : la même règle à chaque pas", size=10, weight="bold")
    d.note(246, "La même facture n'a pas le même effet un autre jour : le carnet a changé entre-temps.")


@schema(C22, "familles", "22.11", "Trois familles se partagent les séquences depuis 2017",
        "Trois cartes. Les Transformers : chaque position regarde toutes les autres par l'attention ; le coût grandit "
        "comme le carré de la longueur. Les modèles à espace d'états, de S4 à Mamba : une récurrence linéaire, calculée "
        "en parallèle pour s'entraîner, pas à pas avec une mémoire fixe pour générer ; un coût linéaire. Les RNN "
        "modernisés, comme xLSTM, minLSTM ou minGRU, eux aussi calculés par un balayage parallèle.",
        "Ce sont les trois familles de la §22.11 ; le bonus B3 construit un Transformer.", 232)
def c22_familles(d):
    d.cards(46, 140, [("blue", "Transformers", ["l'attention : chaque", "position voit les autres", "coût : carré de la", "longueur"]),
                      ("orange", "espace d'états", ["S4, Mamba : récurrence", "linéaire, parallèle à", "l'entraînement ;", "coût linéaire"]),
                      ("aqua", "RNN modernisés", ["xLSTM, minLSTM,", "minGRU : balayage", "parallèle"])], gap=14, step=17)
    d.note(212, "Le vocabulaire des RNN (état, portes, rétropropagation dans le temps) reste celui de toute la suite.")


# ═══════════════════════════════════════════════════ Ch. 23 ══════════════════════════════════════════════════════

@schema(C23, "assemblage", "23.1", "Il manque l'assemblage, et la lecture des avertissements",
        "En haut, les pièces déjà écrites dans mylearn : couche dense, rétropropagation, Adam, dropout, convolution, "
        "LSTM. Une flèche mène à ce qui manque : l'assemblage, des données brutes à un modèle sauvegardé. Dessous, deux "
        "cartes : un avertissement, le code tourne encore mais une bibliothèque prévient d'un changement ; une erreur, "
        "le code s'arrête.",
        "Schéma de principe ; « montre-moi comment tu entraînes un modèle » est la question d'entretien la plus fréquente.",
        250)
def c23_assemblage(d):
    pieces = ["dense", "rétropropag.", "Adam", "dropout", "convolution", "LSTM"]
    for i, p in enumerate(pieces):
        d.box(20 + i * 98, 48, 90, 34, p, color="gray", size=9.5)
    d.arrow(WIDTH / 2, 86, WIDTH / 2, 110, head=9)
    d.box(150, 112, 420, 44, "l'assemblage", "des données brutes au modèle sauvegardé", color="orange")
    d.cards(172, 64, [("yellow", "un avertissement", ["le code tourne ; un changement s'annonce"]),
                      ("red", "une erreur", ["le code s'arrête"])], x0=60, x1=660, gap=30, step=15)


@schema(C23, "erreurs", "23.2", "Les erreurs de débutant en PyTorch : forme, type ou device",
        "Trois cartes avec un exemple de message. Forme : mat1 and mat2 shapes cannot be multiplied, la couche n'attend "
        "pas cette taille. Type : expected scalar type Float but found Double, il faut convertir. Device : expected all "
        "tensors to be on the same device, le modèle et les données ne sont pas au même endroit. Dessous, la méthode : "
        "une ligne à la fois, et afficher les formes.",
        "Les trois familles sont celles de la §23.2.2 ; le message nomme presque toujours la cause.", 246)
def c23_erreurs(d):
    d.cards(46, 136, [("orange", "forme", ["« shapes cannot", "be multiplied »", "", "la couche n'attend", "pas cette taille"]),
                      ("orange", "type", ["« expected Float,", "found Double »", "", "convertir le tenseur"]),
                      ("orange", "device", ["« same device »", "", "modèle et données", "au même endroit"])],
            gap=16, step=16)
    d.note(214, "La méthode : développer une ligne à la fois, afficher x.shape, x.dtype, x.device.")


@schema(C23, "hello_world", "23.4", "Les « hello world » du machine learning",
        "Trois cartes. Iris : 150 fleurs de 3 espèces, 4 mesures par fleur. MNIST : 70 000 chiffres manuscrits de 28 sur "
        "28 pixels, 60 000 pour l'entraînement et 10 000 pour le test. Fashion-MNIST : le même format, avec des "
        "vêtements, plus difficile, devenu le nouveau hello world. Dessous : connus, propres, petits, faciles à "
        "visualiser, avec des résultats publiés pour se comparer.",
        "Les nombres sont ceux de la §23.4.1.", 222)
def c23_hello(d):
    d.cards(46, 116, [("gray", "Iris", ["150 fleurs, 3 espèces,", "4 mesures"]),
                      ("gray", "MNIST", ["70 000 chiffres, 28 × 28", "60 000 train, 10 000 test"]),
                      ("blue", "Fashion-MNIST", ["le même format,", "des vêtements :", "le hello world de 2026"])],
            gap=16, step=17)
    d.note(196, "Connus, propres, petits, faciles à visualiser, avec des résultats publiés pour se comparer.")


@schema(C23, "predire", "23.8", "Prédire une image nouvelle : la même préparation, puis l'argmax",
        "Une chaîne : une image nouvelle, une photo par exemple ; la même préparation qu'à l'entraînement ; le modèle ; "
        "dix logits ; l'argmax donne la classe. Une branche à part : la softmax ne sert qu'à lire des probabilités, "
        "elle ne change pas la classe choisie. Au-dessus, la ligne affichée à chaque epoch : durée, loss et accuracy "
        "du train, puis de la validation.",
        "Schéma de principe de la §23.8 ; la validation n'est jamais le test.", 250)
def c23_predire(d):
    d.code(110, 44, ["epoch · durée · loss · accuracy · val_loss · val_accuracy"], w=500, size=9.5)
    d.text(WIDTH / 2, 86, "une ligne par epoch : le train, puis la validation", size=9, color=MUTED)
    d.chain(110, [("une image", "nouvelle", "gray"), ("préparer", "comme au train", "yellow"),
                  ("le modèle", None, "orange"), ("des logits", "un score par classe", "blue"),
                  ("argmax", "la classe", "aqua")], x0=14, x1=706, h=56, gap=18)
    d.box(456, 190, 250, 40, "softmax : lire des probabilités", "la classe ne change pas", color="pale")
    d.arrow(531, 168, 560, 188, head=7)


@schema(C23, "reproductible", "23.11", "Refaire un entraînement à l'identique : fixer chaque source de hasard",
        "Trois sources de hasard, l'initialisation des poids, l'ordre des mini-batches et le dropout, sont fixées par "
        "des graines. Une flèche mène à un entraînement refait à l'identique sur la même machine. En dessous, une limite : "
        "deux machines ou un GPU peuvent différer un peu, parce que l'ordre des additions et les arrondis changent.",
        "Schéma de principe ; la fiche donne les appels qui fixent chaque graine.", 236)
def c23_reproductible(d):
    for i, s in enumerate(("l'initialisation des poids", "l'ordre des mini-batches", "le dropout")):
        d.box(20, 48 + i * 46, 240, 36, s, color="blue", size=9.5)
        d.arrow(264, 66 + i * 46, 314, 112, head=7)
    d.box(318, 86, 150, 52, "des graines", "fixées", color="yellow")
    d.arrow(472, 112, 506, 112, head=8)
    d.box(510, 86, 196, 52, "le même résultat", "sur la même machine", color="aqua")
    d.note(206, "Ailleurs (autre machine, GPU), de petits écarts restent : l'ordre des additions et les arrondis changent.")


# ═══════════════════════════════════════════════════ Ch. 24 ══════════════════════════════════════════════════════

@schema(C24, "plan", "24.1", "Du MLP du ch. 23 aux CNN et RNN, en PyTorch",
        "Une chaîne de trois étapes : le MLP du chapitre 23, à améliorer ; les CNN du chapitre 21, construits avec la "
        "bibliothèque ; les RNN du chapitre 22, construits de même. Dessous, les outils de la fin du chapitre : "
        "précision mixte et compilation.",
        "C'est le plan du chapitre, en raccourci.", 210)
def c24_plan(d):
    d.chain(52, [("améliorer le MLP", "du ch. 23", "blue"), ("construire des CNN", "ceux du ch. 21", "orange"),
                 ("construire des RNN", "ceux du ch. 22", "aqua")], x0=30, x1=690, h=60, gap=46)
    d.box(190, 140, 340, 40, "et pour aller plus vite : précision mixte, compilation", color="pale", size=9.5)


@schema(C24, "ameliorer", "24.2", "Améliorer un modèle : un objectif et un seul changement à la fois",
        "Une boucle de quatre boîtes : choisir un objectif, par exemple réduire l'overfitting ; changer un seul "
        "hyperparamètre ; mesurer sur la validation ; noter le run dans un journal. Une flèche de retour mène à "
        "l'objectif suivant. Dessous, le but : un réglage assez bon et le plus petit réseau qui suffit, pas le meilleur "
        "réglage possible.",
        "Schéma de principe de la §24.2 ; les effets mesurés de chaque réglage sont à observer dans le notebook.", 236)
def c24_ameliorer(d):
    d.chain(56, [("un objectif", "réduire l'overfitting…", "yellow"), ("un seul changement", "un hyperparamètre", "orange"),
                 ("mesurer", "sur la validation", "blue"), ("noter le run", "un journal", "aqua")], x0=20, x1=700, h=60,
            gap=30)
    d.path([(615, 120), (615, 144), (105, 144), (105, 122)], head=8)
    d.text(360, 156, "objectif suivant", size=9, color=MUTED)
    d.box(120, 180, 480, 40, "le but : un réglage assez bon, et le plus petit réseau qui suffit", color="pale", size=9.5)


@schema(C24, "accelerer", "24.7", "Précision mixte et compilation : mesurer avant de garder",
        "Deux cartes. La précision mixte : des calculs en 16 bits là où c'est sans danger, en float16 ou bfloat16, le "
        "reste en 32 bits. La compilation : torch.compile fusionne les opérations, la première passe est lente. Dessous, "
        "comment mesurer honnêtement : chauffer d'abord, mesurer plusieurs pas, garder la médiane, synchroniser le GPU.",
        "Les deux outils ne font gagner que sur certains matériels : c'est la mesure qui décide.", 240)
def c24_accelerer(d):
    d.cards(46, 92, [("blue", "précision mixte", ["16 bits là où c'est", "sans danger, 32 ailleurs"]),
                     ("orange", "torch.compile", ["fusionne les opérations ;", "première passe lente"])],
            x0=40, x1=680, gap=40, step=16)
    d.chain(160, [("chauffer", "pas non comptés", "gray"), ("plusieurs pas", None, "gray"),
                  ("la médiane", None, "gray"), ("synchroniser", "le GPU", "gray")], x0=40, x1=680, h=50, gap=24)
