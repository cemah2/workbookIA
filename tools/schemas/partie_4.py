"""Schémas des fiches de schémas de la partie IV : ch. 16 à 20.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : le nombre de
paramètres et la mémoire (✏️ 16.3, 🧮 16.8, 🧮 19.9, ✏️ 20.6), la galerie des activations et ses dérivées que
reproduit 🎨 17.18, les valeurs de ✏️ 17.2, le neurone qui ne s'allume plus (✋ de la §17.5), la règle des signes du
✋ de la §18.4, les nombres du réseau minuscule (✏️ 18.4, 18.30 : le schéma n'a que les noms des poids), la parabole
de ✏️ 18.3 et les trois learning rates de 🎨 18.21 et 📈 18.22, l'erreur relative du ✋ de la §18.14, les formes de 🔮 20.14
et 🎨 20.21, la réponse d'un modèle ImageNet hors de ses classes (🔮 20.26), les deux backward du ✋ de la §20.9.
"""

from __future__ import annotations

import math

from schemakit import MONO, MUTED, WIDTH, Frame, schema

C16, C17, C18, C19, C20 = ("ch16_feedforward", "ch17_activations", "ch18_backprop", "ch19_optimiseurs",
                           "ch20_deep_learning")


# ═══════════════════════════════════════════════════ Ch. 16 ══════════════════════════════════════════════════════

@schema(C16, "couches", "16.1", "Un réseau feed-forward : des couches, et l'information dans un seul sens",
        "Un réseau de quatre couches de neurones, de gauche à droite : la couche d'entrée, deux couches cachées, la "
        "couche de sortie. Chaque neurone d'une couche est relié à tous ceux de la suivante, aucun à ses voisins de "
        "couche. Une flèche sous le réseau indique le sens unique, des entrées vers les sorties. Des étiquettes "
        "rappellent que chaque couche transforme la représentation que lui donne la précédente.",
        "Schéma de principe ; un MLP se note par la liste de ses tailles, comme dans la fiche.", 266)
def c16_couches(d):
    centres = d.network(120, 66, [3, 4, 4, 2], dx=160, dy=36, r=11, colors=["gray", "blue", "blue", "orange"])
    for x, label in ((120, "entrée"), (280, "cachée 1"), (440, "cachée 2"), (600, "sortie")):
        d.text(x, 50, label, size=9.5, weight="bold")
    d.arrow(120, 214, 600, 214, lw=1.6)
    d.text(WIDTH / 2, 228, "un seul sens : des entrées vers les sorties", size=9, color=MUTED)
    d.note(250, "La couche ℓ ne lit que les sorties de la couche ℓ − 1 ; deux neurones d'une même couche ne sont pas reliés.")


@schema(C16, "synchrone", "16.3", "Synchrone ou asynchrone : qui déclenche le calcul d'un nœud ?",
        "Un tableau à deux colonnes. Ce qui déclenche les envois : le battement d'une horloge commune, ou la fin du "
        "calcul de chaque nœud. Le rythme : une période réglée sur le nœud le plus lent, ou aucun rythme commun. Ce que "
        "lit un nœud : les valeurs du battement précédent, ou les plus récentes, d'âges différents. Exemples : un "
        "convoyeur qui avance par à-coups, ou un serveur web.",
        "C'est le tableau de la §16.3, en raccourci.", 236)
def c16_synchrone(d):
    rows = [["ce qui déclenche", "le battement d'une horloge", "la fin de son propre calcul"],
            ["le rythme", "réglé sur le plus lent", "aucun rythme commun"],
            ["ce que lit un nœud", "le battement précédent", "les valeurs les plus récentes"],
            ["exemple", "un convoyeur à à-coups", "un serveur web"]]
    d.table(30, 48, ["", "synchrone", "asynchrone"], rows, [180, 240, 240], hl=34, color="blue", size=9.5)


# ═══════════════════════════════════════════════════ Ch. 17 ══════════════════════════════════════════════════════

@schema(C17, "neurone", "17.1", "Le neurone : une somme pondérée, puis la fonction d'activation",
        "Trois entrées x1, x2, x3, chacune multipliée par son poids, entrent dans une somme avec le biais : c'est la "
        "pré-activation z. Une boîte, la fonction d'activation f, transforme z en sortie a. La boîte f est mise en "
        "valeur : c'est le sujet du chapitre.",
        "Schéma de principe : tout le chapitre porte sur la seconde boîte.", 232)
def c17_neurone(d):
    for i in range(3):
        d.circle(60, 70 + i * 50, 16, "blue")
        d.text(60, 70 + i * 50, f"x{i + 1}", size=10)
        d.arrow(78, 70 + i * 50, 232, 120, head=7)
        d.text(150, 80 + i * 32, f"w{i + 1}", size=9, color=MUTED)
    d.circle(270, 120, 36, "gray")
    d.text(270, 112, "Σ + b", size=11, weight="bold")
    d.text(270, 130, "z", size=10, color=MUTED)
    d.arrow(308, 120, 370, 120, head=8)
    d.box(374, 90, 140, 60, "f", "la fonction d'activation", color="orange")
    d.arrow(518, 120, 580, 120, head=8)
    d.circle(612, 120, 26, "aqua")
    d.text(612, 120, "a = f(z)", size=9.5)
    d.note(214, "z est la pré-activation ; a, la sortie du neurone, nourrit la couche suivante.")


@schema(C17, "marches", "17.4", "Une marche est non linéaire, mais ne donne aucun gradient",
        "Trois cartes en chaîne. Une marche ou un escalier : une sortie constante par paliers. Sa pente : nulle sur chaque "
        "palier, indéfinie au saut. La conséquence : la descente de gradient ne reçoit aucune information pour "
        "corriger les poids. Dessous, ce qui sert quand même : la marche unité décide d'un label, une fois le réseau "
        "entraîné.",
        "Schéma de principe, sans courbe : les graphes de la galerie sont à tracer en 🎨 17.18.", 218)
def c17_marches(d):
    d.chain(52, [("une marche", "constante par paliers", "blue"), ("sa pente", "nulle sur chaque palier", "yellow"),
                 ("aucun gradient", "rien pour corriger les poids", "red")], x0=30, x1=690, h=62, gap=46)
    d.note(158, "La marche unité garde un usage : trancher en fin de réseau, une fois l'entraînement fini.",
           "Pour entraîner, il faut une activation dont la pente n'est pas nulle presque partout.")


@schema(C17, "relu_famille", "17.5", "La famille ReLU : une droite cassée, et ses variantes",
        "Quatre cartes. ReLU : 0 pour z négatif, z sinon. Leaky ReLU : une petite fraction de z pour z négatif. ReLU "
        "paramétrique : cette fraction est apprise, comme un poids. Maxout : le maximum de plusieurs sommes pondérées. "
        "Dessous, une note : toutes sont linéaires par morceaux, donc non linéaires dès que leurs morceaux ne forment "
        "pas une seule droite.",
        "Ce sont les définitions de la §17.5 ; leurs graphes sont dans la carte du chapitre.", 222)
def c17_relu(d):
    d.cards(46, 110, [("blue", "ReLU", ["0 si z < 0", "z sinon"]), ("blue", "leaky ReLU", ["une petite fraction", "de z si z < 0"]),
                      ("orange", "ReLU paramétrique", ["la fraction", "est apprise"]),
                      ("aqua", "maxout", ["le maximum de", "plusieurs sommes", "pondérées"])], gap=14, step=17)
    d.note(196, "Linéaires par morceaux : non linéaires dès que les morceaux ne forment pas une seule droite.")


@schema(C17, "lire_galerie", "17.7", "Lire une activation : trois questions à se poser",
        "Trois cartes, une par colonne du tableau de la galerie. Monotone : la sortie ne redescend jamais quand z "
        "augmente. Sature : la dérivée tend vers 0 quand z part vers l'infini, d'un côté ou des deux ; pour ReLU, elle "
        "est exactement nulle à gauche. Les valeurs : l'intervalle où tombe la sortie, borné ou non.",
        "Les réponses, activation par activation, sont dans le tableau de la §17.7 et la carte du chapitre.", 212)
def c17_lire(d):
    d.cards(46, 110, [("blue", "monotone ?", ["la sortie ne redescend", "jamais quand z monte"]),
                      ("orange", "sature ?", ["la dérivée tend vers 0", "loin d'un côté", "ou des deux"]),
                      ("aqua", "quelles valeurs ?", ["l'intervalle de sortie,", "borné ou non"])], gap=16, step=17)
    d.note(190, "Une activation qui sature fait passer un gradient minuscule : l'apprentissage ralentit.")


@schema(C17, "debordement", "17.9", "Quatre règles pour calculer sans inf ni nan",
        "Quatre cartes. Ne prendre l'exponentielle que d'un nombre négatif ou nul, en choisissant la forme de la formule. "
        "Se méfier de np.where, qui calcule les deux branches partout avant de choisir. Soustraire le maximum avant la "
        "softmax, qui n'en change pas le résultat. Calculer les logarithmes directement, avec log_softmax. Dessous, un "
        "dernier principe : les dérivées se calculent en z, pas en a.",
        "Ce sont les règles de la §17.9 ; un débordement ne lève pas d'erreur en NumPy, il rend inf ou nan.", 236)
def c17_debordement(d):
    d.cards(46, 128, [("blue", "1. exp ≤ 0", ["exponentielle d'un", "nombre négatif", "ou nul seulement"]),
                      ("blue", "2. np.where", ["calcule les deux", "branches partout"]),
                      ("blue", "3. soustraire max", ["avant la softmax :", "même résultat"]),
                      ("blue", "4. log direct", ["log_softmax plutôt", "que log(softmax)"])], gap=12, step=17)
    d.box(120, 190, 480, 34, "et toujours : les dérivées se calculent en z, pas en a", color="yellow", size=9.5)


# ═══════════════════════════════════════════════════ Ch. 18 ══════════════════════════════════════════════════════

@schema(C18, "deux_etapes", "18.4", "Apprendre un exemple en deux étapes : les deltas, puis les poids",
        "Deux boîtes en chaîne. Étape 1, la rétropropagation proprement dite : un nombre, le delta, pour chaque neurone, "
        "calculé de la sortie vers l'entrée. Étape 2 : les deltas servent à changer les poids. Dessous, ce que mesure un "
        "delta : de combien la loss change quand la sortie du neurone change un peu.",
        "Schéma de principe : la §18.4 précise le sens et la taille de ce changement.", 210)
def c18_deux_etapes(d):
    d.chain(52, [("étape 1 : les deltas", "un par neurone, de la sortie vers l'entrée", "orange"),
                 ("étape 2 : les poids", "chaque poids change grâce aux deltas", "blue")], x0=50, x1=670, h=62, gap=60)
    d.note(156, "Un delta dit combien la loss réagit à un petit changement de la sortie d'un neurone.")


@schema(C18, "minuscule", "18.5", "Le réseau minuscule : deux entrées, deux cachés, deux sorties",
        "Six neurones en trois colonnes : les entrées X et Y, les neurones cachés A et B, les sorties C et D. Chaque fil "
        "porte le nom de son poids : XA, XB, YA, YB, puis AC, AD, BC, BD. Dessous, les deux matrices de poids, une ligne "
        "par neurone de départ.",
        "Le réseau et les noms des poids sont ceux de la §18.5 ; ses valeurs sont dans les exercices.", 266)
def c18_minuscule(d):
    pos = {"X": (120, 80), "Y": (120, 170), "A": (330, 80), "B": (330, 170), "C": (540, 80), "D": (540, 170)}
    for a, b in (("X", "A"), ("X", "B"), ("Y", "A"), ("Y", "B"), ("A", "C"), ("A", "D"), ("B", "C"), ("B", "D")):
        (x1, y1), (x2, y2) = pos[a], pos[b]
        d.arrow(x1 + 18, y1, x2 - 20, y2, head=7)
        tx, ty = x1 + 18 + (x2 - x1 - 38) * (0.3 if y1 == y2 else 0.72), y1 + (y2 - y1) * (0.3 if y1 == y2 else 0.72)
        d.text(tx, ty - 9 if y1 == y2 else ty, a + b, size=9, color=MUTED, **MONO)
    for name, (x, y) in pos.items():
        d.circle(x, y, 18, "gray" if name in "XY" else ("blue" if name in "AB" else "orange"))
        d.text(x, y, name, size=11, weight="bold")
    d.code(150, 212, ["W1 = [[XA, XB], [YA, YB]]    W2 = [[AC, AD], [BC, BD]]"], w=420, size=9.5)


@schema(C18, "gradient_poids", "18.7", "Le gradient d'un poids : la sortie du départ fois le delta de l'arrivée",
        "Deux neurones, A et C, reliés par le poids AC. A sort A_o ; C a le delta δ_C. Une boîte donne le gradient du "
        "poids : la dérivée de la loss par rapport à AC vaut A_o fois δ_C. Dessous, la mise à jour : on retire au poids "
        "le learning rate fois ce gradient.",
        "La formule est celle de la §18.7, en général ∂L/∂w_ij = a_i · δ_j.", 236)
def c18_gradient_poids(d):
    d.circle(110, 96, 26, "blue")
    d.text(110, 96, "A", size=12, weight="bold")
    d.text(110, 134, "sortie A_o", size=9.5, color=MUTED)
    d.arrow(138, 96, 282, 96, head=9)
    d.text(210, 84, "poids AC", size=9.5, **MONO)
    d.circle(310, 96, 26, "orange")
    d.text(310, 96, "C", size=12, weight="bold")
    d.text(310, 134, "delta δ_C", size=9.5, color=MUTED)
    d.box(390, 66, 310, 60, "∂L / ∂w_AC = A_o · δ_C", "sortie du départ × delta de l'arrivée", color="yellow")
    d.box(120, 166, 480, 44, "mise à jour : w_AC ← w_AC − η · A_o · δ_C", color="aqua", size=10)


@schema(C18, "ordre_retour", "18.9", "Les deltas se calculent couche par couche, de la sortie vers l'entrée",
        "Cinq couches côte à côte, de tailles 2, 2, 4, 3 et 2, comme le réseau de la §18.9. Des flèches orange numérotées "
        "remontent de la sortie vers l'entrée : 1, les deltas de la couche de sortie ; 2, ceux de la couche de 3 ; 3, "
        "ceux de la couche de 4 ; 4, ceux de la première couche cachée. Une flèche bleue, au-dessus, rappelle que la "
        "passe avant va dans l'autre sens.",
        "Le réseau 2 → 2 → 4 → 3 → 2 est celui de la §18.9 ; la couche d'entrée n'a pas de delta.", 266)
def c18_ordre(d):
    sizes = [2, 2, 4, 3, 2]
    xs = [90 + i * 135 for i in range(5)]
    for x, n in zip(xs, sizes):
        for k in range(n):
            y = 140 + (k - (n - 1) / 2) * 30
            d.circle(x, y, 11, "gray" if x == xs[0] else "blue")
        d.text(x, 208, f"{n} neurones", size=9, color=MUTED)
    d.arrow(90, 62, 630, 62, color="blue", lw=1.5)
    d.text(360, 50, "passe avant", size=9.5, color=MUTED)
    for step, i in enumerate((4, 3, 2, 1), start=1):
        d.arrow(xs[i] - 8, 236, xs[i - 1] + 8 if i > 1 else xs[i] - 40, 236, color="orange", lw=1.5)
        d.text(xs[i], 236, str(step), size=10, weight="bold")
    d.text(360, 254, "les deltas, de la sortie vers l'entrée", size=9, color=MUTED)


@schema(C18, "local", "18.10", "Avec les activations, tout reste local",
        "Un neurone caché j au centre. À gauche, la passe avant lui apporte les sorties de la couche d'avant. À droite, la "
        "passe arrière lui apporte les deltas de la couche d'après, pondérés par les poids. Le neurone multiplie leur "
        "somme par la dérivée de son activation en z, f prime de z_j, pour obtenir son propre delta.",
        "La formule est celle de la §18.10 : δ_j = f′(z_j) · Σ w_jk · δ_k.", 236)
def c18_local(d):
    d.box(20, 70, 170, 64, "couche d'avant", "ses sorties a", color="blue")
    d.arrow(194, 102, 270, 102, head=9, color="blue")
    d.text(232, 90, "passe avant", size=9, color=MUTED)
    d.circle(320, 102, 44, "yellow")
    d.text(320, 92, "neurone j", size=10, weight="bold")
    d.text(320, 112, "× f′(z_j)", size=10)
    d.arrow(450, 112, 368, 112, head=9, color="orange")
    d.text(410, 126, "passe arrière", size=9, color=MUTED)
    d.box(454, 70, 246, 64, "couche d'après", "ses deltas δ_k, pondérés par w_jk", color="orange")
    d.box(140, 172, 440, 40, "δ_j = f′(z_j) · Σ w_jk · δ_k", color="pale", size=11)


@schema(C18, "lr_pas", "18.11", "Le gradient donne une pente ; le learning rate fait le pas",
        "Une chaîne de trois boîtes : le gradient, une pente qui ne vaut que près du point ; multiplié par le learning "
        "rate η ; le pas réellement fait sur les poids. Dessous, deux rappels : η n'est pas une fraction bornée par 1, "
        "et un plateau, où le gradient est minuscule, ralentit l'entraînement sans qu'il soit fini.",
        "Schéma de principe : l'expérience de la §18.11.1 montre les effets de η sur de vraies courbes.", 222)
def c18_lr(d):
    d.chain(52, [("le gradient", "une pente, valable près du point", "orange"), ("× η", "le learning rate", "yellow"),
                 ("le pas", "le changement des poids", "blue")], x0=30, x1=690, h=62, gap=46)
    d.cards(140, 62, [("pale", "η n'est pas « entre 0 et 1 »", ["il dépend de la courbure de la loss"]),
                      ("pale", "un plateau", ["gradient minuscule : lent, pas fini"])], x0=30, x1=690, gap=20, step=14)


@schema(C18, "losses_logits", "18.13", "Calculer la loss sur les logits : un gradient simple et stable",
        "Trois cartes. L'erreur quadratique moyenne, pour une régression, de gradient deux sur m fois y chapeau moins y. "
        "La cross-entropy binaire sur le logit z, de gradient sigma de z moins y. La cross-entropy softmax sur K classes, "
        "de gradient p moins y. Dessous, la raison de travailler sur les logits : ne jamais calculer une probabilité "
        "puis son logarithme, qui peut valoir moins l'infini.",
        "Les gradients sont ceux de la §18.13 ; ∂ 18.8 démontre celui de la softmax.", 236)
def c18_losses(d):
    d.cards(46, 110, [("blue", "erreur quadratique", ["régression", "gradient : (2/m)(ŷ − y)"]),
                      ("orange", "cross-entropy binaire", ["sur le logit z", "gradient : σ(z) − y"]),
                      ("aqua", "cross-entropy softmax", ["K classes, one-hot", "gradient : p − y"])], gap=14, step=18)
    d.note(196, "Sur les logits : jamais une probabilité puis son logarithme, qui peut valoir − ∞.",
           "Le gradient p − y ne s'éteint pas quand le modèle se trompe avec assurance.")


@schema(C18, "verifier", "18.14", "Vérifier un gradient : la différence centrée contre la rétropropagation",
        "À gauche, on évalue la loss en w plus epsilon et en w moins epsilon, on fait la différence divisée par deux "
        "epsilon : c'est le gradient numérique. À droite, le gradient analytique de la rétropropagation. Au centre, "
        "l'erreur relative compare les deux. Une échelle donne les ordres de grandeur en float64 : sous 10 puissance "
        "moins 7, le gradient est juste ; au-dessus de 10 puissance moins 3, il y a presque sûrement un bug.",
        "Les seuils sont ceux de la §18.14, en float64 avec ε = 10⁻⁶.", 262)
def c18_verifier(d):
    d.box(20, 50, 220, 70, "gradient numérique", "(L(w + ε) − L(w − ε)) / (2ε)", color="blue")
    d.box(480, 50, 220, 70, "gradient analytique", "ta rétropropagation", color="orange")
    d.arrow(244, 85, 290, 85, head=8)
    d.arrow(476, 85, 430, 85, head=8)
    d.box(294, 56, 132, 58, "erreur", "relative", color="yellow")
    d.line(80, 170, 640, 170, color=MUTED, lw=1.4)
    d.rect(80, 160, 180, 20, "green", radius=3)
    d.rect(440, 160, 220, 20, "red", radius=3)
    d.text(170, 170, "juste", size=9.5, weight="bold")
    d.text(550, 170, "presque sûrement un bug", size=9.5, weight="bold")
    d.text(260, 194, "10⁻⁷", size=10)
    d.text(460, 194, "10⁻³", size=10)
    d.text(360, 194, "à examiner", size=9, color=MUTED)
    d.note(234, "En float64, en remettant la valeur exacte, loin des coudes d'une ReLU.")


# ═══════════════════════════════════════════════════ Ch. 19 ══════════════════════════════════════════════════════

@schema(C19, "remplacer", "19.1", "Remplacer w ← w − η · g par des règles plus malignes",
        "À gauche, la ligne du chapitre 18 : w devient w moins eta fois g, avec un eta fixe et délicat à régler. Une "
        "flèche mène à trois idées du chapitre : une mémoire des gradients passés, le momentum ; un pas réglé pour chaque "
        "paramètre, les méthodes adaptatives ; un eta qui change au fil de l'entraînement, le planning. À droite, en "
        "PyTorch, l'optimiseur est un objet créé en une ligne.",
        "Schéma de principe : chaque optimiseur du chapitre est une autre façon de calculer le pas.", 252)
def c19_remplacer(d):
    d.box(20, 92, 170, 60, "w ← w − η · g", "un η fixe, délicat", color="gray", size=11)
    d.arrow(194, 122, 230, 122, head=8)
    for i, (t, s) in enumerate((("une mémoire", "le momentum"), ("un pas par paramètre", "Adagrad, RMSprop, Adam"),
                                ("η qui change", "le planning"))):
        d.box(234, 46 + i * 64, 230, 52, t, s, color="orange")
    d.code(486, 100, ["opt = torch.optim.AdamW(", "    model.parameters())"], w=220, step=17, size=9.5)


@schema(C19, "choisir", "19.6", "Choisir un optimiseur : pas de champion universel, mais des préférences",
        "Trois cartes. Un bon point de départ : Adam, ou AdamW. Sur certains problèmes, comme la vision, SGD avec momentum "
        "ou Nesterov généralise parfois mieux. Toujours : comparer, chacun bien réglé, sur la validation, par une "
        "recherche d'hyperparamètres. Dessous, le théorème No Free Lunch : pas de meilleur optimiseur partout, ce qui "
        "n'interdit pas des préférences fondées sur l'expérience.",
        "Les conseils sont ceux de la §19.6 ; un classement publié dépend beaucoup de l'effort de réglage de chacun.", 236)
def c19_choisir(d):
    d.cards(46, 110, [("blue", "point de départ", ["Adam ou AdamW"]),
                      ("orange", "parfois mieux", ["SGD + momentum", "ou Nesterov", "(en vision)"]),
                      ("aqua", "toujours", ["comparer, bien réglés,", "sur la validation"])], gap=16, step=17)
    d.note(196, "No Free Lunch : aucun optimiseur n'est le meilleur partout ;",
           "cela n'interdit pas des préférences fondées sur l'expérience, pour une famille de problèmes.")


@schema(C19, "adamw", "19.7", "AdamW : retirer le weight decay du gradient",
        "Deux chaînes. En haut, la pénalité L2 dans Adam : lambda fois w est ajouté au gradient, puis Adam rééchelonne le "
        "tout, et le rétrécissement des poids dépend de l'historique des gradients. En bas, AdamW : le poids est d'abord "
        "multiplié par 1 moins eta lambda, puis le pas d'Adam est calculé sur le gradient seul.",
        "Les deux coïncident avec SGD, pas avec Adam (Loshchilov et Hutter, 2019) ; AdamW prend weight_decay=1e-2 par "
        "défaut.", 236)
def c19_adamw(d):
    d.text(20, 48, "L2 dans Adam", size=10, weight="bold", ha="left")
    d.chain(58, [("g + λ · w", "le gradient pénalisé", "gray"), ("le pas d'Adam", "rééchelonne tout", "orange"),
                 ("w change", "décroissance inégale", "gray")], x0=20, x1=700, h=52, gap=40)
    d.text(20, 136, "AdamW (découplé)", size=10, weight="bold", ha="left")
    d.chain(146, [("w · (1 − η · λ)", "rétrécir d'abord", "aqua"), ("le pas d'Adam", "sur g seul", "orange"),
                  ("w change", "décroissance régulière", "aqua")], x0=20, x1=700, h=52, gap=40)


@schema(C19, "planning", "19.8", "Warmup puis décroissance en cosinus : le planning le plus répandu",
        "Une courbe du learning rate en fonction du pas d'entraînement. Il monte en ligne droite de 0 à eta max pendant "
        "les T_w premiers pas, le warmup. Puis il redescend en demi-arche de cosinus jusqu'à eta min : doucement au "
        "début, vite au milieu, doucement à la fin.",
        "Courbe schématique, sans valeurs : la §19.8 donne la formule et un exemple chiffré.", 266)
def c19_planning(d):
    f = Frame(d, 80, 60, 560, 150, xlim=(0, 100), ylim=(0, 1.1))
    f.axes("le pas t", "η")
    tw = 12
    xs = list(range(0, 101))
    ys = [t / tw if t < tw else 0.05 + 0.5 * 0.95 * (1 + math.cos(math.pi * (t - tw) / (100 - tw))) for t in xs]
    f.curve(xs, ys, color="blue")
    f.segment(tw, 0, tw, 1, color=MUTED, ls="--", lw=1.0)
    f.label(tw, 0, "T_w", dy=12, size=9.5, color=MUTED)
    f.label(tw / 2, 0.55, "warmup", dx=-6, size=9.5, color=MUTED, ha="right")
    f.label(55, 0.62, "demi-arche de cosinus", size=9.5, color=MUTED, ha="left")
    f.label(0, 1, "η_max", dx=-8, size=9.5, ha="right")
    f.label(100, 0.05, "η_min", dx=8, size=9.5, ha="left")


# ═══════════════════════════════════════════════════ Ch. 20 ══════════════════════════════════════════════════════

@schema(C20, "briques", "20.1", "Toutes les briques sont posées : il reste à les empiler, en PyTorch",
        "Une chaîne de cinq briques, chacune avec son chapitre : le neurone (ch. 10), la couche dense et son graphe "
        "(ch. 16), les activations (ch. 17), la rétropropagation (ch. 18), les optimiseurs (ch. 19). Elles mènent au "
        "réseau profond du chapitre 20, écrit en PyTorch, qui fait désormais pour toi la passe avant, les gradients et "
        "la mise à jour.",
        "Ta librairie mylearn t'a fait tout écrire à la main ; PyTorch reprend les mêmes pièces.", 222)
def c20_briques(d):
    d.chain(52, [("le neurone", "ch. 10", "gray"), ("la couche dense", "ch. 16", "gray"), ("les activations", "ch. 17", "gray"),
                 ("rétropropagation", "ch. 18", "gray"), ("les optimiseurs", "ch. 19", "gray")], x0=6, x1=714,
            h=56, gap=10)
    d.arrow(WIDTH / 2, 112, WIDTH / 2, 136, head=9)
    d.box(170, 140, 380, 52, "un réseau profond, en PyTorch", "passe avant, gradients et mise à jour automatiques",
          color="orange")


@schema(C20, "entree_sortie", "20.3", "La couche d'entrée ne calcule rien ; la couche de sortie rend des logits",
        "Une chaîne : le tenseur x, qui est toute la couche d'entrée, sans paramètre ; les couches cachées ; la couche de "
        "sortie, dont on fixe le nombre de neurones selon le problème, et qui rend des logits, des scores bruts ; la "
        "loss de PyTorch, qui applique elle-même la fonction de sortie. En rouge, le piège : une softmax ajoutée avant "
        "CrossEntropyLoss.",
        "Le tableau de la §20.3 dit quelle sortie et quelle loss pour chaque problème.", 236)
def c20_entree_sortie(d):
    d.chain(54, [("x", "la couche d'entrée", "gray"), ("couches cachées", None, "blue"),
                 ("couche de sortie", "des logits", "orange"), ("la loss", "applique la sortie", "aqua")],
            x0=20, x1=700, h=60, gap=30)
    d.box(160, 150, 400, 48, "le piège : softmax avant nn.CrossEntropyLoss", "la loss l'applique déjà, sur des logits",
          color="red")


@schema(C20, "parametres", "20.5", "Quelles couches ont des paramètres appris ?",
        "Deux groupes de cartes. Avec des paramètres appris : les couches de calcul, dense, convolution, récurrente, et "
        "les normalisations. Sans paramètre appris : les activations, le pooling, le dropout, l'aplatissement.",
        "C'est la règle à retenir du résumé des couches de la §20.5 ; les comptes sont dans les exercices.", 222)
def c20_parametres(d):
    d.box(20, 50, 330, 140, "avec des paramètres appris", "dense\nconvolution\nrécurrente\nnormalisations",
          color="orange")
    d.box(370, 50, 330, 140, "sans paramètre appris", "activations\npooling\ndropout\naplatissement (Flatten)",
          color="gray")


@schema(C20, "top5", "20.6", "Top-1 et top-5 : deux façons de compter une bonne réponse",
        "Une image et les cinq classes les plus probables selon le modèle, classées de la première à la cinquième. Si "
        "la bonne classe est la première, la réponse compte pour le top-1 et pour le top-5. Si elle est seulement "
        "parmi les cinq, elle ne compte que pour le top-5. Une erreur top-5 est donc bien plus indulgente que "
        "l'accuracy usuelle.",
        "Exemple choisi pour l'image : des classes inventées, la bonne réponse en troisième position.", 246)
def c20_top5(d):
    d.box(20, 74, 130, 96, "une image", "bonne classe :\n« théière »", color="gray")
    d.arrow(154, 122, 196, 122, head=9)
    classes = ["vase", "cruche", "théière", "tasse", "bol"]
    for i, c in enumerate(classes):
        y = 50 + i * 30
        d.box(200, y, 170, 24, f"{i + 1}. {c}", color="aqua" if c == "théière" else "pale", size=9.5)
    d.box(410, 56, 290, 56, "top-1 : la première seulement", "ici : faux", color="red")
    d.box(410, 132, 290, 56, "top-5 : parmi les cinq", "ici : juste", color="green")
    d.note(226, "Les « erreurs top-5 » des concours d'images ne se comparent pas à une accuracy.")


@schema(C20, "demarche", "20.7", "Construire un réseau profond : cinq étapes, puis recommencer",
        "Une chaîne de cinq étapes : regarder les données ; les préparer ; choisir l'architecture ; régler les paramètres "
        "des couches puis les hyperparamètres, learning rate en tête ; entraîner et évaluer sur la validation. Une flèche "
        "de retour : essayer, mesurer, ajuster. Dessous, le conseil de départ : commencer petit, et faire d'abord "
        "overfitter quelques centaines d'exemples.",
        "Les étapes sont celles de la §20.7 ; le test ne sert qu'une fois, à la fin.", 236)
def c20_demarche(d):
    d.chain(52, [("regarder", "les données", "gray"), ("préparer", "standardiser", "blue"),
                 ("l'architecture", "la suite des couches", "orange"), ("régler", "learning rate en tête", "orange"),
                 ("entraîner", "sur la validation", "aqua")], x0=14, x1=706, h=60, gap=18)
    d.path([(640, 116), (640, 140), (80, 140), (80, 118)], head=8)
    d.text(360, 152, "essayer, mesurer, ajuster", size=9, color=MUTED)
    d.box(120, 176, 480, 40, "commencer petit : faire d'abord overfitter quelques centaines d'exemples",
          color="yellow", size=9.5)


@schema(C20, "interpreter", "20.8", "Expliquer une décision : un score lisible ou une boîte noire",
        "Deux cartes. Un score qui ajoute ou retire des points selon chaque critère : on lit pourquoi. Un réseau de "
        "neurones : même avec tous ses calculs montrés, neurone par neurone, l'explication ne satisfait pas, c'est une "
        "boîte noire. Dessous, ce qu'on garde dans un domaine régulé : la version des données, le code, les "
        "hyperparamètres, les graines, les métriques par sous-groupe.",
        "L'exemple du prêt bancaire est celui de la §20.8 ; le bonus B6 y revient en détail.", 240)
def c20_interpreter(d):
    d.cards(46, 92, [("aqua", "un score à points", ["chaque critère ajoute", "ou retire des points :", "on lit pourquoi"]),
                     ("gray", "un réseau de neurones", ["tous les calculs montrés", "n'expliquent pas :", "une boîte noire"])],
            x0=40, x1=680, gap=40, step=16)
    d.box(40, 160, 640, 52, "à garder dans un domaine régulé", "données, code, hyperparamètres, graines, "
          "métriques par sous-groupe", color="yellow")


@schema(C20, "pytorch_objets", "20.9", "Cinq objets PyTorch, chacun en face d'une pièce de ta librairie",
        "Un tableau de cinq lignes. L'autograd remplace tes dérivées écrites à la main. nn.Module remplace la liste de "
        "poids et la passe avant de ta librairie. Dataset et DataLoader remplacent tes mini-batches. La boucle "
        "d'entraînement reprend les mêmes gestes. state_dict sauvegarde les paramètres et les buffers.",
        "C'est le fil de la §20.9 ; son tableau détaille chaque correspondance.", 252)
def c20_pytorch(d):
    rows = [["l'autograd", "tes dérivées écrites à la main"], ["nn.Module", "tes poids et ta passe avant"],
            ["Dataset, DataLoader", "tes mini-batches"], ["la boucle", "les mêmes gestes, dans le même ordre"],
            ["state_dict", "paramètres et buffers sauvegardés"]]
    d.table(80, 48, ["PyTorch", "remplace dans mylearn"], rows, [220, 340], hl=32, color="orange", size=9.5,
            mono=(0,))


@schema(C20, "regulariser", "20.10", "Régulariser un réseau, puis mesurer ce que chaque technique apporte",
        "Quatre cartes. La pénalité L2, ou weight decay. Le dropout, qui éteint des neurones au hasard pendant "
        "l'entraînement. L'early stopping, qui garde les poids de la meilleure epoch de validation. L'ablation, pour "
        "savoir ce qu'apporte chaque technique : on part de tout et l'on en retire une à la fois.",
        "Les techniques sont celles de la §20.10 ; la batchnorm est traitée plus haut dans la fiche.", 222)
def c20_regulariser(d):
    d.cards(46, 120, [("blue", "pénalité L2", ["ou weight decay"]), ("orange", "dropout", ["éteint des neurones", "au hasard,", "à l'entraînement"]),
                      ("aqua", "early stopping", ["garde la meilleure", "epoch de validation"]),
                      ("yellow", "ablation", ["retirer une technique", "à la fois, mesurer"])], gap=12, step=17)
    d.note(196, "L'ablation dit ce que chaque technique apporte vraiment, au lieu de tout empiler à l'aveugle.")
