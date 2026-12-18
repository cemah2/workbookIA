"""Schémas des fiches de schémas de la partie I : ch. 1 à 6.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : les comptes de
fléchettes du ✋ de la §3.4 et le 🔮 3.13, les spams du ✋ de la §3.5, l'aire du mini-exemple ROC (✋ de la §3.9 :
le schéma prend un autre exemple, annoncé), la moyenne courante que trace 4.13, les bits d'une pièce ou d'un dé
(✏️ 6.1), les vocabulaires du ✋ de la §6.5, la courbe d'entropie d'une pièce (∂ 6.8), la décomposition de la
cross-entropy (∂ 6.7) et les textes des 🔮 6.14 et 6.25.
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, Frame, schema

C1, C2, C3, C4, C5, C6 = ("ch01_introduction", "ch02_stats", "ch03_probabilites", "ch04_bayes", "ch05_courbes",
                          "ch06_information")


# ═══════════════════════════════════════════════════ Ch. 1 ═══════════════════════════════════════════════════════

@schema(C1, "expert_ml", "1.1", "Système expert ou machine learning : qui écrit les règles ?",
        "Deux chaînes. En haut, le système expert : une spécialiste écrit des règles, par exemple plus de 4 700 "
        "grammes donne Gentoo, sinon un bec de plus de 45 millimètres donne Chinstrap, sinon Adélie ; le programme les "
        "applique. En bas, le machine learning : des exemples avec leur bonne réponse entrent dans un algorithme, qui "
        "trouve lui-même les règles ; le modèle obtenu répond aux nouveaux cas.",
        "Les règles sont celles de l'exemple de la fiche. Le ML inverse la démarche : les exemples viennent d'abord.",
        248)
def c1_expert_ml(d):
    d.text(20, 48, "système expert", size=10, weight="bold", ha="left")
    d.chain(60, [("une spécialiste", "écrit les règles", "yellow"),
                 ("les règles", "> 4 700 g : Gentoo ; sinon…", "gray"), ("le programme", "les applique", "blue")],
            x0=20, x1=700, h=54, gap=34)
    d.text(20, 140, "machine learning", size=10, weight="bold", ha="left")
    d.chain(152, [("des exemples", "avec leur bonne réponse", "aqua"),
                  ("l'algorithme", "trouve les régularités", "orange"),
                  ("le modèle", "répond aux nouveaux cas", "blue")], x0=20, x1=700, h=54, gap=34)
    d.note(232, "Il manque toujours un cas à des règles écrites ; un savoir-faire se montre plus facilement qu'il ne s'écrit.")


@schema(C1, "generateur", "1.5", "Un générateur apprend des exemples, puis fabrique du neuf qui leur ressemble",
        "Trois boîtes : des exemples, comme des visages, des textes ou des mélodies ; l'apprentissage, qui capture ce "
        "qu'ils ont en commun ; des données nouvelles, qui ressemblent aux exemples sans les recopier. Dessous, quatre "
        "cartes pour les familles d'apprentissage en 2026 : supervisé, non supervisé, renforcement, et la case "
        "majeure d'aujourd'hui, l'auto-supervisé.",
        "La case auto-supervisé vient de l'encadré 🕰️ : les données fournissent elles-mêmes la réponse.", 262)
def c1_generateur(d):
    d.chain(48, [("des exemples", "visages, textes, mélodies", "blue"), ("apprendre", "ce qu'ils ont en commun", "orange"),
                 ("du neuf", "qui ressemble, sans recopier", "aqua")], x0=40, x1=680, h=56, gap=40)
    d.text(WIDTH / 2, 134, "les familles d'apprentissage", size=10, weight="bold")
    d.cards(148, 94, [("gray", "supervisé", ["exemples et", "bonnes réponses"]),
                      ("gray", "non supervisé", ["des exemples", "seuls"]),
                      ("gray", "renforcement", ["des récompenses", "après des actions"]),
                      ("yellow", "auto-supervisé", ["la réponse vient", "des données"])], x0=40, x1=680,
            gap=14, step=16)


@schema(C1, "parcours", "1.8", "La suite du workbook : des bases communes aux modèles d'aujourd'hui",
        "Une chaîne de six étapes : les bases (probabilités, statistiques, information, chapitres 2 à 6) ; les "
        "concepts et le ML classique avec scikit-learn (parties II et III) ; les réseaux de neurones (partie IV) ; les "
        "architectures, en PyTorch (partie V) ; le génératif et le renforcement (partie VI) ; les bonus, ce qui est "
        "apparu depuis 2018 : Transformers, LLM, diffusion.",
        "Chaque partie se termine par un checkpoint : un examen blanc, une synthèse et un mini-projet.", 214)
def c1_parcours(d):
    d.chain(56, [("les bases", "ch. 2 à 6", "gray"), ("ML classique", "parties II, III", "blue"),
                 ("les réseaux", "partie IV", "orange"), ("architectures", "partie V, PyTorch", "orange"),
                 ("génératif, RL", "partie VI", "aqua"), ("les bonus", "depuis 2018", "yellow")], x0=14, x1=706,
            h=64, gap=16)
    d.text(WIDTH / 2, 148, "probabilités, statistiques, information → scikit-learn → PyTorch → Transformers, LLM, diffusion",
           size=9, color=MUTED)
    d.note(184, "À la fin de chaque partie : un examen blanc, une synthèse et un mini-projet pour ton portfolio.")


# ═══════════════════════════════════════════════════ Ch. 2 ═══════════════════════════════════════════════════════

@schema(C2, "hasard_partout", "2.1", "Regarder les données, puis maîtriser le hasard",
        "À gauche, avant tout modèle, trois regards sur les données : describe, deux histogrammes, un nuage de "
        "points. À droite, quatre cartes pour le hasard du machine learning : les poids initialisés au hasard, les "
        "exemples mélangés à chaque epoch, le découpage entraînement et test tiré au sort, un modèle de langage qui "
        "tire chaque mot. En bas, la graine qui permet de refaire exactement le même tirage.",
        "Ce sont les quatre sources de hasard que la fiche cite ; la graine les rend reproductibles.", 270)
def c2_hasard(d):
    d.box(20, 48, 200, 160, "regarder d'abord", "describe()\ndeux histogrammes\nun nuage de points", color="blue")
    d.arrow(226, 128, 256, 128, head=8)
    items = [("les poids", "initialisés au hasard"), ("les exemples", "mélangés à chaque epoch"),
             ("le découpage", "train et test, au sort"), ("le mot suivant", "tiré par un LLM")]
    for i, (t, s) in enumerate(items):
        row, col = divmod(i, 2)
        d.box(262 + col * 222, 48 + row * 84, 210, 70, t, s, color="orange")
    d.box(262, 226, 432, 36, "la graine (seed) : refaire exactement le même tirage", color="yellow", size=9.5)


@schema(C2, "iid", "2.4", "i.i.d. : des tirages indépendants, tous dans la même loi",
        "À gauche, une seule loi, une urne, d'où partent des tirages indépendants : les exemples d'entraînement et ceux "
        "de test viennent de la même source. À droite, deux façons de casser l'hypothèse : des tirages dépendants, comme "
        "le même animal mesuré deux fois ou des mesures qui se suivent dans le temps, et une loi qui change entre "
        "l'entraînement et l'usage.",
        "Schéma de principe : c'est l'hypothèse i.i.d. qui permet de croire qu'un score de test vaut pour la suite.", 262)
def c2_iid(d):
    d.circle(110, 120, 48, "blue")
    d.text(110, 112, "une loi", size=10, weight="bold")
    d.text(110, 130, "pour tous", size=9, color=MUTED)
    for i, (y, label) in enumerate(((60, "train"), (120, "train"), (180, "test"))):
        d.arrow(160, 120, 236, y + 14, head=8)
        d.box(240, y, 90, 30, label, color="aqua" if label == "train" else "yellow", size=9.5)
    d.text(285, 226, "indépendants, même loi : i.i.d.", size=9, color=MUTED)
    d.line(368, 44, 368, 250, color="#e0dfdb")
    d.box(392, 54, 300, 66, "des tirages dépendants", "le même animal mesuré deux fois,\ndes mesures qui se suivent",
          color="red")
    d.box(392, 146, 300, 66, "une loi qui change", "entre l'entraînement et l'usage\n(décalage de distribution)",
          color="red")
    d.text(542, 236, "le score de test ne vaut plus pour la suite", size=9, color=MUTED)


@schema(C2, "remise", "2.5", "Avec remise, l'élément revient dans l'urne ; sans remise, il en sort",
        "Deux urnes de quatre objets, A, B, C et D. Avec remise : on tire, on note, on remet ; un même objet peut "
        "sortir deux fois et les tirages restent indépendants ; c'est le bootstrap. Sans remise : on tire et on garde ; "
        "chaque objet sort au plus une fois ; c'est le découpage entraînement et test et la formation des "
        "mini-batches d'une epoch.",
        "Les usages viennent du tableau de la fiche ; le nombre de résultats possibles se calcule en ✏️ 2.6.", 270)
def c2_remise(d):
    for i, (title, sub, color, use) in enumerate((("avec remise", "on tire, on note, on remet", "blue",
                                                   "bootstrap"),
                                                  ("sans remise", "on tire et on garde", "orange",
                                                   "train / test, mini-batches"))):
        x0 = 30 + i * 350
        d.text(x0 + 150, 48, title, size=10.5, weight="bold")
        d.text(x0 + 150, 64, sub, size=9, color=MUTED)
        d.rect(x0 + 20, 82, 120, 96, "pale", radius=12)
        for k, ch in enumerate("ABCD"):
            d.circle(x0 + 48 + (k % 2) * 62, 108 + (k // 2) * 44, 16, color)
            d.text(x0 + 48 + (k % 2) * 62, 108 + (k // 2) * 44, ch, size=10, weight="bold")
        d.arrow(x0 + 146, 112, x0 + 196, 112, head=8)
        d.box(x0 + 200, 94, 100, 36, "tirage", color=color, size=10)
        if i == 0:
            d.path([(x0 + 250, 134), (x0 + 250, 164), (x0 + 146, 164)], color="blue", head=8)
            d.text(x0 + 200, 176, "remis dans l'urne", size=9, color=MUTED)
        else:
            d.arrow(x0 + 250, 134, x0 + 250, 162, head=8, color="orange")
            d.text(x0 + 250, 174, "gardé à part", size=9, color=MUTED)
        d.box(x0 + 20, 204, 280, 40, use, "peut sortir deux fois" if i == 0 else "sort au plus une fois",
              color=color)


# ═══════════════════════════════════════════════════ Ch. 3 ═══════════════════════════════════════════════════════

@schema(C3, "partout", "3.1", "Une probabilité va de l'impossible au certain, et elle est partout en ML",
        "Une échelle de 0 à 1 : 0, l'impossible ; 1, le certain ; entre les deux, un degré de confiance. Dessous, "
        "trois cartes : predict_proba renvoie une probabilité par classe ; stratify garde la part de chaque classe ; "
        "beaucoup de méthodes supposent des données i.i.d. Une note : une confiance de 90 % est calibrée si environ 9 "
        "paris sur 10 se réalisent.",
        "Les exemples sont ceux de la fiche ; la calibration revient à la §3.11.", 236)
def c3_partout(d):
    f = Frame(d, 80, 60, 560, 30, xlim=(0, 1), ylim=(0, 1))
    d.line(80, 80, 640, 80, color=MUTED, lw=1.6)
    for v, label in ((0, "0 : impossible"), (0.5, "0,5"), (1, "1 : certain")):
        d.line(f.px(v), 74, f.px(v), 86, color=MUTED, lw=1.6)
        d.text(f.px(v), 100, label, size=9.5)
    d.text(WIDTH / 2, 56, "entre les deux : un degré de confiance", size=9, color=MUTED)
    d.cards(124, 74, [("blue", "predict_proba", ["une probabilité", "par classe"]),
                      ("orange", "stratify=y", ["garde la part", "de chaque classe"]),
                      ("aqua", "i.i.d.", ["l'hypothèse de", "beaucoup de méthodes"])], x0=40, x1=680, gap=16, step=16)
    d.note(220, "Une confiance « à 90 % » est calibrée si environ 9 de ces paris sur 10 se réalisent.")


@schema(C3, "aire", "3.3", "Une probabilité simple est une part d'aire du mur",
        "Un mur rectangulaire et une tache A dessinée dessus. P de A est l'aire de A divisée par l'aire du mur. À "
        "côté, le contraire, non A, est tout le reste du mur : sa probabilité vaut 1 moins P de A.",
        "Schéma de principe, sans dimensions : la fléchette tombe au hasard, uniformément, sur le mur.", 236)
def c3_aire(d):
    for i, (title, shade) in enumerate((("P(A) = aire(A) / aire(mur)", "A"), ("P(non A) = 1 − P(A)", "nonA"))):
        x0 = 40 + i * 340
        d.text(x0 + 140, 50, title, size=10.5, weight="bold")
        d.rect(x0, 66, 280, 150, "blue" if shade == "nonA" else "white", edge="gray", radius=4)
        d.circle(x0 + 120, 140, 46, "white" if shade == "nonA" else "orange")
        d.text(x0 + 120, 140, "A", size=12, weight="bold")
        d.text(x0 + 236, 200, "le mur", size=9, color=MUTED)


@schema(C3, "conditionnelle", "3.4", "Sachant B, la tache B devient le nouveau mur",
        "Deux panneaux avec les mêmes taches A et B qui se recouvrent. À gauche, sachant B : seule la tache B compte ; "
        "P de A sachant B est l'aire de la partie commune divisée par l'aire de B. À droite, sachant A : on divise la "
        "même partie commune par l'aire de A. Même numérateur, dénominateurs différents.",
        "Schéma de principe : l'ordre compte, parce que le « mur » change. Les tailles des taches sont arbitraires.",
        262)
def c3_conditionnelle(d):
    for i, (title, wall) in enumerate((("P(A | B) = aire(A ∩ B) / aire(B)", "B"), ("P(B | A) = aire(A ∩ B) / aire(A)", "A"))):
        x0 = 30 + i * 350
        d.text(x0 + 150, 50, title, size=10, weight="bold")
        d.rect(x0, 66, 300, 150, "white", edge="gray", radius=4)
        ax, bx = x0 + 120, x0 + 180
        d.circle(ax, 140, 50, "orange" if wall == "A" else "white", lw=1.6 if wall == "A" else 1.0)
        d.circle(bx, 140, 58, "blue" if wall == "B" else "white", lw=1.6 if wall == "B" else 1.0)
        d.circle(ax, 140, 50, "none", edge="orange", lw=1.6)
        d.text(ax - 26, 140, "A", size=11, weight="bold")
        d.text(bx + 30, 140, "B", size=11, weight="bold")
        d.text(x0 + 150, 234, f"le nouveau mur : {wall}", size=9, color=MUTED)


@schema(C3, "produit", "3.5", "La règle du produit : un chemin en deux étapes",
        "Une chaîne de trois boîtes : le mur entier ; tomber dans B, avec la probabilité P de B ; puis, parmi les "
        "fléchettes de B, tomber aussi dans A, avec la probabilité P de A sachant B. Au bout, la partie commune : P de "
        "A et B égale P de A sachant B fois P de B. Dessous, le même chemin en passant d'abord par A.",
        "Schéma de principe : les deux chemins mènent à la même partie commune, d'où P(A, B) = P(B, A).", 232)
def c3_produit(d):
    for r, (first, second, p1, p2) in enumerate((("B", "A", "P(B)", "P(A | B)"), ("A", "B", "P(A)", "P(B | A)"))):
        y = 56 + r * 84
        d.box(20, y, 120, 46, "le mur", color="gray")
        d.arrow(144, y + 23, 214, y + 23, head=8)
        d.text(179, y + 12, p1, size=9.5, **MONO)
        d.box(218, y, 140, 46, f"tomber dans {first}", color="blue" if first == "B" else "orange")
        d.arrow(362, y + 23, 452, y + 23, head=8)
        d.text(407, y + 12, p2, size=9.5, **MONO)
        d.box(456, y, 244, 46, "dans A et B", f"P(A, B) = {p2} · {p1}", color="aqua")
    d.note(222, "Chaque flèche multiplie : pour arriver au bout, il faut réussir les deux étapes.")


@schema(C3, "contingence", "3.6", "Une table de contingence : jointes dans les cases, marginales dans les marges",
        "Un tableau à deux lignes, femelle et mâle, et trois colonnes, Adélie, Chinstrap et Gentoo, avec une ligne et "
        "une colonne de totaux. Une case divisée par le total général donne une probabilité jointe ; un total de ligne "
        "ou de colonne divisé par le total donne une marginale ; une case divisée par le total de sa ligne donne une "
        "probabilité conditionnelle.",
        "Les comptages sont laissés vides : ce qui compte est la case par laquelle on divise.", 260)
def c3_contingence(d):
    cols = ["", "Adélie", "Chinstrap", "Gentoo", "total"]
    widths = [90, 90, 90, 90, 90]
    rows = [["femelle", "", "", "", ""], ["mâle", "", "", "", ""], ["total", "", "", "", "total général"]]
    d.table(24, 50, cols, rows, widths, hl=34, color="blue", size=9.5)
    d.rect(24 + 270 + 2, 50 + 34 + 2, 86, 30, "orange", radius=4)
    d.rect(24 + 360 + 2, 50 + 34 + 2, 86, 30, "aqua", radius=4)
    d.text(24 + 315, 50 + 51, "case", size=9)
    d.text(24 + 405, 50 + 51, "total ligne", size=9)
    d.cards(196, 54, [("orange", "jointe", ["case / total général"]),
                      ("aqua", "marginale", ["total de la ligne / total général"]),
                      ("yellow", "conditionnelle", ["case / total de sa ligne"])], x0=24, x1=696, gap=12, step=14)


@schema(C3, "roc_pas", "3.9", "La courbe ROC se construit en descendant la liste des scores",
        "À gauche, quatre exemples triés par score décroissant : positif, négatif, positif, négatif. À droite, la "
        "courbe ROC part de zéro, zéro ; chaque positif la fait monter d'un cran, chaque négatif la fait avancer d'un "
        "cran vers la droite. Un trait pointillé, la diagonale, montre un classifieur au hasard. L'aire sous la "
        "courbe, l'AUC, est la part des paires positif, négatif bien rangées.",
        "Exemple choisi pour l'image (quatre scores, pas ceux du mini-exemple de la fiche) : 3 paires sur 4 bien rangées.",
        280)
def c3_roc(d):
    rows = [("0,9", "positif", "aqua"), ("0,6", "négatif", "red"), ("0,5", "positif", "aqua"), ("0,2", "négatif", "red")]
    d.text(110, 50, "scores triés", size=10, weight="bold")
    for i, (s, c, color) in enumerate(rows):
        y = 64 + i * 42
        d.box(30, y, 70, 32, s, color="pale", size=10)
        d.box(108, y, 110, 32, c, color=color, size=10)
        d.text(232, y + 16, "↑ monter" if c == "positif" else "→ avancer", size=9, color=MUTED, ha="left")
    f = Frame(d, 400, 60, 180, 180, xlim=(0, 1), ylim=(0, 1))
    f.axes("taux de faux positifs", None)
    d.text(392, 54, "taux de vrais positifs", size=9, color=MUTED, ha="right")
    f.area([0, 0, 0.5, 0.5, 1, 1], [0, 0.5, 0.5, 1, 1, 1], fill="aqua")
    f.curve([0, 0, 0.5, 0.5, 1], [0, 0.5, 0.5, 1, 1], color="blue")
    f.segment(0, 0, 1, 1, color=MUTED, ls="--")
    d.text(f.px(0.62), f.py(0.4), "AUC", size=10, weight="bold")
    d.text(f.px(0.75), f.py(0.12), "au hasard", size=9, color=MUTED)


# ═══════════════════════════════════════════════════ Ch. 4 ═══════════════════════════════════════════════════════

@schema(C4, "mise_a_jour", "4.1", "Bayes : une probabilité qui se met à jour quand les données arrivent",
        "Une boucle de trois boîtes : ce que l'on croit avant, le prior ; des données qui arrivent ; ce que l'on croit "
        "après, le posterior. Une flèche ramène le posterior à la place du prior, pour les données suivantes.",
        "Schéma de principe : le posterior d'aujourd'hui est le prior de demain.", 214)
def c4_mise_a_jour(d):
    d.chain(64, [("avant : le prior", "ce que l'on croit", "blue"), ("des données", "des observations", "yellow"),
                 ("après : le posterior", "ce que l'on croit désormais", "orange")], x0=40, x1=680, h=60, gap=50)
    d.path([(573, 128), (573, 168), (147, 168), (147, 130)], head=9)
    d.text(WIDTH / 2, 182, "le posterior devient le prior des données suivantes", size=9, color=MUTED)


@schema(C4, "piece", "4.3", "Une pièce, un paramètre : deux façons de l'estimer",
        "En haut, une pièce de biais thêta, la probabilité de tomber sur face ; chaque lancer suit une loi de Bernoulli. "
        "En bas, deux cartes. L'estimation fréquentiste : une seule valeur, la proportion de faces h sur n, qui "
        "fluctue au début puis se stabilise. L'approche bayésienne : une distribution sur thêta tout entière, mise à "
        "jour après chaque lancer.",
        "Schéma de principe : le chapitre passe d'une valeur à une distribution pour le même paramètre.", 252)
def c4_piece(d):
    d.circle(120, 84, 34, "yellow")
    d.text(120, 84, "θ", size=16, weight="bold")
    d.text(170, 72, "le biais θ : la probabilité de face", size=10, ha="left", weight="bold")
    d.text(170, 92, "chaque lancer : une loi de Bernoulli de paramètre θ", size=9, color=MUTED, ha="left")
    d.box(30, 140, 310, 90, "fréquentiste : une valeur", "θ̂ = h / n, la proportion de faces,\nrecalculée après chaque lancer",
          color="blue")
    d.box(380, 140, 310, 90, "bayésien : une distribution", "toutes les valeurs possibles de θ,\npondérées, mises à jour",
          color="orange")


# ═══════════════════════════════════════════════════ Ch. 5 ═══════════════════════════════════════════════════════

@schema(C5, "descendre", "5.1", "Entraîner, c'est descendre la surface de la loss",
        "À gauche, une chaîne : les poids, le réseau, la loss, un seul nombre. À droite, une courbe en cuvette, la loss "
        "en fonction d'un poids, avec un point de départ, la pente en ce point et une flèche qui descend. Dessous, "
        "deux rôles : la rétropropagation calcule le gradient, la descente de gradient modifie les poids.",
        "Courbe schématique, à une seule variable ; un vrai réseau en a des millions.", 266)
def c5_descendre(d):
    d.chain(52, [("les poids", None, "blue"), ("le réseau", None, "gray"), ("la loss", "un nombre", "orange")],
            x0=20, x1=330, h=48, gap=26)
    f = Frame(d, 400, 50, 280, 150, xlim=(-3, 3), ylim=(0, 9))
    f.axes("un poids", "la loss")
    xs = [x / 10 for x in range(-30, 31)]
    f.curve(xs, [x * x for x in xs], color="blue")
    f.dot(-2.2, 4.84, color="orange", r=5)
    f.segment(-2.9, 4.84 + 4.4 * 0.7, -1.5, 4.84 - 4.4 * 0.7, color="orange", lw=1.4, ls="--")
    f.arrow(-2.0, 4.0, -1.1, 1.5, color="orange")
    f.label(-2.2, 4.84, "départ", dx=-30, dy=-8, size=9, color=MUTED)
    d.box(10, 130, 150, 66, "rétropropagation", "calcule le gradient", color="aqua")
    d.box(168, 130, 172, 66, "descente de gradient", "modifie les poids", color="yellow")
    d.note(236, "Pour savoir dans quel sens aller, il faut la pente : la dérivée pour un poids, le gradient pour tous.")


# ═══════════════════════════════════════════════════ Ch. 6 ═══════════════════════════════════════════════════════

@schema(C6, "shannon", "6.1", "Shannon : transmettre un message, sans s'occuper de son sens",
        "Une chaîne de cinq boîtes : la source du message, l'émetteur qui le code en symboles, le canal, où du bruit "
        "peut s'ajouter, le récepteur qui décode, et le destinataire. Dessous, les deux sens du mot information : au "
        "quotidien, ce que le message veut dire ; chez Shannon, une quantité qui se mesure, indépendante du sens.",
        "Schéma de principe de la question de 1948 : combien de symboles faut-il, au minimum, pour transmettre ?", 240)
def c6_shannon(d):
    d.chain(54, [("la source", "le message", "blue"), ("l'émetteur", "code en symboles", "orange"),
                 ("le canal", "bruit possible", "gray"), ("le récepteur", "décode", "orange"),
                 ("le destinataire", None, "blue")], x0=14, x1=706, h=54, gap=18)
    d.cards(140, 82, [("pale", "information au quotidien", ["un sens : vrai, utile,", "selon qui la reçoit"]),
                      ("yellow", "information de Shannon", ["une quantité mesurable,", "indépendante du sens"])],
            x0=60, x1=660, gap=40, step=16)


@schema(C6, "contexte", "6.2", "La surprise dépend de ce qu'on attendait",
        "Deux cartes de contexte. Le contexte global : la langue, le sujet, ce qu'on sait déjà. Le contexte local : "
        "les mots qui précèdent. Dessous, une échelle : un mot attendu surprend peu, un mot inattendu surprend "
        "beaucoup. À droite, un numéro de série tiré au hasard n'a aucun contexte local utile, un texte en a beaucoup.",
        "Schéma qualitatif, sans valeurs : la surprise se mesure au §6.4.", 236)
def c6_contexte(d):
    d.cards(46, 82, [("blue", "contexte global", ["la langue, le sujet,", "ce qu'on sait déjà"]),
                     ("orange", "contexte local", ["les mots qui", "précèdent"])], x0=20, x1=420, gap=20, step=16)
    d.arrow(40, 170, 400, 170, lw=1.6)
    d.text(40, 186, "attendu : peu surpris", size=9, ha="left", color=MUTED)
    d.text(400, 186, "inattendu : très surpris", size=9, ha="right", color=MUTED)
    d.box(460, 46, 240, 52, "7QX2LM9C", "aucun contexte local utile", color="gray", mono=True)
    d.box(460, 116, 240, 52, "« il était une … »", "un contexte local très fort", color="aqua")
    d.note(220, "La surprise n'est pas une note qu'on donne à un mot : elle dépend de ce qu'on attendait à cet endroit.")


@schema(C6, "unites", "6.3", "Le bit est une unité, comme le mètre ; la base du logarithme la choisit",
        "Un tableau à trois lignes : le logarithme en base 2 donne des bits ; le logarithme népérien, ln, donne des "
        "nats, l'unité de PyTorch ; le logarithme en base 10 donne des bans. Une note : un bit n'est ni un fil, ni le "
        "0 ou le 1 gravé dans une puce, c'est une quantité d'information.",
        "Les trois unités mesurent la même chose, comme les centimètres et les pouces.", 220)
def c6_unites(d):
    rows = [["log₂", "le bit", "l'unité du chapitre"], ["ln (népérien)", "le nat", "celle de PyTorch"],
            ["log₁₀", "le ban", "plus rare"]]
    d.table(110, 50, ["logarithme", "unité", "où on la croise"], rows, [160, 160, 180], hl=34, color="blue", size=10)
    d.note(196, "Un bit n'est ni un fil, ni une charge électrique, ni le 0 ou le 1 d'une puce : c'est une quantité d'information.")


@schema(C6, "code_fixe", "6.5", "Avec k chiffres binaires, on numérote 2 puissance k mots",
        "Trois colonnes. Avec 1 chiffre, deux codes, 0 et 1, pour deux mots. Avec 2 chiffres, quatre codes. Avec 3 "
        "chiffres, huit codes, de 000 à 111, pour huit mots. Dessous, la règle : pour N mots, il faut le plafond de "
        "log en base 2 de N chiffres par mot.",
        "Les mots sont inventés pour l'image ; chaque chiffre de plus double le nombre de mots qu'on peut numéroter.",
        268)
def c6_code_fixe(d):
    words = ["chat", "loup", "pie", "rat", "oie", "lynx", "ours", "pic"]
    for i, k in enumerate((1, 2, 3)):
        x0 = 40 + i * 230
        d.text(x0 + 90, 48, f"{k} chiffre{'s' if k > 1 else ''} : {2 ** k} mots", size=10, weight="bold")
        for j in range(2 ** k):
            y = 62 + j * 20
            d.rect(x0 + 20, y, 70, 17, "blue", radius=3)
            d.text(x0 + 55, y + 8.5, format(j, f"0{k}b"), size=9, **MONO)
            d.text(x0 + 100, y + 8.5, words[j], size=9, ha="left")
    d.note(244, "Pour N mots : ⌈log₂ N⌉ chiffres par mot (on arrondit au-dessus).")


@schema(C6, "entropie", "6.7", "L'entropie : nulle si une issue est certaine, maximale si toutes sont égales",
        "Trois distributions sur quatre issues, en barres. À gauche, une issue certaine : l'entropie vaut 0. Au milieu, "
        "une distribution inégale : une entropie intermédiaire. À droite, quatre issues également probables : "
        "l'entropie atteint son maximum, log en base 2 du nombre d'issues.",
        "Distributions schématiques, sans valeurs : seule compte la forme, concentrée ou étalée.", 262)
def c6_entropie(d):
    shapes = [([1, 0, 0, 0], "une issue certaine", "H = 0"), ([0.55, 0.25, 0.12, 0.08], "inégale", "entre les deux"),
              ([0.25, 0.25, 0.25, 0.25], "toutes égales", "H = log₂ n, le maximum")]
    for i, (ps, title, h) in enumerate(shapes):
        x0 = 40 + i * 230
        d.text(x0 + 90, 48, title, size=10, weight="bold")
        f = Frame(d, x0 + 10, 64, 160, 120, xlim=(0, 4), ylim=(0, 1))
        f.axes()
        for k, p in enumerate(ps):
            if p:
                d.rect(f.px(k + 0.15), f.py(p), 160 / 4 * 0.7, f.py(0) - f.py(p), "blue", solid=True)
        d.text(x0 + 90, 206, h, size=10, weight="bold")
    d.note(240, "La surprise moyenne d'un tirage, ou le nombre moyen de questions oui/non pour deviner l'issue.")


@schema(C6, "cross_entropy", "6.8", "La cross-entropy : coder les données de p avec un code fait pour q",
        "Deux chaînes. En haut, les données suivent p et le code est fait pour p : le coût moyen est l'entropie H de p. "
        "En bas, les mêmes données codées avec un code fait pour une autre distribution q : le coût moyen est la "
        "cross-entropy H de p, q, jamais plus petite. À droite, en machine learning : p est la bonne réponse, q les "
        "probabilités du modèle, et la loss de l'exemple est moins le log de la probabilité donnée à la bonne classe.",
        "Schéma de principe : aucun code ne bat celui des vraies fréquences ; l'écart se paie en bits.", 262)
def c6_cross_entropy(d):
    for r, (code, cost, color) in enumerate((("code fait pour p", "H(p)", "aqua"), ("code fait pour q", "H(p, q) ≥ H(p)", "orange"))):
        y = 56 + r * 84
        d.box(20, y, 120, 48, "données", "suivent p", color="blue")
        d.arrow(144, y + 24, 176, y + 24, head=8)
        d.box(180, y, 140, 48, code, color=color)
        d.arrow(324, y + 24, 356, y + 24, head=8)
        d.box(360, y, 120, 48, "coût moyen", cost, color="pale")
    d.line(500, 44, 500, 240, color="#e0dfdb")
    d.box(514, 56, 194, 150, "en machine learning", "p : la bonne réponse\nq : les probabilités\ndu modèle\n\n"
          "loss = − log q(bonne classe)", color="yellow")
    d.note(244, "Égalité seulement si q = p : c'est pourquoi on fait coller q aux données en minimisant la cross-entropy.")
