"""Schémas des fiches de schémas de la partie 0 : 0A (Python, notebooks et outils).

La fiche 0B a une image dans chaque section : sa fiche de schémas reprend ses figures, sans ajout.
Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : pas d'opérateurs évalués (✋ de 100.2.1,
0A.1), pas de valeur par défaut partagée (✋ de 100.5.1), pas de lambdas créées dans une boucle (🔮 0A.43).
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, Frame, schema

A = "ch00a_python"


@schema(A, "types", "100.2", "Chaque valeur a un type, et le nom du type sert à convertir",
        "Cinq cartes, une par type : int, un nombre entier comme 181 ; float, un nombre à virgule comme 181.0 ; str, "
        "un texte comme le texte 181 entre guillemets ; bool, True ou False ; NoneType, la valeur None. Dessous, trois "
        "conversions : int du texte 181 donne 181, float du texte 3.5 donne 3.5, str de 181 donne le texte 181.",
        "Les valeurs sont celles de la fiche : 181 et le texte « 181 » se ressemblent à l'écran, pas pour Python.", 238)
def a_types(d):
    d.cards(44, 104, [("blue", "int", ["nombre entier", "181"]), ("blue", "float", ["nombre à virgule", "181.0"]),
                      ("orange", "str", ["texte", '"181"']), ("aqua", "bool", ["vrai ou faux", "True   False"]),
                      ("yellow", "NoneType", ["pas de valeur", "None"])], gap=10, step=20)
    d.text(WIDTH / 2, 170, "convertir : le nom du type, appelé comme une fonction", size=10, weight="bold")
    for i, (call, out) in enumerate((('int("181")', "181"), ('float("3.5")', "3.5"), ("str(181)", '"181"'))):
        x = 40 + i * 225
        d.box(x, 184, 120, 32, call, color="pale", mono=True, size=10)
        d.arrow(x + 124, 200, x + 150, 200, head=8)
        d.box(x + 154, 184, 54, 32, out, color="blue" if i < 2 else "orange", mono=True, size=10)


@schema(A, "if_elif", "100.4", "if, elif, else : on teste dans l'ordre, et le premier test vrai l'emporte",
        "Une cascade de trois tests sur la masse d'un manchot : masse inférieure à 3 500 grammes, sinon inférieure à "
        "4 500, sinon le bloc else. Chaque test vrai mène à son bloc, puis directement à la suite ; un test faux passe "
        "au suivant. À droite, la boucle for : un tour par élément ; while : un tour tant que la condition reste vraie.",
        "Les seuils sont ceux de l'exemple de la fiche ; inverser les deux premiers tests changerait le classement.", 286)
def a_if_elif(d):
    tests = [("mass < 3500 ?", '"small"'), ("mass < 4500 ?", '"medium"')]
    for i, (test, label) in enumerate(tests):
        y = 50 + i * 74
        d.box(30, y, 160, 40, test, color="yellow", mono=True, size=10)
        d.arrow(192, y + 20, 246, y + 20, head=8)
        d.text(219, y + 10, "vrai", size=9, color=MUTED)
        d.box(250, y, 120, 40, label, color="blue", mono=True, size=10)
        d.arrow(110, y + 42, 110, y + 72, head=8)
        d.text(118, y + 58, "faux", size=9, color=MUTED, ha="left")
    d.box(30, 198, 160, 40, "else", color="gray", mono=True, size=10)
    d.arrow(192, 218, 246, 218, head=8)
    d.box(250, 198, 120, 40, '"large"', color="blue", mono=True, size=10)
    d.path([(372, 70), (400, 70), (400, 258), (310, 258)], head=8)
    d.line(372, 144, 400, 144, color=MUTED)
    d.line(372, 218, 400, 218, color=MUTED)
    d.text(300, 266, "la suite du programme", size=9, color=MUTED, ha="right")
    d.line(440, 44, 440, 270, color="#e0dfdb")
    d.box(462, 54, 230, 72, "for x in séquence", "un tour par élément :\nliste, chaîne, range, dict", color="aqua",
          mono=False)
    d.box(462, 150, 230, 72, "while condition", "un tour tant que la condition\nreste vraie (nombre de tours inconnu)",
          color="orange")
    d.text(577, 244, "break : sortir · continue : tour suivant", size=9, color=MUTED)


@schema(A, "fonction", "100.5", "Une fonction : des arguments entrent, un résultat sort, le reste reste local",
        "À gauche, l'appel kg(3750, decimals=3). Ses deux arguments se rangent dans les paramètres mass_g et decimals "
        "de la fonction ; decimals a une valeur par défaut, 1, utilisée si on l'omet. Au milieu, le corps de la "
        "fonction, dans un cadre « portée locale » : ses variables n'existent que pendant l'appel. À droite, return "
        "renvoie une valeur, qui remplace l'appel.",
        "La fonction est celle de la fiche ; ce qui est créé dans le cadre disparaît à la fin de l'appel.", 250)
def a_fonction(d):
    d.box(20, 60, 170, 46, "kg(3750, decimals=3)", "l'appel", color="orange", mono=True, size=10)
    d.arrow(194, 70, 236, 70, head=8)
    d.arrow(194, 96, 236, 120, head=8)
    d.group(240, 44, 300, 156, "portée locale : le temps de l'appel", color="blue")
    d.box(254, 56, 272, 32, "mass_g = 3750", color="blue", mono=True, size=10)
    d.box(254, 104, 272, 32, "decimals = 3   (défaut : 1)", color="blue", mono=True, size=10)
    d.box(254, 152, 272, 32, "return round(mass_g / 1000, decimals)", color="pale", mono=True, size=9)
    d.arrow(544, 168, 586, 168, head=8)
    d.box(590, 148, 116, 40, "une valeur", "remplace l'appel", color="aqua")
    d.note(226, "Les paramètres et les variables du corps sont locaux : ils ne touchent pas les variables du même nom au-dehors.")


@schema(A, "exceptions", "100.6", "Lever une exception dans la fonction, la rattraper à l'appel",
        "En haut, une fonction qui reçoit une liste vide refuse l'entrée avec raise ValueError et un message. "
        "L'exception remonte vers l'appel. En bas, deux chemins dans un bloc try : si rien ne se passe, le résultat est "
        "utilisé et le bloc except est sauté ; si une ValueError arrive, le bloc except s'exécute, et le programme "
        "continue. Une note rappelle de lire un traceback par sa dernière ligne.",
        "Schéma de principe : raise refuse une entrée invalide avec un message clair, plutôt qu'un résultat faux.", 270)
def a_exceptions(d):
    d.box(30, 46, 300, 58, "dans la fonction", "if not values: raise ValueError(\"liste vide\")", color="orange")
    d.arrow(180, 106, 180, 132, head=8)
    d.text(190, 119, "l'exception remonte", size=9, color=MUTED, ha="left")
    d.code(30, 136, ["try:", "    m = mean(values)", "except ValueError as err:", "    print(err)"], w=300, step=17,
           size=9.5)
    d.box(380, 56, 310, 40, "tout va bien", "le bloc except est sauté", color="aqua")
    d.box(380, 116, 310, 40, "ValueError levée", "le bloc except s'exécute, puis la suite", color="yellow")
    d.box(380, 176, 310, 40, "une autre exception", "pas rattrapée : arrêt et traceback", color="red")
    d.arrow(334, 160, 376, 76, head=8)
    d.arrow(334, 170, 376, 136, head=8)
    d.arrow(334, 180, 376, 196, head=8)
    d.note(250, "Un traceback se lit par sa dernière ligne : le type d'erreur et son message, puis on remonte vers ton code.")


@schema(A, "classe", "100.7", "Une classe est un plan ; chaque objet en est un exemplaire",
        "En haut, la classe Penguin, avec __init__ qui range l'espèce et la masse dans self, et une méthode. Deux "
        "flèches mènent à deux objets fabriqués selon ce plan, chacun avec ses propres attributs. En bas, l'héritage : "
        "Centerer hérite de Transformer et récupère fit_transform sans l'écrire, comme tous les estimateurs de "
        "scikit-learn partagent fit et transform.",
        "Les noms sont ceux de la fiche, le second objet est choisi pour l'image : un objet garde ses attributs, la "
        "classe garde le code commun.", 284)
def a_classe(d):
    d.box(30, 46, 250, 76, "class Penguin", "__init__(self, species, mass)\nune méthode : self.kg()", color="blue",
          mono=False)
    d.arrow(160, 124, 90, 156, head=8)
    d.arrow(160, 124, 250, 156, head=8)
    d.box(4, 158, 162, 50, 'Penguin("Adelie", 3750)', color="aqua", mono=True, size=9)
    d.box(172, 158, 162, 50, 'Penguin("Gentoo", 5076)', color="aqua", mono=True, size=9)
    d.text(160, 226, "deux objets, deux jeux d'attributs", size=9, color=MUTED)
    d.line(340, 44, 340, 270, color="#e0dfdb")
    d.box(400, 50, 260, 56, "class Transformer", "fit, transform, fit_transform", color="orange", mono=False)
    d.arrow(530, 150, 530, 110, head=9)
    d.text(540, 128, "hérite de", size=9, color=MUTED, ha="left")
    d.box(400, 152, 260, 56, "class Centerer(Transformer)", "redéfinit fit et transform", color="orange", mono=False)
    d.text(530, 230, "fit_transform est hérité : écrit une fois,", size=9, color=MUTED)
    d.text(530, 246, "partagé par tous, comme dans scikit-learn", size=9, color=MUTED)


@schema(A, "matplotlib", "100.10", "Une figure contient des axes ; chaque axe reçoit son graphique",
        "Un grand cadre, la figure, créé par plt.subplots(1, 3). Il contient trois axes côte à côte : ax.plot trace "
        "une courbe, ax.scatter un nuage de points, ax.hist un histogramme. Chaque axe a son titre et ses "
        "axes nommés ; la légende n'apparaît que s'il y a plusieurs séries.",
        "Les tracés sont schématiques, sans données : seule compte la place de chaque appel.", 262)
def a_matplotlib(d):
    d.group(20, 52, 680, 184, "fig, axes = plt.subplots(1, 3)  : la figure, la page", color="gray")
    names = ["axes[0].plot(x, y)", "axes[1].scatter(x, y)", "axes[2].hist(x)"]
    for i, name in enumerate(names):
        x0 = 40 + i * 222
        f = Frame(d, x0 + 18, 92, 168, 100, xlim=(0, 10), ylim=(0, 10))
        d.rect(x0, 70, 204, 152, "white", edge="gray", radius=6, lw=1.0)
        f.axes()
        if i == 0:
            f.curve([0, 2, 4, 6, 8, 10], [1, 3, 4.5, 6.5, 7.2, 8.5], color="blue")
        elif i == 1:
            for px, py in ((1, 2), (2, 4), (3, 3), (4, 6), (5, 5), (6, 7), (7, 6.5), (8, 8.5), (9, 8)):
                f.dot(px, py, color="blue", r=3.2)
        else:
            for k, h in enumerate((2, 5, 8, 6, 3)):
                d.rect(f.px(1 + k * 1.8), f.py(h), 168 * 1.6 / 10, f.py(0) - f.py(h), "blue", solid=True)
        d.text(x0 + 102, 82, name, size=9, **MONO)
        d.text(x0 + 102, 208, "un axe : titre, axes nommés", size=9, color=MUTED)
    d.note(250, "fig est la page ; chaque ax est un panneau : on lui donne un titre (set_title) et nomme ses axes.")


@schema(A, "git", "100.11", "git : modifier, ajouter, enregistrer, partager",
        "Quatre boîtes en ligne : le dossier de travail, la zone de préparation, l'historique local, GitHub. git add "
        "mène du dossier à la préparation, git commit de la préparation à l'historique, git push de l'historique vers "
        "GitHub, et git pull ramène les commits de GitHub. Dessous, git status dit où en est chaque fichier, et le "
        "fichier .gitignore liste ce qui ne doit jamais entrer.",
        "Un commit est une photo du projet avec un message ; push et pull synchronisent avec GitHub.", 232)
def a_git(d):
    centres, w = d.chain(58, [("le dossier", "tes fichiers", "gray"), ("la préparation", "ce qui partira", "yellow"),
                              ("l'historique", "tes commits", "blue"), ("GitHub", "le dépôt distant", "aqua")],
                         x0=14, x1=706, h=56, gap=84, arrows=False)
    for (a, b), label in zip(zip(centres, centres[1:]), ("git add", "git commit", "git push")):
        d.arrow(a + w / 2 + 4, 76, b - w / 2 - 4, 76, head=8)
        d.text((a + b) / 2, 64, label, size=9, **MONO)
    d.path([(centres[3], 116), (centres[3], 140), (centres[2], 140), (centres[2], 118)], head=8)
    d.text((centres[2] + centres[3]) / 2, 152, "git pull", size=9, **MONO)
    d.box(40, 176, 300, 40, "git status", "où en est chaque fichier ?", color="pale", mono=True)
    d.box(380, 176, 300, 40, ".gitignore", "jamais dans git : données lourdes, secrets", color="red", mono=True)


@schema(A, "mylearn", "100.11", "mylearn : ton code entre le squelette et les tests",
        "Trois boîtes. Le stub, un squelette copié dans mon_travail, avec signatures, docstrings et raise "
        "NotImplementedError. Ton code, qui remplace chaque raise. Les tests pytest, qui comparent ta fonction à un "
        "oracle : NumPy, SciPy, scikit-learn ou PyTorch. Une flèche de retour : un test rouge renvoie à ton code ; la "
        "référence de solutions sert si tu sautes un chapitre.",
        "Un test ne montre pas la solution : il compare ta réponse à celle d'une bibliothèque de confiance.", 226)
def a_mylearn(d):
    d.chain(56, [("le stub", "signatures, docstrings", "gray"), ("ton code", "remplace chaque raise", "orange"),
                 ("pytest", "compare à un oracle", "blue")], x0=30, x1=560, h=58, gap=46)
    d.box(590, 56, 110, 58, "vert", "c'est fini", color="green")
    d.arrow(564, 85, 586, 85, head=8)
    d.path([(473, 118), (473, 150), (295, 150), (295, 118)], color="red", head=8)
    d.text(384, 162, "rouge : la première ligne dit ce qui était attendu", size=9, color=MUTED)
    d.note(204, "L'oracle vient de NumPy, SciPy, scikit-learn ou PyTorch, jamais d'une autre de tes fonctions.")
