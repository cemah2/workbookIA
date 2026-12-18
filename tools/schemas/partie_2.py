"""Schémas des fiches de schémas de la partie II : ch. 7 à 11.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : le nombre de
mises à jour du ✋ de la §8.2, le modèle qui apprend par cœur (🔮 8.12), la suite prior, vraisemblances, posterior
que reproduit 🎨 9.27 (le schéma de la §9.7 n'a que des boîtes), les ordres de grandeur de 🧮 10.9, les sophismes
nommés (✋ de la §11.4, ✏️ 11.4, 🎨 11.16 : seules les deux formes valides sont dessinées), les nombres de ✏️ 11.6 et
l'échantillon biaisé du ✋ de la §11.5.
"""

from __future__ import annotations

from schemakit import MUTED, WIDTH, schema

C7, C8, C9, C10, C11 = ("ch07_classification", "ch08_train_test", "ch09_overfitting", "ch10_neurones",
                        "ch11_raisonnement")


@schema(C7, "vocabulaire", "7.1", "Un échantillon, ses features, sa classe : le vocabulaire de la classification",
        "Un échantillon, un fruit, décrit par ses features, comme la couleur et le poids. Un classifieur lui attribue "
        "une classe prédite. À côté, le label, la classe qu'un humain a attribuée et que l'on tient pour juste, aussi "
        "appelé valeur réelle ou vérité terrain. Dessous, trois cartes : binaire, deux classes ; multiclasse, plus de "
        "deux classes ; multi-label, plusieurs classes à la fois pour un même échantillon.",
        "Les mots sont ceux de la §7.1 ; comparer la classe prédite au label, c'est ce que mesure le ch. 3.", 266)
def c7_vocabulaire(d):
    d.box(20, 50, 150, 64, "un échantillon", "un fruit", color="gray")
    d.arrow(174, 82, 206, 82, head=8)
    d.box(210, 50, 150, 64, "ses features", "couleur, poids…", color="blue")
    d.arrow(364, 82, 396, 82, head=8)
    d.box(400, 50, 130, 64, "classifieur", None, color="orange")
    d.arrow(534, 82, 566, 82, head=8)
    d.box(570, 50, 136, 64, "classe prédite", "mûr / pas mûr", color="aqua")
    d.box(400, 130, 306, 44, "le label : la classe donnée par un humain", "valeur réelle, vérité terrain", color="yellow")
    d.cards(196, 60, [("pale", "binaire", ["deux classes"]), ("pale", "multiclasse", ["plus de deux classes"]),
                      ("pale", "multi-label", ["plusieurs classes à la fois"])], x0=20, x1=700, gap=14, step=14)


@schema(C7, "oeufs", "7.3", "Plus de classes, plus de features : un œuf devient un point de R puissance 5",
        "À gauche, cinq features mesurées sur un œuf : le poids, la longueur, la couleur, la circonférence moyenne et "
        "l'heure de ponte, qui forment un point d'un espace à cinq dimensions. À droite, trois classes : fécondé, clair, "
        "et embryon mort. Dessous, la règle : en dimension d, une frontière entre régions est de dimension d moins 1.",
        "Les features et les classes sont celles de l'exemple de la fiche ; les calculs ne changent pas avec la dimension.",
        256)
def c7_oeufs(d):
    feats = ["poids", "longueur", "couleur", "circonférence moyenne", "heure de ponte"]
    d.text(140, 48, "cinq features : un point de R⁵", size=10, weight="bold")
    for i, f in enumerate(feats):
        d.box(40, 60 + i * 30, 200, 24, f, color="blue", size=9.5)
    d.arrow(250, 135, 330, 135, head=9)
    d.box(334, 108, 120, 54, "classifieur", None, color="orange")
    d.arrow(458, 135, 498, 135, head=9)
    for i, (c, s) in enumerate((("fécondé", None), ("clair", "jamais fécondé"), ("embryon mort", None))):
        d.box(502, 72 + i * 48, 200, 40, c, s, color="aqua", size=10)
    d.note(236, "En dimension d, une frontière est de dimension d − 1 : une droite dans le plan, un hyperplan au-delà.")


@schema(C8, "deux_gestes", "8.1", "Entraîner sur les exemples d'hier, évaluer sur des cas jamais vus",
        "Deux étapes. L'entraînement ajuste les paramètres du modèle aux exemples dont on dispose ; au départ, ces "
        "paramètres n'ont aucune valeur utile. L'évaluation répond à une autre question : que vaut ce modèle sur des "
        "cas qu'il ne connaît pas, comme les e-mails de demain ou une maison pas encore en vente.",
        "Les deux gestes sont indissociables ; à partir de la §8.4, la validation prend un sens précis.", 222)
def c8_deux_gestes(d):
    d.box(20, 52, 150, 60, "les exemples", "dont on dispose", color="blue")
    d.arrow(174, 82, 226, 82, head=8)
    d.text(200, 70, "entraîner", size=9, color=MUTED)
    d.box(230, 52, 160, 60, "le modèle", "des paramètres ajustés", color="orange")
    d.arrow(394, 82, 446, 82, head=8)
    d.text(420, 70, "évaluer", size=9, color=MUTED)
    d.box(450, 52, 254, 60, "des cas jamais vus", "les e-mails de demain, une maison\npas encore en vente",
          color="aqua")
    d.note(150, "Ce qui compte : la performance sur des données qui n'existaient pas pendant l'entraînement.",
           "Presque rien ici n'est propre aux réseaux de neurones : centroïde, plus proche voisin, régression.")


@schema(C8, "boucle", "8.2", "La boucle d'entraînement : prédire, comparer, corriger, recommencer",
        "Une boucle de quatre boîtes : un mini-batch d'exemples ; le modèle prédit ; on compare la prédiction au label, "
        "ce qui donne l'erreur ; l'optimiseur transforme l'erreur en correction des paramètres, puis on passe au "
        "mini-batch suivant. Autour, un cadre : une epoch est un passage complet sur les exemples d'entraînement.",
        "Schéma de principe : l'optimiseur a besoin de trois ingrédients, la réponse du modèle, la bonne réponse et les "
        "paramètres.", 262)
def c8_boucle(d):
    d.group(20, 52, 680, 170, "une epoch : un passage complet sur les exemples d'entraînement", color="gray")
    d.chain(84, [("un mini-batch", "d'exemples", "blue"), ("le modèle prédit", None, "orange"),
                 ("comparer au label", "l'erreur", "yellow"), ("l'optimiseur", "corrige les paramètres", "aqua")],
            x0=40, x1=680, h=60, gap=30)
    d.path([(605, 146), (605, 186), (115, 186), (115, 148)], head=8)
    d.text(360, 198, "mini-batch suivant", size=9, color=MUTED)


@schema(C9, "deux_echecs", "9.1", "Deux échecs : retenir trop peu, ou retenir aussi les accidents",
        "Trois cartes. L'underfitting : le modèle n'a pas retenu assez de la structure des données. Le bon réglage : la "
        "structure, sans les accidents. L'overfitting : le modèle a retenu, en plus de la structure, les accidents "
        "propres à son échantillon. Dessous, ce que le chapitre apporte : le vocabulaire, biais, variance, capacité, "
        "régularisation, et les gestes, courbes d'erreur, early stopping, choix de lambda par validation croisée.",
        "C'est le plan du chapitre : la §9.2 montre les deux échecs sur des courbes.", 254)
def c9_deux_echecs(d):
    d.cards(46, 92, [("blue", "underfitting", ["n'a pas retenu assez", "de la structure"]),
                     ("aqua", "le bon réglage", ["la structure,", "sans les accidents"]),
                     ("orange", "overfitting", ["a retenu aussi les", "accidents de l'échantillon"])], gap=16, step=16)
    d.box(20, 160, 330, 56, "le vocabulaire", "biais, variance, capacité, régularisation", color="pale")
    d.box(370, 160, 330, 56, "les gestes", "courbes d'erreur, early stopping, λ par validation", color="pale")


@schema(C9, "bayes_droite", "9.7", "Ajuster une droite à la manière bayésienne : un point après l'autre",
        "Une chaîne : un prior sur les droites, centré sur la droite horizontale ; multiplié par la vraisemblance d'un "
        "premier point, qui favorise les droites passant près de lui ; il donne un posterior. Une flèche ramène ce "
        "posterior à la place du prior pour le point suivant. Une note : chaque droite est un point du plan pente, "
        "ordonnée à l'origine.",
        "Schéma de principe en boîtes : la section facultative le dessine sur une grille de pentes et d'ordonnées.", 232)
def c9_bayes_droite(d):
    d.chain(54, [("le prior", "centré sur y = 0", "blue"), ("× la vraisemblance", "d'un point mesuré", "yellow"),
                 ("le posterior", "les droites plausibles", "orange")], x0=40, x1=680, h=60, gap=50)
    d.path([(573, 118), (573, 152), (147, 152), (147, 120)], head=9)
    d.text(WIDTH / 2, 166, "il devient le prior du point suivant", size=9, color=MUTED)
    d.note(204, "Une droite y = pente · x + ordonnée est un point du plan (pente, ordonnée) : on met à jour ce plan entier.")


@schema(C10, "brique", "10.1", "Le neurone artificiel, la brique répétée de tout réseau",
        "À gauche, un réseau : des milliers d'unités toutes bâties sur le même modèle, reliées par des poids. Une loupe "
        "isole une seule unité : ce qu'elle calcule, ce qu'elle ne peut pas calculer, comment elle apprend. À droite, "
        "des méthodes qui s'en passent : k-means, moindres carrés, arbres de décision ; et le cas où les neurones "
        "deviennent indispensables : apprendre des fonctions très générales sur des images, des sons, des textes.",
        "Comprendre une seule unité, c'est comprendre la brique de tout ce qui suit.", 256)
def c10_brique(d):
    d.network(40, 60, [3, 4, 4, 2], dx=44, dy=34, r=9, colors=["blue", "blue", "blue", "blue"])
    d.circle(128, 128, 20, "none", edge="orange", lw=2)
    d.box(226, 90, 186, 76, "un seul neurone", "ce qu'il calcule, ses limites,\nson apprentissage",
          color="orange")
    d.arrow(150, 128, 222, 128, head=8)
    d.box(430, 52, 270, 66, "sans neurone", "k-means (ch. 7), moindres carrés (ch. 9),\narbres de décision (ch. 13)",
          color="gray")
    d.box(430, 138, 270, 66, "avec des neurones", "des fonctions très générales :\nimages, sons, textes (ch. 16 à 20)",
          color="aqua")
    d.note(236, "Un réseau profond assemble des milliers ou des millions d'unités identiques.")


@schema(C10, "neurone_bio", "10.2", "Un neurone biologique : recevoir, intégrer, transmettre",
        "Une chaîne de quatre parties : les dendrites reçoivent les signaux d'autres neurones ; le corps cellulaire les "
        "intègre ; l'axone transmet un signal ; au bout, les synapses libèrent des neurotransmetteurs vers le neurone "
        "suivant, sans le toucher. Dessous, le connectome : la carte de toutes les connexions.",
        "Schéma de principe, très simplifié : le neurone artificiel n'en garde que l'idée de sommer puis de décider.",
        226)
def c10_neurone_bio(d):
    d.chain(56, [("les dendrites", "reçoivent", "blue"), ("le corps cellulaire", "intègre", "orange"),
                 ("l'axone", "transmet", "blue"), ("les synapses", "neurotransmetteurs", "aqua")], x0=20, x1=700,
            h=60, gap=30)
    d.text(WIDTH / 2, 140, "vers le neurone suivant, sans le toucher : un petit espace sépare les deux", size=9, color=MUTED)
    d.box(200, 162, 320, 44, "le connectome", "la carte de toutes les connexions", color="yellow")


@schema(C11, "trois_outils", "11.1", "Trois outils pour deux vieilles questions",
        "En haut, deux questions : qu'est-ce qu'une machine peut apprendre, et comment ? quand une conclusion tirée de "
        "données est-elle justifiée ? Dessous, trois cartes : la décomposition de Domingos, ce dont est fait un "
        "algorithme d'apprentissage ; le bandit manchot, apprendre par essais et erreurs ; déduction et induction, ce "
        "que vaut une conclusion.",
        "C'est le plan du chapitre ; la mise en bouche du notebook joue trente tirages d'un bandit à la main.", 236)
def c11_trois_outils(d):
    d.box(20, 48, 330, 46, "que peut apprendre une machine, et comment ?", color="pale", size=9.5)
    d.box(370, 48, 330, 46, "quand une conclusion est-elle justifiée ?", color="pale", size=9.5)
    d.cards(116, 100, [("blue", "Domingos", ["ce dont est fait", "un algorithme"], "§11.2"),
                       ("orange", "le bandit manchot", ["apprendre par", "essais et erreurs"], "§11.7"),
                       ("aqua", "déduction, induction", ["ce que vaut", "une conclusion"], "§11.3 à 11.6")],
            gap=16, step=16)


@schema(C11, "deduction_induction", "11.3", "Déduction et induction : certaine ou probable",
        "Un tableau à deux colonnes. Point de départ : la déduction part de prémisses tenues pour vraies, l'induction "
        "d'observations. Lien avec la conclusion : nécessaire pour la déduction, probable pour l'induction. Une "
        "nouvelle observation : elle ne change rien à une déduction valide, elle peut renverser une induction. En ML : "
        "appliquer une règle d'un côté, apprendre à partir d'exemples de l'autre.",
        "C'est le tableau de la §11.3, en raccourci.", 230)
def c11_deduction_induction(d):
    rows = [["point de départ", "des prémisses vraies", "des observations"],
            ["la conclusion est", "nécessaire", "probable"],
            ["une observation de plus", "ne change rien", "peut tout renverser"],
            ["en ML", "appliquer une règle", "apprendre des exemples"]]
    d.table(60, 48, ["", "déduction", "induction"], rows, [200, 200, 200], hl=34, color="blue", size=10)


@schema(C11, "modus", "11.4", "Deux formes valides du « si… alors… »",
        "Deux cartes. Modus ponens : si P alors Q ; P est vrai ; donc Q. Modus tollens : si P alors Q ; Q est faux ; "
        "donc P est faux. Dessous, une note : une forme valide se vérifie en manipulant des symboles, sans rien savoir "
        "du sujet ; toute autre forme se vérifie avant d'y croire.",
        "Seules les deux formes valides de la fiche sont dessinées : les autres sont à diagnostiquer dans les exercices.",
        232)
def c11_modus(d):
    d.cards(48, 128, [("aqua", "modus ponens", ["si P alors Q", "P est vrai", "", "donc Q"]),
                      ("aqua", "modus tollens", ["si P alors Q", "Q est faux", "", "donc P est faux"])],
            x0=60, x1=660, gap=40, step=18)
    d.note(200, "La validité tient à la forme : elle se vérifie sur des symboles, sans rien savoir du sujet.")


@schema(C11, "induction", "11.5", "L'induction : de l'échantillon à la population, et au cas suivant",
        "Au centre, une population, et un échantillon tiré au hasard dedans. Trois flèches pour les trois principes : la "
        "généralisation, de l'échantillon à la population ; le syllogisme statistique, de la population à un individu ; "
        "la prédiction, de l'échantillon au prochain individu observé. Une note : tous supposent un échantillon "
        "représentatif, et on sous-entend « environ » ou « probablement » dans la conclusion.",
        "Les trois principes sont ceux du tableau de la §11.5, sans ses nombres.", 262)
def c11_induction(d):
    d.circle(170, 130, 82, "blue")
    d.text(170, 72, "la population", size=10, weight="bold")
    d.circle(150, 146, 40, "orange")
    d.text(150, 146, "échantillon", size=9)
    d.box(330, 50, 370, 46, "généralisation", "de l'échantillon à la population", color="blue")
    d.box(330, 108, 370, 46, "syllogisme statistique", "de la population à un individu", color="yellow")
    d.box(330, 166, 370, 46, "prédiction", "de l'échantillon au prochain individu observé", color="aqua")
    for y in (73, 131, 189):
        d.arrow(256, 130, 326, y, head=8)
    d.note(242, "Les trois supposent un échantillon tiré au hasard, représentatif ; la conclusion est « environ ».")


@schema(C11, "combine", "11.6", "En ML, l'entraînement est une induction, la prédiction une déduction",
        "Deux étapes. L'entraînement : des exemples, par induction, donnent une règle, comme un modèle. La prédiction : "
        "la règle, plus un nouveau cas, donnent par déduction une conclusion. Une note : la règle n'est que probable, "
        "donc la conclusion n'est pas plus sûre que l'induction qui l'a produite.",
        "Schéma de principe de la §11.6 : une déduction n'est pas plus solide que ses prémisses.", 236)
def c11_combine(d):
    d.box(20, 56, 150, 56, "des exemples", None, color="blue")
    d.arrow(174, 84, 236, 84, head=8)
    d.text(205, 72, "induction", size=9, color=MUTED)
    d.box(240, 56, 150, 56, "une règle", "le modèle", color="orange")
    d.arrow(394, 84, 456, 84, head=8)
    d.text(425, 72, "déduction", size=9, color=MUTED)
    d.box(460, 56, 240, 56, "une conclusion", "pour le nouveau cas", color="aqua")
    d.box(460, 132, 240, 40, "un nouveau cas", color="pale")
    d.arrow(580, 130, 580, 116, head=8)
    d.text(130, 140, "l'entraînement", size=10, weight="bold")
    d.text(130, 156, "(probable)", size=9, color=MUTED)
    d.note(206, "La conclusion n'est pas plus sûre que la règle, et la règle n'est que probable.")
