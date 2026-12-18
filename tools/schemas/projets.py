"""Schémas des fiches de schémas des projets (``projets/<dossier>/SCHEMAS.md``).

Rubriques, dans l'ordre de la fiche : ``mission`` (ce qu'on te demande), ``protocole`` (comment travailler sans te
tromper), ``idees`` (les idées clés), ``deroule`` (les étapes et leur durée), ``grille`` (ce qui sera noté).

Ces schémas ne reprennent que le cahier des charges (``README.md``) et la grille : jamais un résultat, une valeur
vérifiée ni un choix de la solution de référence ; devant une mesure, une case « ? ». Les seuls nombres sont ceux du
cahier des charges : tailles des données, durées, points, seuils exigés par la grille.
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, schema

MP1, MP2, MP3 = "projets/partie_1_detecteur_langue", "projets/partie_2_california_validation", "projets/partie_3_revenus"
MP4, MP5, MP6 = "projets/partie_4_mini_framework", "projets/partie_5_classifieur_cifar10", "projets/partie_6_generatif"
PF = "projets/projet_final"


# ── aides communes ─────────────────────────────────────────────────────────────────────────────────────────────

def mission(d, items, note=None):
    """Trois ou quatre cartes : (couleur, titre, lignes)."""
    d.cards(44, 124, items, gap=12, step=17)
    if note:
        d.note(194, note)


def deroule(d, steps, unit="min"):
    """Une ligne par étape : son identifiant, ce qu'on y fait, une barre proportionnelle à sa durée."""
    longest = max(m for _, _, m in steps)
    for i, (key, what, minutes) in enumerate(steps):
        y = 46 + i * 26
        d.text(16, y + 10, key, size=9.5, weight="bold", ha="left", **MONO)
        d.text(84, y + 10, what, size=9.5, ha="left")
        w = 190 * minutes / longest
        d.rect(470, y + 1, w, 18, "blue", radius=3)
        hours, rest = int(minutes), round((minutes - int(minutes)) * 60)
        label = f"{minutes} {unit}" if unit != "h" else f"{hours} h" + (f" {rest:02d}" if rest else "")
        d.text(470 + w + 6, y + 10, label, size=9, color=MUTED, ha="left")


def grille(d, criteria, total=20):
    """Une barre par critère, longue comme ses points ; la somme fait ``total``."""
    biggest = max(p for _, p in criteria)
    for i, (name, points) in enumerate(criteria):
        y = 46 + i * 26
        d.text(16, y + 10, name, size=9.5, ha="left")
        w = 240 * points / biggest
        d.rect(400, y + 1, w, 18, "orange", radius=3)
        d.text(400 + w + 6, y + 10, f"{points:g}".replace(".", ",") + " pt", size=9, color=MUTED, ha="left")
    y = 46 + len(criteria) * 26 + 8
    d.line(16, y, WIDTH - 16, y, color="#d8d7d3")
    d.text(16, y + 14, f"total : {total} points", size=10, weight="bold", ha="left")


def height(n, extra=40):
    return 50 + n * 26 + extra


# ═══════════════════════════════════════════════════ MP1 ════════════════════════════════════════════════════════

@schema(MP1, "mission", "mission", "MP1 : un détecteur de langue anglais ou français, évalué en professionnel",
        "Quatre cartes. Le problème : dire si un court extrait est en anglais ou en français, avec une probabilité "
        "honnête. Les données : deux romans, Holmes en anglais et Verne en français, découpés en extraits de 5 à 200 "
        "caractères. La méthode imposée : un Naïve Bayes sur les lettres, avec mylearn, sans bibliothèque de machine "
        "learning. L'évaluation : sur 20, avec la grille.",
        "D'après le tableau d'en-tête du cahier des charges.", 230)
def mp1_mission(d):
    mission(d, [("blue", "le problème", ["anglais ou français ?", "avec une probabilité", "honnête"]),
                ("gray", "les données", ["Holmes et Verne,", "extraits de 5 à", "200 caractères"]),
                ("orange", "la méthode imposée", ["Naïve Bayes sur", "les lettres, avec", "mylearn"]),
                ("aqua", "à la fin", ["un module testé,", "un notebook, deux", "figures, un README"])],
            "Un service client veut router des messages souvent très courts vers la bonne équipe.")


@schema(MP1, "decoupage", "protocole", "Découper par chapitres : chaque chapitre dans un seul ensemble",
        "Les chapitres des deux romans sont répartis en trois ensembles disjoints : entraînement, validation et test. "
        "Les extraits sont tirés ensuite, dans chaque ensemble, avec des graines imposées. Le test ne sert qu'à la "
        "mesure finale. Dessous, les contraintes : pas de bibliothèque de machine learning pour le modèle, un module "
        "testé, un notebook qui tourne en moins de 10 minutes.",
        "C'est le découpage et les contraintes du cahier des charges ; pourquoi par chapitres, c'est à toi de l'écrire.",
        256)
def mp1_decoupage(d):
    d.box(20, 50, 150, 70, "les chapitres", "des deux romans", color="gray")
    for i, (name, sub, c) in enumerate((("entraînement", "apprendre", "blue"), ("validation", "régler", "yellow"),
                                        ("test", "mesurer à la fin", "red"))):
        y = 38 + i * 32
        d.arrow(174, 85, 236, y + 13, head=7)
        d.box(240, y, 170, 28, f"{name} : {sub}", color=c, size=9.5)
    d.arrow(414, 85, 450, 85, head=8)
    d.box(454, 58, 250, 54, "puis les extraits", "tirés dans chaque ensemble", color="pale", size=10)
    d.cards(150, 70, [("gray", "NumPy et mylearn", ["scikit-learn ne sert", "qu'à vérifier"]),
                      ("gray", "langid.py testé", ["le notebook l'appelle"]),
                      ("gray", "reproductible", ["graines fixées,", "moins de 10 minutes"])], gap=14, step=16)


@schema(MP1, "modele", "idees", "Le modèle : des lettres, une log-vraisemblance, la règle de Bayes",
        "Une chaîne : les fréquences des lettres de chaque langue, lissées pour qu'aucune lettre n'ait une probabilité "
        "nulle ; la log-vraisemblance d'un extrait, la somme des logarithmes des probabilités de ses lettres ; la règle "
        "de Bayes avec un prior, en log-sum-exp ; une probabilité par langue, dont la température se règle sur la "
        "validation.",
        "C'est le modèle imposé du cahier des charges.", 236)
def mp1_modele(d):
    d.chain(50, [("les lettres", "fréquences lissées", "blue"), ("log-vraisemblance", "somme de logs", "blue"),
                 ("Bayes + prior", "log-sum-exp", "orange"), ("une probabilité", "par langue", "aqua")],
            x0=14, x1=706, h=60, gap=26)
    d.box(160, 140, 400, 44, "la température : réglée sur la validation, jamais sur le test", color="yellow", size=10)
    d.note(214, "Tout le travail est dans la qualité de ces probabilités, et dans la façon de les mesurer.")


@schema(MP1, "longueur", "idees", "Mesurer selon la longueur de l'extrait, avec des intervalles",
        "Un repère vide : en abscisse, la longueur de l'extrait, de 5 à 200 caractères ; en ordonnée, l'accuracy et la "
        "ROC-AUC. À chaque longueur, un point d'interrogation entouré d'une barre d'intervalle bootstrap : ces scores "
        "sont à mesurer. À droite, ce qu'on y ajoute : la matrice de confusion d'une longueur courte, et un diagramme "
        "de fiabilité avant et après la température.",
        "Les « ? » sont à remplir : aucun résultat n'est donné ici.", 250)
def mp1_longueur(d):
    d.line(60, 200, 420, 200, color="#b8bec4")
    d.line(60, 50, 60, 200, color="#b8bec4")
    d.text(420, 230, "longueur (caractères)", size=9, color=MUTED, ha="right")
    d.text(66, 46, "accuracy, ROC-AUC", size=9, color=MUTED, ha="left")
    for i, n in enumerate((5, 10, 20, 50, 100, 200)):
        x = 90 + i * 60
        d.text(x, 212, str(n), size=9, color=MUTED)
        d.line(x, 105, x, 145, color="#b8b6b0", lw=1.4)
        d.text(x, 125, "?", size=12, weight="bold", color="#c62828")
    d.box(460, 56, 246, 50, "matrice de confusion", "d'une longueur courte", color="pale", size=10)
    d.box(460, 120, 246, 50, "fiabilité et Brier", "avant et après la température", color="pale", size=10)
    d.text(583, 196, "chaque score avec son intervalle", size=9, color=MUTED)


@schema(MP1, "etapes", "deroule", "Sept étapes, environ 7 h 30 de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP1.1 cadrer et découper, 45 minutes ; MP1.2 "
        "explorer, 60 ; MP1.3 modéliser, 90 ; MP1.4 évaluer selon la longueur, 60 ; MP1.5 quantifier l'incertitude, 45 ; "
        "MP1.6 calibrer, 75 ; MP1.7 emballer, 75.",
        "Les durées du tableau des étapes ; chaque étape finit par des garde-fous ✅ ou ❌.", height(7))
def mp1_etapes(d):
    deroule(d, [("MP1.1", "cadrer, découper les chapitres", 45), ("MP1.2", "explorer : lettres, entropies", 60),
                ("MP1.3", "modéliser : lissage, Bayes", 90), ("MP1.4", "évaluer selon la longueur", 60),
                ("MP1.5", "intervalles bootstrap", 45), ("MP1.6", "calibrer : température, prior", 75),
                ("MP1.7", "emballer : tests, README", 75)])


@schema(MP1, "grille", "grille", "La grille de MP1 : 20 points sur sept critères",
        "Une barre par critère, longue comme ses points : découpage sans fuite, 2 ; modèle correct, 4 ; évaluation "
        "complète selon la longueur, 4 ; incertitude, 2 ; calibration, 3 ; code professionnel, 3 ; README de "
        "portfolio, 2.",
        "La grille du cahier des charges, sans le détail des demi-points.", height(7))
def mp1_grille(d):
    grille(d, [("découpage sans fuite, justifié", 2), ("modèle correct", 4), ("évaluation selon la longueur", 4),
               ("incertitude : intervalles", 2), ("calibration", 3), ("code professionnel", 3),
               ("README de portfolio", 2)])


# ═══════════════════════════════════════════════════ MP2 ════════════════════════════════════════════════════════

@schema(MP2, "mission", "mission", "MP2 : prédire le prix d'un district, et dire avec quelle erreur",
        "Quatre cartes. Le problème : la valeur médiane des logements d'un district californien, avec une erreur "
        "honnête. Les données : California Housing, 20 640 districts, 8 mesures, une cible plafonnée. La méthode "
        "imposée : des modèles linéaires de mylearn, des features polynomiales, des zones par k-means. Le cœur du "
        "projet : le protocole.",
        "D'après le tableau d'en-tête du cahier des charges.", 230)
def mp2_mission(d):
    mission(d, [("blue", "le problème", ["la valeur médiane", "d'un district,", "avec son erreur"]),
                ("gray", "les données", ["20 640 districts,", "8 mesures, une", "cible plafonnée"]),
                ("orange", "la méthode imposée", ["moindres carrés,", "Ridge, Lasso, zones", "k-means : mylearn"]),
                ("red", "le cœur", ["un protocole", "d'évaluation", "honnête"])],
            "Un bureau d'études veut repérer les quartiers dont le prix s'écarte de ce qu'annoncent leurs mesures.")


@schema(MP2, "coffre", "protocole", "Le test dans un coffre : tiré d'abord, commité seul, ouvert une fois",
        "Une frise. D'abord, tirer 20 % des districts comme test, graine 2026, et commiter test_indices.npy seul, avant "
        "toute exploration. Ensuite, le coffre ne rend que l'entraînement : toutes les décisions se prennent en "
        "validation croisée à 5 folds, les mêmes pour tous les modèles, avec la règle d'une erreur type. Enfin, à "
        "l'étape MP2.6, le coffre s'ouvre une seule fois, et le score du test vient avec un intervalle bootstrap.",
        "C'est le protocole du cahier des charges ; chaque ouverture est inscrite dans vault.json.", 262)
def mp2_coffre(d):
    d.chain(52, [("tirer le test", "20 %, graine 2026", "red"), ("commiter seul", "test_indices.npy", "red"),
                 ("décider en CV", "5 folds, les mêmes", "blue"), ("ouvrir une fois", "étape MP2.6", "red")],
            x0=14, x1=706, h=58, gap=24)
    d.box(190, 138, 340, 50, "la règle d'une erreur type", "le plus simple dans une erreur type du meilleur",
          color="yellow", size=10)
    d.box(190, 200, 340, 40, "le score du test : ? ± intervalle bootstrap", color="pale", size=10)


@schema(MP2, "chaine", "idees", "Une chaîne de six étapes, toutes apprises dans fit",
        "Six boîtes en chaîne : des bornes, les percentiles 1 et 99 de l'entraînement ; des z-scores ; des features "
        "polynomiales ; au besoin des zones par k-means sur la latitude et la longitude ; un second z-score ; un modèle "
        "linéaire, moindres carrés, Ridge ou Lasso. Une accolade dit que tout s'apprend sur les seules lignes "
        "d'entraînement, et se refait dans chaque fold.",
        "La chaîne imposée du cahier des charges ; le degré, α et le nombre de zones sont à choisir par toi.", 236)
def mp2_chaine(d):
    d.chain(50, [("bornes", "p1 et p99", "blue"), ("z-scores", None, "blue"), ("polynômes", "degré ?", "blue"),
                 ("zones", "k-means, k ?", "orange"), ("z-score", "toutes", "blue"), ("linéaire", "Ridge, Lasso, α ?", "aqua")],
            x0=10, x1=710, h=58, gap=14)
    d.line(10, 124, 710, 124, color="blue", lw=2)
    d.text(WIDTH / 2, 140, "tout s'apprend dans fit, sur les lignes d'entraînement, et se refait dans chaque fold",
           size=9.5, weight="bold")
    d.note(204, "Les « ? » se choisissent par validation croisée, avec leur incertitude.")


@schema(MP2, "etapes", "deroule", "Sept étapes, environ 9 heures de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP2.1 cadrer et geler le test, 60 minutes ; "
        "MP2.2 baseline et moindres carrés, 60 ; MP2.3 polynômes, Ridge et Lasso, 120 ; MP2.4 zones, 90 ; MP2.5 "
        "diagnostiquer, 90 ; MP2.6 ouvrir le coffre, 45 ; MP2.7 emballer, 75.",
        "Les durées du tableau des étapes.", height(7))
def mp2_etapes(d):
    deroule(d, [("MP2.1", "cadrer, geler le test, explorer", 60), ("MP2.2", "baseline naïve, moindres carrés", 60),
                ("MP2.3", "polynômes, Ridge, Lasso", 120), ("MP2.4", "zones par k-means", 90),
                ("MP2.5", "diagnostiquer : biais, variance", 90), ("MP2.6", "ouvrir le coffre une fois", 45),
                ("MP2.7", "emballer : tests, README", 75)])


@schema(MP2, "grille", "grille", "La grille de MP2 : 20 points sur sept critères",
        "Une barre par critère, longue comme ses points : protocole sans fuite, 4 ; modèles mylearn vérifiés et "
        "baseline, 3 ; hyperparamètres par validation croisée, 3 ; zones justifiées, 2 ; diagnostic biais-variance, 3 ; "
        "README, figures, limites et équité, 3 ; reproductibilité, 2.",
        "La grille du cahier des charges, sans le détail des demi-points.", height(7))
def mp2_grille(d):
    grille(d, [("protocole sans fuite", 4), ("modèles mylearn vérifiés, baseline", 3),
               ("hyperparamètres par CV, incertitude", 3), ("zones k-means justifiées", 2),
               ("diagnostic biais-variance", 3), ("README, limites, équité", 3), ("reproductibilité", 2)])


# ═══════════════════════════════════════════════════ MP3 ════════════════════════════════════════════════════════

@schema(MP3, "mission", "mission", "MP3 : prédire un revenu, et dire pour qui le modèle se trompe",
        "Quatre cartes. Le problème : le revenu annuel d'une personne dépasse-t-il 50 000 dollars, et pour qui le modèle "
        "se trompe-t-il. Les données : Adult, recensement de 1994, 48 842 personnes, 14 colonnes mixtes, des valeurs "
        "manquantes. La méthode imposée : un Pipeline scikit-learn par modèle. En plus : un audit d'équité et un pitch "
        "de trois minutes.",
        "D'après le tableau d'en-tête du cahier des charges ; un modèle de 1994 ne dit rien des revenus d'aujourd'hui.",
        230)
def mp3_mission(d):
    mission(d, [("blue", "le problème", ["plus de 50 000 $ ?", "et pour qui le", "modèle se trompe"]),
                ("gray", "les données", ["Adult (1994) :", "48 842 personnes,", "14 colonnes mixtes"]),
                ("orange", "la méthode imposée", ["un Pipeline", "scikit-learn", "par modèle"]),
                ("aqua", "en plus", ["un audit d'équité,", "une model card,", "un pitch de 3 min"])])


@schema(MP3, "protocole", "protocole", "Le protocole de MP3 : tout est annoncé avant de comparer",
        "Une frise de six points : un test stratifié de 20 %, commité seul avant toute exploration ; des comparaisons en "
        "validation croisée stratifiée à 5 folds, les mêmes pour tous ; un score de décision annoncé d'avance, la "
        "PR-AUC ; une recherche au hasard pour le gradient boosting, avec une règle annoncée ; un seuil choisi sur les "
        "prédictions hors fold ; le coffre ouvert une fois, à l'étape MP3.6.",
        "C'est le protocole du cahier des charges.", 270)
def mp3_protocole(d):
    items = (("1", "test stratifié", "20 %, commité seul", "red"), ("2", "CV stratifiée", "5 folds, les mêmes", "blue"),
             ("3", "score annoncé", "PR-AUC (et ROC-AUC)", "yellow"), ("4", "recherche au hasard", "règle annoncée", "blue"),
             ("5", "le seuil", "sur le hors fold", "yellow"), ("6", "le coffre", "ouvert une fois", "red"))
    for i, (k, t, s, c) in enumerate(items):
        x = 20 + (i % 3) * 232
        y = 50 + (i // 3) * 96
        d.box(x, y, 216, 70, f"{k}. {t}", s, color=c, size=10)
    d.note(252, "Le seuil et les hyperparamètres ne regardent jamais le test.")


@schema(MP3, "pipeline", "idees", "Un seul Pipeline par modèle, réentraîné dans chaque fold",
        "Un ColumnTransformer écarte deux colonnes et prépare les autres de deux façons : one-hot, avec médiane, "
        "standardisation et une catégorie missing, pour les modèles des chapitres 13 et 14 ; ordinal, avec les "
        "catégories natives, pour le gradient boosting. Puis le modèle : DummyClassifier, régression logistique, au "
        "moins quatre classifieurs de trois familles, et HistGradientBoosting. C'est le même objet qu'on sauvegarde à "
        "la fin.",
        "La structure imposée par le cahier des charges ; quel modèle retenir est à décider par toi.", 262)
def mp3_pipeline(d):
    d.group(14, 40, 692, 170, "un Pipeline", color="blue")
    d.box(30, 70, 200, 54, "ColumnTransformer", "écarte fnlwgt, education", color="yellow", size=10)
    d.box(260, 60, 200, 40, "« onehot »", "médiane, z-score, missing", color="pale", size=9.5)
    d.box(260, 110, 200, 40, "« ordinal »", "catégories natives", color="pale", size=9.5)
    d.arrow(234, 97, 256, 80, head=6)
    d.arrow(234, 97, 256, 130, head=6)
    d.box(500, 54, 196, 46, "Dummy, logistique,", "4 modèles, 3 familles", color="orange", size=9.5)
    d.box(500, 112, 196, 46, "HistGradientBoosting", "recherche au hasard", color="orange", size=9.5)
    d.arrow(464, 80, 496, 77, head=6)
    d.arrow(464, 130, 496, 135, head=6)
    d.text(WIDTH / 2, 186, "le même objet : validé dans chaque fold, puis sauvegardé (model.joblib)", size=9.5,
           color=MUTED)
    d.note(238, "Le choix du modèle et de ses réglages se fait sur les folds : c'est à toi de le faire.")


@schema(MP3, "audit", "idees", "L'audit par sous-groupe : des taux à mesurer, groupe par groupe",
        "Un tableau à remplir : en lignes, des sous-groupes par sexe et par âge ; en colonnes, l'effectif, la prévalence, "
        "le taux de sélection, le TPR et le FPR. Toutes les cases contiennent un point d'interrogation. Dessous, ce qui "
        "s'y ajoute : le retrait de sex et de relationship mesuré sur les folds, et l'importance par permutation.",
        "Un gabarit vide : aucune valeur n'est donnée ici.", 252)
def mp3_audit(d):
    d.table(40, 46, ["sous-groupe", "effectif", "prévalence", "sélection", "TPR", "FPR"],
            [["sexe : A", "?", "?", "?", "?", "?"], ["sexe : B", "?", "?", "?", "?", "?"],
             ["âge : tranche 1", "?", "?", "?", "?", "?"], ["…", "", "", "", "", ""]],
            [150, 90, 100, 100, 90, 90], hl=28, color="yellow")
    d.note(214, "Puis : retirer sex et relationship (sur les folds), et l'importance par permutation.")


@schema(MP3, "etapes", "deroule", "Huit étapes, environ 7 heures 10 de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP3.1 cadrer et geler le test, 45 minutes ; "
        "MP3.2 explorer, 60 ; MP3.3 Pipeline et baselines, 45 ; MP3.4 quatre classifieurs, 60 ; MP3.5 gradient "
        "boosting, 60 ; MP3.6 seuil et coffre, 40 ; MP3.7 audit, 60 ; MP3.8 livrer, 60.",
        "Les durées du tableau des étapes.", height(8))
def mp3_etapes(d):
    deroule(d, [("MP3.1", "cadrer, test stratifié commité", 45), ("MP3.2", "explorer l'entraînement", 60),
                ("MP3.3", "Pipeline et baselines", 45), ("MP3.4", "quatre classifieurs, 3 familles", 60),
                ("MP3.5", "gradient boosting, recherche", 60), ("MP3.6", "seuil hors fold, coffre", 40),
                ("MP3.7", "audit par sous-groupe", 60), ("MP3.8", "tests, cartes, pitch", 60)])


@schema(MP3, "grille", "grille", "La grille de MP3 : 20 points sur huit critères",
        "Une barre par critère, longue comme ses points : Pipeline unique sans fuite, 4 ; baseline et comparaison "
        "honnête, 3 ; gradient boosting réglé, 3 ; métriques adaptées au déséquilibre et seuil, 3 ; audit par "
        "sous-groupe, 3 ; reproductibilité, 2 ; README, model card et data card, 1 ; pitch de trois minutes, 1.",
        "La grille du cahier des charges, sans le détail des demi-points.", height(8))
def mp3_grille(d):
    grille(d, [("Pipeline unique sans fuite", 4), ("baseline, comparaison honnête", 3),
               ("gradient boosting réglé", 3), ("métriques du déséquilibre, seuil", 3), ("audit par sous-groupe", 3),
               ("reproductibilité", 2), ("README, model card, data card", 1), ("pitch de 3 minutes", 1)])


# ═══════════════════════════════════════════════════ MP4 ════════════════════════════════════════════════════════

@schema(MP4, "mission", "mission", "MP4 : un mini-framework en NumPy, validé contre PyTorch",
        "Quatre cartes. Le problème : construire en NumPy les briques d'un framework, couches, conteneur, losses, "
        "boucle, et prouver qu'elles sont justes. Les données : deux demi-lunes pour la mise au point, puis "
        "Fashion-MNIST. La méthode imposée : NumPy dans minifw, à partir de mylearn ; PyTorch seulement comme oracle. "
        "La preuve : des tests d'équivalence à l'arrondi près.",
        "D'après le tableau d'en-tête du cahier des charges.", 230)
def mp4_mission(d):
    mission(d, [("blue", "le problème", ["les briques d'un", "framework, en", "NumPy"]),
                ("gray", "les données", ["deux demi-lunes,", "puis Fashion-MNIST"]),
                ("orange", "la méthode imposée", ["NumPy et mylearn", "dans minifw ;", "PyTorch : l'oracle"]),
                ("aqua", "la preuve", ["des tests", "d'équivalence", "en float64"])])


@schema(MP4, "protocole", "protocole", "Le protocole de MP4 : prouver, puis mesurer",
        "Une frise de cinq points : les tests d'abord, chaque couche, la loss, le réseau et un pas d'AdamW comparés à "
        "PyTorch en float64 ; un entraînement de deux epochs identique à son jumeau PyTorch ; Fashion-MNIST, 50 000 "
        "images pour apprendre, 10 000 pour la validation, tous les choix sur la validation ; le test ouvert une seule "
        "fois ; les graines écrites, par np.random.default_rng.",
        "C'est le protocole du cahier des charges ; chaque ouverture du test est inscrite dans test_log.json.", 236)
def mp4_protocole(d):
    d.chain(50, [("les tests", "contre PyTorch", "blue"), ("deux epochs", "identiques", "blue"),
                 ("la validation", "50 000 / 10 000", "yellow"), ("le test", "une fois", "red"),
                 ("les graines", "default_rng", "gray")], x0=14, x1=706, h=60, gap=18)
    d.note(150, "float64 partout dans minifw : c'est ce qui rend la comparaison exacte.")
    d.note(178, "Tes tests doivent aussi attraper des erreurs : des mutants volontaires.")


@schema(MP4, "architecture", "idees", "minifw en quatre modules, et le contrat d'une couche",
        "À gauche, quatre modules : layers, avec Dense, Activation, Dropout et BatchNorm1d ; losses, avec "
        "SoftmaxCrossEntropy et MSELoss ; model, avec Sequential ; train, avec la boucle fit. À droite, le contrat "
        "d'une couche : forward garde ce que la passe arrière demandera ; backward reçoit le gradient de la sortie, "
        "range celui des paramètres dans la couche et rend celui de l'entrée.",
        "La structure imposée par le cahier des charges.", 256)
def mp4_architecture(d):
    for i, (m, s) in enumerate((("layers.py", "Dense, Activation, Dropout, BatchNorm1d"),
                                ("losses.py", "SoftmaxCrossEntropy, MSELoss"), ("model.py", "Sequential"),
                                ("train.py", "fit : AdamW, cosinus, clipping, arrêt"))):
        d.box(20, 44 + i * 48, 330, 40, f"{m} : {s}", color="blue", size=9.5)
    d.box(390, 50, 316, 70, "forward(x)", "calcule la sortie et garde\nce que la passe arrière demandera", color="aqua",
          size=10)
    d.box(390, 140, 316, 70, "backward(dout)", "range les gradients dans la couche,\nrend celui de l'entrée",
          color="orange", size=10)
    d.arrow(548, 124, 548, 136, head=6)
    d.note(240, "minifw emballe ta librairie : il ne recode pas ce que mylearn fait déjà.")


@schema(MP4, "etapes", "deroule", "Sept étapes, environ 8 heures de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP4.1 lire et structurer, 30 minutes ; MP4.2 "
        "les couches, 90 ; MP4.3 losses et Sequential, 60 ; MP4.4 tests et mutants, 90 ; MP4.5 boucle et demi-lunes, "
        "60 ; MP4.6 Fashion-MNIST, 105 ; MP4.7 README et figures, 45.",
        "Les durées du tableau des étapes.", height(7))
def mp4_etapes(d):
    deroule(d, [("MP4.1", "lire, structurer, graines", 30), ("MP4.2", "les couches, contre PyTorch", 90),
                ("MP4.3", "losses et Sequential", 60), ("MP4.4", "tests et six mutants", 90),
                ("MP4.5", "boucle d'entraînement, lunes", 60), ("MP4.6", "Fashion-MNIST, test une fois", 105),
                ("MP4.7", "README, figures, limites", 45)])


@schema(MP4, "grille", "grille", "La grille de MP4 : 20 points sur cinq critères",
        "Une barre par critère, longue comme ses points : justesse du code, tests d'équivalence avec PyTorch, 5 ; "
        "qualité du code, 4 ; rigueur expérimentale, 4 ; résultats, au moins 88 % d'accuracy de test exigés sur "
        "Fashion-MNIST, 3 ; communication, 4.",
        "La grille du cahier des charges ; 88 % est le seuil exigé, pas un résultat.", height(5))
def mp4_grille(d):
    grille(d, [("justesse : tests contre PyTorch", 5), ("qualité du code", 4), ("rigueur expérimentale", 4),
               ("résultats : ≥ 88 % exigés", 3), ("communication", 4)])


# ═══════════════════════════════════════════════════ MP5 ════════════════════════════════════════════════════════

@schema(MP5, "mission", "mission", "MP5 : un classifieur CIFAR-10 de bout en bout",
        "Quatre cartes. Le problème : classer des photos de 32 sur 32 pixels en couleur dans dix classes. Les données : "
        "CIFAR-10, 50 000 images d'entraînement, 10 000 de test, une validation de 5 000 coupée dans l'entraînement. "
        "La méthode imposée : PyTorch et torchvision dans le package cifarkit, trois fonctions de mylearn. Ce qu'on "
        "regarde : la démarche, plus que le score.",
        "D'après le tableau d'en-tête du cahier des charges.", 230)
def mp5_mission(d):
    mission(d, [("blue", "le problème", ["dix classes,", "photos 32 × 32", "en couleur"]),
                ("gray", "les données", ["CIFAR-10 : 50 000", "+ 10 000 de test,", "validation : 5 000"]),
                ("orange", "la méthode imposée", ["PyTorch dans", "cifarkit, trois", "fonctions de mylearn"]),
                ("aqua", "ce qu'on regarde", ["la démarche,", "plus que le score"])])


@schema(MP5, "protocole", "protocole", "Le protocole de MP5 : baselines, une variable à la fois, test une fois",
        "Six cases : une validation stratifiée de 5 000 images, 500 par classe ; un prétraitement appris sur "
        "l'entraînement seul, l'augmentation sur l'entraînement seulement ; les baselines d'abord, une classe "
        "constante, un MLP, un petit CNN ; une variable à la fois, à budget égal, chaque run dans runs.csv ; le test "
        "ouvert une fois en mode complet ; les graines écrites.",
        "C'est le protocole du cahier des charges.", 270)
def mp5_protocole(d):
    items = (("1. validation", "stratifiée, 500 par classe", "yellow"), ("2. prétraitement", "appris sur l'entraînement", "blue"),
             ("3. baselines d'abord", "constante, MLP, petit CNN", "gray"), ("4. une variable à la fois", "chaque run au journal", "blue"),
             ("5. le test", "une fois, mode complet", "red"), ("6. les graines", "écrites", "gray"))
    for i, (t, s, c) in enumerate(items):
        d.box(20 + (i % 3) * 232, 50 + (i // 3) * 96, 216, 70, t, s, color=c, size=10)
    d.note(252, "Un modèle qui ne bat pas le petit CNN n'apporte rien.")


@schema(MP5, "package", "idees", "cifarkit : le notebook appelle, le package fait",
        "Quatre modules en ligne : pipeline, découpage, statistiques et DataLoader ; models, des baselines aux blocs "
        "résiduels ; train, fit avec le meilleur checkpoint, l'early stopping, le planning et la reprise exacte ; "
        "predict, la ligne de commande. Dessous : le modèle livré se recharge et classe une image sans le notebook ni "
        "mylearn.",
        "La structure imposée du cahier des charges ; quelle architecture retenir est à décider par toi.", 236)
def mp5_package(d):
    d.cards(50, 110, [("blue", "pipeline.py", ["découpage,", "statistiques,", "DataLoader"]),
                      ("blue", "models.py", ["baselines, VGG,", "blocs résiduels"]),
                      ("blue", "train.py", ["fit, checkpoint,", "reprise exacte"]),
                      ("blue", "predict.py", ["une image,", "en ligne de", "commande"])], gap=12, step=17)
    d.box(130, 178, 460, 40, "model.pt + model.json : rechargé sans le notebook", color="aqua", size=10)


@schema(MP5, "etapes", "deroule", "Huit étapes, environ 10 heures de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP5.1 cadrage et baselines, 60 minutes ; MP5.2 "
        "pipeline de données, 60 ; MP5.3 boucle d'entraînement, 90 ; MP5.4 architectures, 90 ; MP5.5 recherche et "
        "entraînement complet, 90 ; MP5.6 analyse d'erreurs, 60 ; MP5.7 ResNet-18 pré-entraîné, 60 ; MP5.8 "
        "livraison, 90.",
        "Les durées du tableau des étapes.", height(8))
def mp5_etapes(d):
    deroule(d, [("MP5.1", "cadrage, validation, baselines", 60), ("MP5.2", "pipeline de données", 60),
                ("MP5.3", "boucle : fit, checkpoint", 90), ("MP5.4", "architectures VGG, résiduel", 90),
                ("MP5.5", "recherche, entraînement complet", 90), ("MP5.6", "erreurs et robustesse", 60),
                ("MP5.7", "ResNet-18 pré-entraîné", 60), ("MP5.8", "livraison : README, tests", 90)])


@schema(MP5, "grille", "grille", "La grille de MP5 : 20 points sur six critères",
        "Une barre par critère, longue comme ses points : pipeline de données, 3 ; boucle d'entraînement, 4 ; démarche "
        "expérimentale, 4 ; performance, au moins 80 % d'accuracy de test exigés en mode complet, 3 ; analyse d'erreurs "
        "et robustesse, 3 ; qualité de livraison, 3.",
        "La grille du cahier des charges ; 80 % est le seuil exigé, pas un résultat.", height(6))
def mp5_grille(d):
    grille(d, [("pipeline de données", 3), ("boucle d'entraînement", 4), ("démarche expérimentale", 4),
               ("performance : ≥ 80 % exigés", 3), ("erreurs et robustesse", 3), ("qualité de livraison", 3)])


# ═══════════════════════════════════════════════════ MP6 ════════════════════════════════════════════════════════

@schema(MP6, "mission", "mission", "MP6 : un banc d'essai génératif, VAE contre GAN",
        "Quatre cartes. Le problème : générer des vêtements de 28 sur 28 pixels, et dire honnêtement lequel de deux "
        "générateurs le fait le mieux. Les données : Fashion-MNIST, 50 000 images pour l'entraînement et 10 000 pour la "
        "validation. La méthode imposée : un VAE convolutif et un DCGAN dans le package genbench. La règle : le "
        "protocole d'évaluation est écrit avant les expériences.",
        "D'après le tableau d'en-tête du cahier des charges.", 230)
def mp6_mission(d):
    mission(d, [("blue", "le problème", ["générer des", "vêtements, et", "comparer honnêtement"]),
                ("gray", "les données", ["Fashion-MNIST :", "50 000 + 10 000", "de validation"]),
                ("orange", "la méthode imposée", ["un VAE convolutif", "et un DCGAN,", "dans genbench"]),
                ("red", "la règle", ["le protocole", "écrit avant", "les expériences"])])


@schema(MP6, "protocole", "protocole", "Le protocole d'évaluation de MP6, écrit avant les expériences",
        "Sept cases : l'instrument, un classifieur de référence dont les features servent à mesurer ; la distance de "
        "Fréchet aux images de validation ; trois graines par générateur, la moyenne et l'écart ; l'effondrement de "
        "mode, la répartition des classes générées ; la mémorisation, la distance au plus proche voisin "
        "d'entraînement ; le réglage de β par une règle écrite ; l'inspection visuelle, qui complète les nombres.",
        "C'est le protocole du cahier des charges ; il ne change plus une fois écrit.", 280)
def mp6_protocole(d):
    items = (("1. l'instrument", "un classifieur de référence", "gray"), ("2. distance de Fréchet", "à la validation", "blue"),
             ("3. trois graines", "moyenne et écart", "blue"), ("4. effondrement", "de mode : les classes", "orange"),
             ("5. mémorisation", "plus proche voisin", "orange"), ("6. réglage de β", "règle écrite d'avance", "yellow"),
             ("7. l'œil", "complète les nombres", "aqua"))
    for i, (t, s, c) in enumerate(items):
        row, col = divmod(i, 4)
        x = 14 + col * 176 + (88 if row else 0)
        d.box(x, 50 + row * 90, 166, 70, t, s, color=c, size=9.5)
    d.note(258, "La moyenne et l'écart sur trois graines, jamais la meilleure graine seule.")


@schema(MP6, "deux_generateurs", "idees", "Deux générateurs, un même instrument de mesure",
        "À gauche, le VAE : un encodeur, un tirage reparamétré, un décodeur, une loss de reconstruction plus β fois la "
        "KL. À droite, le DCGAN : un générateur et un discriminateur selon les règles de Radford, une loss non "
        "saturante, un checkpoint complet pour la reprise. Au centre, en dessous, le même instrument : le classifieur "
        "de référence et ses features, et des « ? » à la place des scores.",
        "La méthode imposée ; les scores sont à mesurer.", 262)
def mp6_deux(d):
    d.box(30, 46, 300, 90, "le VAE convolutif", "encoder, reparameterize, decode\nreconstruction + β · KL",
          color="blue", size=10)
    d.box(390, 46, 300, 90, "le DCGAN", "règles de Radford, loss non saturante\ncheckpoint complet, reprise exacte",
          color="orange", size=10)
    d.arrow(180, 140, 330, 170, head=7)
    d.arrow(540, 140, 390, 170, head=7)
    d.box(210, 172, 300, 48, "le même instrument", "les features du classifieur de référence", color="gray", size=10)
    d.text(100, 200, "distance : ?", size=10, weight="bold", color="#c62828")
    d.text(620, 200, "distance : ?", size=10, weight="bold", color="#c62828")


@schema(MP6, "etapes", "deroule", "Sept étapes, environ 10 heures de travail",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : MP6.1 cadrage et protocole, 60 minutes ; MP6.2 "
        "classifieur de référence, 60 ; MP6.3 VAE, 120 ; MP6.4 DCGAN, 150 ; MP6.5 évaluation, 90 ; MP6.6 "
        "galerie, 45 ; MP6.7 README et tests, 75.",
        "Les durées du tableau des étapes, sans le temps de machine du mode complet.", height(7))
def mp6_etapes(d):
    deroule(d, [("MP6.1", "cadrage, protocole écrit", 60), ("MP6.2", "classifieur de référence", 60),
                ("MP6.3", "VAE : entraîner, régler β", 120), ("MP6.4", "DCGAN, checkpoint, reprise", 150),
                ("MP6.5", "évaluer : 3 graines", 90), ("MP6.6", "galerie", 45), ("MP6.7", "README, fiche, tests", 75)])


@schema(MP6, "grille", "grille", "La grille de MP6 : 20 points sur six critères",
        "Une barre par critère, longue comme ses points : reproductibilité, 3 ; VAE correct et analysé, 4 ; GAN stable, "
        "journalisé et repris, 4 ; évaluation rigoureuse, 4 ; galerie, 2 ; README et fiche modèle, 3. La troisième "
        "entrée facultative ne rapporte pas de point.",
        "La grille du cahier des charges, sans le détail des demi-points.", height(6))
def mp6_grille(d):
    grille(d, [("reproductibilité", 3), ("VAE correct et analysé", 4), ("GAN stable, journalisé, repris", 4),
               ("évaluation rigoureuse", 4), ("galerie", 2), ("README et fiche modèle", 3)])


# ═══════════════════════════════════════════════════ Projet final ═══════════════════════════════════════════════

@schema(PF, "mission", "mission", "Le projet final : ton problème, tes données, ta démarche vérifiable",
        "Quatre cartes. Le problème : le tien, une décision réelle, des utilisateurs, une cible claire. Les données : un "
        "dataset public, à licence compatible avec un dépôt public, documenté par une data card. La méthode imposée : un "
        "protocole tagué avant les expériences, une baseline naïve, une baseline classique et un modèle deep learning, "
        "un test scellé. Les livrables : un dépôt GitHub et une soutenance de dix minutes.",
        "D'après le tableau d'en-tête du cahier des charges : environ 41 heures, sur 4 à 6 semaines.", 230)
def pf_mission(d):
    mission(d, [("blue", "le problème", ["le tien : une", "décision, des", "utilisateurs"]),
                ("gray", "les données", ["un dataset public,", "licence vérifiée,", "data card"]),
                ("orange", "la méthode imposée", ["protocole tagué,", "deux baselines,", "un test scellé"]),
                ("aqua", "les livrables", ["un dépôt GitHub,", "une soutenance", "de 10 minutes"])],
            "Le score brut compte peu : ce qui compte, c'est la démarche, et qu'on puisse la vérifier dans le dépôt.")


@schema(PF, "test_scelle", "protocole", "La règle du test scellé, en quatre gestes",
        "Une frise de quatre étapes : un découpage figé et haché, data/splits.json et son SHA-256 ; le protocole "
        "commité puis tagué dans git avant les expériences ; une seule évaluation finale, pour le modèle retenu et les "
        "deux baselines ; toute modification après le tag signalée. Dessous, la pénalité : un test consulté trop tôt, "
        "ou un protocole modifié sans le dire, coûte 3 points.",
        "C'est la règle du cahier des charges ; git log et le journal du test la vérifient.", 246)
def pf_test_scelle(d):
    d.chain(50, [("découpage figé", "splits.json + SHA-256", "blue"), ("tag protocole", "avant les expériences", "red"),
                 ("une seule passe", "à la fin", "red"), ("modifications", "signalées", "yellow")],
            x0=14, x1=706, h=60, gap=24)
    d.box(160, 140, 400, 44, "pénalité : 3 points si le test est vu trop tôt", color="red", size=10)
    d.note(214, "Le seul jalon qui ne se rattrape pas : le tag de la semaine 1.")


@schema(PF, "budget", "protocole", "Le budget : un mode rapide sur CPU, un mode complet sur GPU",
        "Deux colonnes. Le mode rapide, FAST_MODE avec configs/fast.yaml : tout le projet sur un CPU en moins de 10 "
        "minutes. Le mode complet, configs/full.yaml : toutes les données, conseillé sur un GPU de Colab. Dessous, le "
        "budget de calcul fait partie du protocole : une vingtaine de runs pour la recherche, trois graines pour le "
        "modèle retenu et ses ablations.",
        "D'après la section « Le budget » du cahier des charges.", 230)
def pf_budget(d):
    d.box(40, 48, 300, 80, "le mode rapide", "configs/fast.yaml\ntout sur CPU en moins de 10 min", color="aqua",
          size=10)
    d.box(380, 48, 300, 80, "le mode complet", "configs/full.yaml\nGPU de Colab conseillé", color="orange", size=10)
    d.box(110, 150, 500, 44, "une vingtaine de runs de recherche, trois graines pour le modèle retenu", color="yellow",
          size=10)
    d.note(214, "Un projet fait en mode rapide seulement peut avoir tous les points, s'il le dit.")


@schema(PF, "variantes", "idees", "Trois modèles à comparer, quel que soit le type de données",
        "Trois colonnes communes à toutes les variantes : une baseline naïve, une baseline classique et un modèle deep "
        "learning. Dessous, des exemples tirés du tableau des variantes : pour des images, un linear probe puis un "
        "fine-tuning ; pour du texte, TF-IDF puis un encodeur fine-tuné ; pour du tabulaire, le gradient boosting puis "
        "un réseau tabulaire ; pour une série temporelle, la persistance puis un réseau séquentiel.",
        "D'après le tableau des variantes ; le choix pour ton dataset est le tien.", 262)
def pf_variantes(d):
    d.table(20, 44, ["données", "baseline classique", "modèle deep learning"],
            [["images", "linear probe, k voisins", "fine-tuning pré-entraîné"],
             ["texte", "TF-IDF + logistique", "encodeur fine-tuné, LoRA"],
             ["tabulaire", "gradient boosting", "réseau tabulaire"],
             ["séries", "persistance, retards", "LSTM, GRU, Transformer"],
             ["RL, RAG, génératif", "voir le tableau", "voir le tableau"]], [150, 260, 270], hl=30, color="blue")
    d.note(238, "Et toujours une baseline naïve : classe majoritaire, moyenne ou persistance.")


@schema(PF, "jalons", "deroule", "Les jalons : quatre à six semaines, environ 41 heures",
        "Quatre lignes, une par jalon, avec une barre proportionnelle à sa durée : semaine 1, PF.1 à PF.4, cadrage, "
        "données, exploration, protocole et le tag, 7 heures ; semaines 2 et 3, PF.5 à PF.7, baselines, modèle et "
        "expériences, 17 heures ; semaine 4, PF.8 et PF.9, test scellé, explicabilité et équité, 5 heures 30 ; "
        "semaines 5 et 6, PF.10 "
        "à PF.13, industrialisation, démonstration, rapport et soutenance, 11 heures.",
        "D'après le tableau des jalons du cahier des charges.", height(4, 50))
def pf_jalons(d):
    deroule(d, [("S1", "PF.1 à PF.4 : cadrer, protocole, tag", 7), ("S2-3", "PF.5 à PF.7 : baselines, modèle", 17),
                ("S4", "PF.8, PF.9 : test scellé, équité", 5.5), ("S5-6", "PF.10 à PF.13 : livrer, soutenir", 11)],
            unit="h")


@schema(PF, "etapes", "deroule", "Les 13 étapes du projet final",
        "Une ligne par étape, avec une barre proportionnelle à sa durée : PF.1 cadrage, 90 minutes ; PF.2 données, 90 ; "
        "PF.3 exploration et audit, 180 ; PF.4 protocole, 60 ; PF.5 baselines, 180 ; PF.6 modèle deep learning, 480 ; "
        "PF.7 expériences, 360 ; PF.8 évaluation sur le test scellé, 180 ; PF.9 explicabilité et équité, 150 ; PF.10 "
        "industrialisation, 240 ; PF.11 démonstration, 150 ; PF.12 rapport et portfolio, 180 ; PF.13 soutenance, 120.",
        "Les durées des titres d'étapes du cahier des charges.", height(13))
def pf_etapes(d):
    deroule(d, [("PF.1", "cadrage, critère de succès chiffré", 90), ("PF.2", "données, data card, SHA-256", 90),
                ("PF.3", "exploration et audit de qualité", 180), ("PF.4", "protocole écrit et tagué", 60),
                ("PF.5", "baselines dans un Pipeline", 180), ("PF.6", "modèle deep learning", 480),
                ("PF.7", "expériences, trois graines", 360), ("PF.8", "évaluation sur le test scellé", 180),
                ("PF.9", "explicabilité et équité", 150), ("PF.10", "paquet, tests, intégration", 240),
                ("PF.11", "démonstration ou API", 150), ("PF.12", "rapport, README, model card", 180),
                ("PF.13", "soutenance", 120)])


@schema(PF, "grille", "grille", "La grille du projet final : 20 points répartis sur les 13 étapes",
        "Une barre par étape, longue comme ses points : PF.1, 1 ; PF.2, 1 ; PF.3, 1,5 ; PF.4, 1,5 ; PF.5, 1 ; PF.6, 3 ; "
        "PF.7, 1,5 ; PF.8, 2,5 ; PF.9, 1,5 ; PF.10, 2 ; PF.11, 1 ; PF.12, 1,5 ; PF.13, 1.",
        "D'après GRILLE.md ; les critères détaillés, case par case, y sont.", height(13))
def pf_grille(d):
    grille(d, [("PF.1 cadrage", 1), ("PF.2 données et data card", 1), ("PF.3 exploration et audit", 1.5),
               ("PF.4 protocole figé", 1.5), ("PF.5 baselines", 1), ("PF.6 modèle deep learning", 3),
               ("PF.7 expériences", 1.5), ("PF.8 test scellé", 2.5), ("PF.9 explicabilité, équité", 1.5),
               ("PF.10 industrialisation", 2), ("PF.11 démonstration", 1), ("PF.12 rapport", 1.5),
               ("PF.13 soutenance", 1)])
