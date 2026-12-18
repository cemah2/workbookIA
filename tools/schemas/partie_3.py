"""Schémas des fiches de schémas de la partie III : ch. 12 à 15.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : le point aberrant
du ✋ de la §12.4, le tableau de ✏️ 12.5, la cible remise à l'échelle de ✏️ 12.4, le nombre de fit du ✋ de la §12.10
(le schéma prend trois folds, annoncés), les frontières de 🔮 13.12 et 📈 13.33, la mémoire de 🧮 13.9, les votes chiffrés
de ✏️ 14.1, du ✋ de la §14.3 et de 🔮 14.11, la majorité qui se trompe (✏️ 14.5), les arbres et les seuils des ✋ de la
§14.9, le seuil d'après les coûts (✋ de la §15.14).
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, Frame, schema

C12, C13, C14, C15 = "ch12_preparation", "ch13_classifieurs", "ch14_ensembles", "ch15_sklearn"


# ═══════════════════════════════════════════════════ Ch. 12 ══════════════════════════════════════════════════════

@schema(C12, "chemin", "12.1", "Du fichier brut à l'entraînement : tout ce qui se passe entre les deux",
        "À gauche, un fichier brut et ses défauts : des manchots sans sexe, des oiseaux sans mesure, des noms d'espèce à "
        "rallonge, des dates en texte, des colonnes constantes. Une chaîne mène ensuite à l'entraînement : vérifier et "
        "corriger, encoder les catégories, mettre à l'échelle, réduire le nombre de features.",
        "Ce sont les défauts du fichier penguins_raw.csv cités par la fiche ; aucun modèle ne s'entraîne dessus tel quel.",
        250)
def c12_chemin(d):
    d.box(20, 48, 200, 176, "le fichier brut", "manchots sans sexe\noiseaux sans mesure\nnoms à rallonge\n"
          "dates en texte\ncolonnes constantes", color="red")
    d.arrow(226, 136, 254, 136, head=8)
    steps = [("vérifier, corriger", "blue"), ("encoder les catégories", "blue"), ("mettre à l'échelle", "blue"),
             ("réduire les features", "blue")]
    for i, (s, c) in enumerate(steps):
        d.box(260, 48 + i * 44, 250, 34, s, color=c, size=10)
        if i < 3:
            d.arrow(385, 84 + i * 44, 385, 90 + i * 44, head=6)
    d.arrow(514, 136, 546, 136, head=8)
    d.box(550, 106, 150, 60, "l'entraînement", "enfin", color="aqua")


@schema(C12, "regle_or", "12.2", "La règle d'or : apprendre sur l'entraînement, appliquer partout à l'identique",
        "À gauche, les données d'entraînement entrent dans fit, qui apprend les paramètres de la transformation, comme "
        "le minimum et le maximum, ou la moyenne et l'écart type. Ces paramètres sont gardés. À droite, transform les "
        "applique, inchangés, à l'entraînement, à la validation, au test et aux cas de production.",
        "Toute étape de préparation fait partie du modèle et se rejoue à l'identique, jamais réapprise ailleurs.", 252)
def c12_regle_or(d):
    d.box(20, 92, 150, 56, "l'entraînement", None, color="blue")
    d.arrow(174, 120, 206, 120, head=8)
    d.box(210, 92, 120, 56, "fit", "apprend", color="orange", mono=False)
    d.arrow(334, 120, 366, 120, head=8)
    d.box(370, 82, 150, 76, "les paramètres", "min et max, ou\nmoyenne et écart type", color="yellow")
    targets = ["l'entraînement", "la validation", "le test", "la production"]
    for i, t in enumerate(targets):
        y = 46 + i * 44
        d.arrow(524, 120, 566, y + 16, head=7)
        d.box(570, y, 136, 32, t, color="aqua", size=9.5)
    d.text(540, 48, "transform", size=9, color=MUTED, **MONO)
    d.note(238, "transform applique les paramètres gardés, partout, sans jamais refaire fit.")


@schema(C12, "cinq_verifs", "12.4", "Cinq vérifications pour tout dataset brut",
        "Cinq cartes : les formats, comme un nombre lu comme du texte ; les orthographes, Adelie et Adelie avec une "
        "espace, deux catégories pour l'ordinateur ; les doublons, une ligne copiée qui pèse deux fois ; les valeurs "
        "manquantes, une case vide, un point d'interrogation ou une valeur sentinelle ; les points aberrants, à "
        "repérer puis à expliquer. Dessous, une note : repérer n'est pas supprimer.",
        "Ce sont les cinq vérifications de la §12.4, dans son ordre.", 236)
def c12_cinq_verifs(d):
    d.cards(46, 128, [("blue", "1. formats", ["un nombre lu", "comme du texte"]),
                      ("blue", "2. orthographes", ["« Adelie » et", "« Adelie »", "avec une espace"]),
                      ("blue", "3. doublons", ["une ligne copiée", "pèse deux fois"]),
                      ("orange", "4. manquantes", ["vide, « ? »,", "valeur sentinelle"]),
                      ("orange", "5. aberrants", ["repérer,", "puis expliquer"])], gap=10, step=16)
    d.note(204, "Repérer n'est pas supprimer : une virgule perdue se corrige, une valeur rare mais vraie se garde.")


@schema(C12, "selection", "12.6", "Sélectionner des features : moins de colonnes, apprises sur l'entraînement",
        "À gauche, beaucoup de features. Une sélection, apprise sur l'entraînement seul, en garde quelques-unes. À "
        "droite, trois gains : un entraînement plus rapide, un modèle plus lisible, souvent moins d'overfitting. En "
        "bas, en rouge, le piège : une sélection qui regarde la cible, faite sur toutes les données, donne un bon score "
        "même sur du pur bruit.",
        "Schéma de principe : la sélection fait partie du modèle et obéit à la règle d'or.", 236)
def c12_selection(d):
    d.cells(30, 66, [""] * 10, cw=24, ch=30, color="blue")
    d.text(150, 54, "beaucoup de features", size=9, color=MUTED)
    d.arrow(276, 81, 330, 81, head=8)
    d.text(303, 66, "sélection", size=9, color=MUTED)
    d.cells(336, 66, [""] * 3, cw=24, ch=30, color="aqua")
    d.box(450, 50, 250, 64, "les gains", "plus rapide, plus lisible,\nsouvent moins d'overfitting", color="aqua")
    d.box(30, 150, 670, 52, "le piège : sélectionner d'après la cible sur toutes les données",
          "la sélection s'apprend sur l'entraînement seul, sinon un pur bruit paraît prédictif", color="red")


@schema(C12, "inverse", "12.8", "Transformer la cible, puis revenir en arrière",
        "Une chaîne : la cible y, un transformateur appris sur l'entraînement, la cible transformée z, le modèle qui "
        "prédit z chapeau, le chemin inverse du même transformateur, la prédiction y chapeau dans l'unité d'origine. Une "
        "note : un transformateur par grandeur, chacun appris sur l'entraînement.",
        "Schéma de principe : on prédit dans l'unité transformée, puis on revient à l'unité qu'on rapporte.", 222)
def c12_inverse(d):
    d.chain(56, [("y", "l'unité d'origine", "blue"), ("transform", "appris sur train", "yellow"),
                 ("le modèle", "prédit ẑ", "orange"), ("inverse", "même transform", "yellow"),
                 ("ŷ", "l'unité d'origine", "aqua")], x0=14, x1=706, h=60, gap=20)
    d.note(160, "Un transformateur par grandeur (les features d'un côté, la cible de l'autre), chacun appris sur l'entraînement.",
           "Hors de la plage d'entraînement, la transformation tient bon ; c'est le modèle qui extrapole.")


@schema(C12, "trois_decoupes", "12.9", "Par feature, par échantillon, par élément : trois parcours d'un tableau",
        "Trois copies d'un même tableau de n lignes et p colonnes. Par feature : une colonne surlignée, transformée à "
        "partir de ses valeurs sur l'entraînement, comme une standardisation ; elle demande un fit. Par échantillon : "
        "une ligne surlignée, transformée à partir d'elle-même, comme Normalizer. Par élément : une case, la même "
        "formule partout, comme des grammes en kilogrammes.",
        "Les exemples sont ceux de la §12.9 ; seule la découpe par feature apprend des paramètres sur les autres "
        "exemples.", 256)
def c12_trois_decoupes(d):
    kinds = [("par feature", "une standardisation", "fit nécessaire", "col"),
             ("par échantillon", "Normalizer", "pas de fit", "row"),
             ("par élément", "grammes → kilogrammes", "pas de fit", "cell")]
    for i, (title, ex, fit, mode) in enumerate(kinds):
        x0 = 30 + i * 232
        d.text(x0 + 84, 50, title, size=10, weight="bold")
        fills = [[None] * 5 for _ in range(4)]
        for r in range(4):
            for c in range(5):
                if (mode == "col" and c == 1) or (mode == "row" and r == 2) or (mode == "cell" and (r, c) == (1, 3)):
                    fills[r][c] = "orange"
        d.grid(x0 + 14, 64, [[""] * 5 for _ in range(4)], c=28, ch=24, fill="pale", fills=fills)
        d.text(x0 + 84, 176, ex, size=9.5)
        d.text(x0 + 84, 194, fit, size=9, color=MUTED, weight="bold" if mode == "col" else "normal")
    d.note(232, "Diviser des pixels par le maximum observé dans le dataset, au lieu de 255, c'est déjà apprendre un paramètre.")


@schema(C12, "cv_pipeline", "12.10", "En validation croisée, la préparation se réapprend à chaque tour",
        "Trois tours de validation croisée sur trois folds. À chaque tour, le pipeline entier, mise à l'échelle et "
        "modèle, est ajusté sur deux folds, puis évalué sur le troisième, qui n'a servi à rien d'autre. En bas, en "
        "rouge, la fuite : une mise à l'échelle ajustée sur tout le dataset avant le découpage voit déjà les folds "
        "d'évaluation.",
        "Exemple choisi pour l'image, avec 3 folds ; la fiche et ses exercices en prennent d'autres.", 266)
def c12_cv(d):
    for r in range(3):
        y = 50 + r * 46
        d.text(70, y + 16, f"tour {r + 1}", size=9.5, weight="bold", ha="right")
        for k in range(3):
            test = k == r
            d.rect(84 + k * 110, y, 104, 32, "yellow" if test else "blue", radius=4)
            d.text(84 + k * 110 + 52, y + 16, "évalue" if test else "fit", size=9.5,
                   inside=(84 + k * 110, y, 104, 32))
        d.arrow(420, y + 16, 452, y + 16, head=7)
        d.box(456, y, 246, 32, "pipeline : scaler + modèle", color="pale", size=9.5)
    d.box(84, 196, 618, 44, "la fuite : scaler.fit(X entier) avant de découper",
          "le fold d'évaluation a déjà servi à la mise à l'échelle", color="red")


@schema(C12, "assembler", "12.12", "Assembler deux tables par une clé, en pandas ou en SQL",
        "Deux petites tables : des ventes, avec une colonne magasin, et des magasins, avec leur ville. Une jointure sur "
        "la clé magasin donne une table assemblée où chaque vente porte la ville de son magasin. Dessous, la même "
        "opération en pandas, merge, et en SQL, JOIN … ON ; une date écrite en texte se convertit avec "
        "pd.to_datetime.",
        "Les tables sont schématiques : une clé commune relie une ligne de l'une aux lignes de l'autre.", 270)
def c12_assembler(d):
    d.table(20, 48, ["vente", "magasin"], [["v1", "M1"], ["v2", "M2"], ["v3", "M1"]], [70, 80], hl=26, color="blue",
            size=9.5, mono=(0, 1))
    d.table(200, 48, ["magasin", "ville"], [["M1", "Lyon"], ["M2", "Brest"]], [80, 80], hl=26, color="orange",
            size=9.5, mono=(0, 1))
    d.arrow(386, 100, 430, 100, head=9)
    d.text(408, 88, "clé", size=9, color=MUTED)
    d.table(436, 48, ["vente", "magasin", "ville"], [["v1", "M1", "Lyon"], ["v2", "M2", "Brest"], ["v3", "M1", "Lyon"]],
            [70, 80, 80], hl=26, color="aqua", size=9.5, mono=(0, 1, 2))
    d.code(20, 168, ['ventes.merge(magasins, on="magasin")'], w=330, size=9.5)
    d.code(370, 168, ["SELECT … FROM ventes JOIN magasins ON …"], w=330, size=9.5)
    d.note(232, "Une date écrite en texte devient une vraie date avec pd.to_datetime avant tout calcul.")


@schema(C12, "fabriquer", "12.13", "Fabriquer des features : avec ou sans fit ?",
        "Deux colonnes. Sans fit, ce qui se calcule à partir d'une seule ligne : le logarithme de 1 plus x d'une variable "
        "asymétrique, un rapport entre deux colonnes, le jour de la semaine d'une date. Avec fit, ce qui utilise "
        "d'autres lignes, comme une moyenne par groupe : elle s'apprend sur l'entraînement, selon la règle d'or.",
        "Nettoyer ne crée aucune information ; fabriquer des features en crée, à partir de ce qu'on sait du problème.", 240)
def c12_fabriquer(d):
    d.box(20, 48, 330, 140, "une seule ligne suffit : pas de fit", "log(1 + x) d'un prix ou d'un revenu\n"
          "un rapport entre deux colonnes\nle jour de la semaine d'une date", color="aqua")
    d.box(370, 48, 330, 140, "d'autres lignes servent : fit", "une moyenne par groupe,\nun comptage par catégorie\n\n"
          "apprise sur l'entraînement seul", color="orange")
    d.note(218, "La question à se poser : pour calculer cette feature, ai-je besoin des autres exemples ?")


# ═══════════════════════════════════════════════════ Ch. 13 ══════════════════════════════════════════════════════

@schema(C13, "baseline", "13.1", "Explorer avec des classifieurs simples, et fixer la baseline à battre",
        "Une chaîne : explorer les données avec des classifieurs prêts à l'emploi ; en tirer une baseline, un score de "
        "référence obtenu vite ; un modèle coûteux, comme un réseau de neurones entraîné des heures, doit faire "
        "nettement mieux que cette baseline pour valoir son coût.",
        "Une équipe qui présente un modèle profond sans baseline simple ne peut pas dire ce qu'il apporte.", 214)
def c13_baseline(d):
    d.chain(56, [("explorer", "classifieurs prêts à l'emploi", "blue"), ("la baseline", "un score obtenu vite", "yellow"),
                 ("un modèle coûteux", "doit faire nettement mieux", "orange")], x0=30, x1=690, h=62, gap=50)
    d.note(170, "Une frontière simple suffit-elle ? Les classifieurs du chapitre le disent avant tout réseau de neurones.")


@schema(C13, "choisir", "13.7", "Choisir un classifieur : les essayer tous, réglés, sur les mêmes folds",
        "Cinq candidats, kNN, SVM à noyau, arbre de décision, Naïve Bayes, régression logistique, entrent dans une même "
        "validation croisée, sur les mêmes folds, chacun bien réglé. On garde le meilleur compromis entre le score, le "
        "temps d'entraînement et de prédiction, la mémoire et la facilité à expliquer.",
        "Schéma de principe : le tableau de la §13.7 donne les forces de chacun ; la mesure tranche.", 256)
def c13_choisir(d):
    cands = ["kNN", "SVM à noyau", "arbre de décision", "Naïve Bayes", "rég. logistique"]
    for i, c in enumerate(cands):
        d.box(20, 46 + i * 38, 170, 30, c, color="blue", size=9.5)
        d.arrow(194, 61 + i * 38, 250, 130, head=7)
    d.box(254, 96, 200, 68, "validation croisée", "mêmes folds, chacun réglé", color="orange")
    d.arrow(458, 130, 490, 130, head=8)
    d.box(494, 70, 210, 120, "le meilleur compromis", "le score\nle temps\nla mémoire\nl'explicabilité", color="aqua")


# ═══════════════════════════════════════════════════ Ch. 14 ══════════════════════════════════════════════════════

@schema(C14, "redondance", "14.1", "Un ensemble : plusieurs modèles, une décision combinée",
        "À gauche, la redondance modulaire triple de la fusée Saturn V : trois copies d'un circuit calculent la même "
        "chose, et la majorité l'emporte, pour qu'une panne isolée passe inaperçue. À droite, la même idée en machine "
        "learning : plusieurs modèles, une combinaison de leurs prédictions. Dessous, deux raisons d'y tenir : des "
        "modèles minuscules bien combinés égalent un gros modèle, et le gradient boosting reste le modèle à battre sur "
        "les données tabulaires.",
        "Les exemples sont ceux de la §14.1 ; la combinaison rattrape les erreurs à condition qu'elles diffèrent.", 270)
def c14_redondance(d):
    for i in range(3):
        d.box(20, 48 + i * 40, 110, 32, f"circuit {i + 1}", color="gray", size=9.5)
        d.arrow(134, 64 + i * 40, 174, 104, head=7)
    d.box(178, 82, 120, 44, "la majorité", color="yellow")
    d.text(160, 182, "Saturn V : une panne isolée passe inaperçue", size=9, color=MUTED)
    for i in range(3):
        d.box(380, 48 + i * 40, 110, 32, f"modèle {i + 1}", color="blue", size=9.5)
        d.arrow(494, 64 + i * 40, 534, 104, head=7)
    d.box(538, 82, 160, 44, "une combinaison", "vote, moyenne…", color="orange")
    d.text(540, 182, "un ensemble de modèles", size=9, color=MUTED)
    d.cards(200, 54, [("aqua", "boosting", ["des modèles minuscules, bien combinés"]),
                      ("aqua", "données tabulaires", ["le gradient boosting reste à battre"])], x0=20, x1=700, gap=20,
            step=14)


@schema(C14, "votes", "14.3", "Quatre façons de faire voter des modèles",
        "Quatre cartes. Le vote dur : chaque membre donne sa classe prédite, on compte les voix. Le vote souple : chaque "
        "membre donne ses probabilités, on les moyenne. Le vote pondéré : chaque voix a un poids. Le stacking : un "
        "modèle apprend comment combiner les autres. Dessous, VotingClassifier fait voter des modèles de types "
        "différents.",
        "Ce sont les définitions de la §14.3, sans exemple chiffré : les exercices en dépouillent.", 222)
def c14_votes(d):
    d.cards(46, 120, [("blue", "vote dur", ["chacun donne", "sa classe ;", "on compte"]),
                      ("blue", "vote souple", ["chacun donne", "ses probabilités ;", "on moyenne"]),
                      ("orange", "vote pondéré", ["chaque voix", "a un poids"]),
                      ("aqua", "stacking", ["un modèle apprend", "à combiner", "les autres"])], gap=14, step=17)
    d.note(196, "VotingClassifier fait voter des modèles de types différents ; StackingClassifier les combine par un modèle.")


@schema(C14, "boosting_pratique", "14.9", "Le gradient boosting au travail : cinq réglages à connaître",
        "Cinq cartes. L'early stopping intégré, qui arrête d'ajouter des arbres. Les features catégorielles, en one-hot, "
        "en codes ou nativement. Les importances, nombre de splits ou gain. Les valeurs SHAP, qui expliquent une "
        "prédiction. Le réglage sous un budget : les défauts d'abord, puis le learning rate avec l'early stopping.",
        "Les noms sont ceux de HistGradientBoosting, LightGBM et XGBoost, le moteur de l'animation de la §14.8.", 230)
def c14_boosting(d):
    d.cards(46, 140, [("blue", "early stopping", ["arrêter d'ajouter", "des arbres quand", "la validation", "stagne"]),
                      ("blue", "catégorielles", ["one-hot, codes,", "ou en natif"]),
                      ("orange", "importances", ["nombre de splits", "ou gain"]),
                      ("orange", "SHAP", ["expliquer", "une prédiction"]),
                      ("aqua", "un budget", ["les défauts d'abord,", "puis le learning", "rate, avec early", "stopping"])],
            gap=10, step=16)


# ═══════════════════════════════════════════════════ Ch. 15 ══════════════════════════════════════════════════════

@schema(C15, "fil_projet", "15.1", "Le fil de presque tout projet tabulaire",
        "En haut, deux cartes : coder soi-même instruit, comme mylearn ; une bibliothèque mûre est relue, testée et "
        "rapide, comme scikit-learn. Dessous, une chaîne de six étapes : un pipeline de préparation, une baseline, une "
        "validation croisée, des modèles plus forts, une recherche d'hyperparamètres, la sauvegarde du meilleur "
        "pipeline.",
        "C'est le fil de l'encadré « En entreprise » de la §15.1, que suivent les questions d'entretien du chapitre.", 232)
def c15_fil(d):
    d.cards(44, 60, [("gray", "mylearn", ["coder soi-même instruit"]),
                     ("blue", "scikit-learn", ["relue, testée et rapide"])], x0=120, x1=600, gap=40, step=14)
    d.chain(130, [("pipeline", "de préparation", "blue"), ("baseline", None, "yellow"), ("validation", "croisée", "blue"),
                  ("modèles", "plus forts", "orange"), ("recherche", "hyperparamètres", "orange"),
                  ("sauvegarde", "du pipeline", "aqua")], x0=14, x1=706, h=56, gap=16)


@schema(C15, "principes", "15.2", "scikit-learn : bâti sur NumPy et SciPy, conçu en cinq principes",
        "En bas, deux socles : NumPy, les tableaux et l'algèbre linéaire, et SciPy, matrices creuses, optimisation et "
        "statistiques. Au-dessus, scikit-learn. En haut, cinq cartes pour ses principes de conception : une interface "
        "cohérente, des objets inspectables, des données en tableaux NumPy, des objets qui se composent, des défauts "
        "raisonnables.",
        "Les principes viennent de l'article de Buitinck et coll. (2013), lu en 📄 15.8.", 262)
def c15_principes(d):
    d.cards(44, 92, [("blue", "cohérente", ["la même", "interface partout"]), ("blue", "inspectables", ["paramètres et", "résultats publics"]),
                     ("blue", "NumPy", ["des tableaux", "en entrée"]), ("blue", "composables", ["pipelines,", "méta-estimateurs"]),
                     ("blue", "défauts", ["raisonnables"])], gap=10, step=16)
    d.box(20, 152, 680, 36, "scikit-learn", color="orange", size=11)
    d.box(20, 200, 330, 44, "NumPy", "tableaux, algèbre linéaire", color="gray")
    d.box(370, 200, 330, 44, "SciPy", "matrices creuses, optimisation, statistiques", color="gray")


@schema(C15, "depreciation", "15.3", "Un paramètre déprécié prévient d'abord, puis disparaît",
        "Une frise sur trois versions. Version 1 : le paramètre marche. Version 2 : il est déprécié, il marche encore "
        "mais affiche un avertissement, en général pendant deux versions. Version suivante : il est supprimé, le code "
        "qui l'utilise s'arrête sur une erreur. Dessous, l'importation : on installe scikit-learn, on importe sklearn "
        "point un module.",
        "Schéma de principe : lire les avertissements tant qu'ils ne sont que des avertissements.", 236)
def c15_depreciation(d):
    d.chain(52, [("il marche", None, "aqua"), ("déprécié", "il marche, avec un avertissement", "yellow"),
                 ("supprimé", "le code s'arrête sur une erreur", "red")], x0=30, x1=690, h=60, gap=40)
    d.text(WIDTH / 2, 130, "en général deux versions entre l'avertissement et la suppression", size=9, color=MUTED)
    d.code(130, 158, ["pip install scikit-learn        # le nom du paquet",
                      "from sklearn.model_selection import train_test_split"], w=460, step=17, size=9.5)


@schema(C15, "datasets", "15.10", "Trois familles de datasets dans scikit-learn",
        "Trois cartes. Embarqués, load_ quelque chose : iris, digits, wine, breast_cancer, livrés avec la bibliothèque. "
        "Téléchargés, fetch_ quelque chose, au premier appel. Générés, make_ quelque chose, des données synthétiques "
        "avec une graine. Dessous, un loader rend un objet Bunch, avec data, target, feature_names et DESCR ; "
        "return_X_y égal True rend directement X et y.",
        "Les noms sont ceux de la §15.10 ; Boston Housing a disparu de la bibliothèque (encadré 🕰️).", 232)
def c15_datasets(d):
    d.cards(46, 100, [("blue", "load_*", ["embarqués : iris,", "digits, wine…"]), ("orange", "fetch_*", ["téléchargés au", "premier appel"]),
                      ("aqua", "make_*", ["générés, avec", "une graine"])], gap=16, step=16)
    d.box(20, 166, 680, 44, "un objet Bunch : data, target, feature_names, DESCR",
          "return_X_y=True rend directement (X, y)", color="pale", mono=False)


@schema(C15, "split", "15.11", "train_test_split coupe X et y ensemble, après les avoir mélangés",
        "À gauche, un tableau X et sa colonne y, rangés classe après classe. Une flèche, mélanger, donne les mêmes lignes "
        "dans un autre ordre, X et y toujours alignés. Puis une coupe sépare l'entraînement du test. Une note : couper "
        "sans mélanger des classes rangées l'une après l'autre donnerait un test d'une seule classe ; stratify garde "
        "la part de chaque classe.",
        "Schéma de principe, avec huit lignes et deux classes choisies pour l'image.", 262)
def c15_split(d):
    order = ["A", "A", "A", "A", "B", "B", "B", "B"]
    mixed = ["B", "A", "A", "B", "A", "B", "B", "A"]
    for col, (labels, title) in enumerate(((order, "rangé"), (mixed, "mélangé"))):
        x0 = 40 + col * 260
        d.text(x0 + 70, 48, title, size=10, weight="bold")
        for i, lab in enumerate(labels):
            y = 60 + i * 22
            d.rect(x0, y, 100, 19, "pale", radius=2)
            d.text(x0 + 50, y + 9.5, "X", size=9, color=MUTED)
            d.rect(x0 + 104, y, 36, 19, "blue" if lab == "A" else "orange", radius=2)
            d.text(x0 + 122, y + 9.5, lab, size=9, weight="bold")
    d.arrow(186, 148, 294, 148, head=9)
    d.text(240, 136, "shuffle=True", size=9, **MONO)
    d.line(290, 192, 450, 192, color="red", lw=1.8, ls="--")
    d.text(470, 120, "entraînement", size=10, ha="left", weight="bold")
    d.text(470, 214, "test", size=10, ha="left", weight="bold")
    d.note(252, "Sans mélange, le test ne verrait qu'une classe ; stratify=y garde la part de chaque classe des deux côtés.")


@schema(C15, "ou_chercher", "15.12", "Où chercher avant les forums",
        "Trois cartes : la référence de l'API, pour les paramètres, leurs défauts et les attributs après fit ; le guide "
        "utilisateur, pour chaque méthode avec ses maths et ses pièges ; la page Common pitfalls, qui résume les erreurs "
        "fréquentes : prétraitement incohérent, fuite de données, hasard mal contrôlé.",
        "Prendre l'habitude d'ouvrir la documentation officielle d'abord.", 210)
def c15_ou_chercher(d):
    d.cards(46, 110, [("blue", "la référence de l'API", ["paramètres, défauts,", "attributs après fit"]),
                      ("orange", "le guide utilisateur", ["chaque méthode,", "ses maths, ses pièges"]),
                      ("red", "Common pitfalls", ["prétraitement incohérent,", "fuite, hasard mal contrôlé"])],
            gap=16, step=16)
    d.note(186, "La documentation officielle d'abord, les forums ensuite.")


@schema(C15, "seuil", "15.14", "Le seuil de décision se règle ; 0,5 n'a rien de sacré",
        "Un axe des probabilités de 0 à 1. Un curseur, le seuil : à gauche, prédit négatif ; à droite, prédit positif. "
        "Déplacer le seuil vers la gauche rattrape plus de positifs au prix de plus de fausses alertes, vers la droite "
        "l'inverse. Dessous, deux cartes : la calibration, quand 0,8 veut dire environ 80 % de positifs, et les classes "
        "déséquilibrées, où l'accuracy ne dit plus rien et où l'on regarde precision, recall et F1.",
        "Schéma de principe : le seuil se choisit sur une validation, d'après le coût réel des erreurs.", 262)
def c15_seuil(d):
    f = Frame(d, 60, 60, 600, 30, xlim=(0, 1), ylim=(0, 1))
    d.rect(60, 70, 300, 20, "blue", radius=3)
    d.rect(360, 70, 300, 20, "orange", radius=3)
    d.text(210, 80, "prédit négatif", size=9.5)
    d.text(510, 80, "prédit positif", size=9.5)
    d.line(360, 58, 360, 102, color="red", lw=2.2)
    d.text(360, 50, "le seuil (0,5 par défaut)", size=9, weight="bold")
    for v in (0, 1):
        d.text(f.px(v), 110, str(v), size=9, color=MUTED)
    d.arrow(340, 126, 240, 126, head=8)
    d.text(240, 140, "plus de positifs rattrapés, plus d'alertes", size=9, color=MUTED, ha="center")
    d.arrow(380, 126, 480, 126, head=8)
    d.text(490, 140, "moins d'alertes, plus de positifs manqués", size=9, color=MUTED, ha="center")
    d.cards(166, 74, [("aqua", "la calibration", ["« 0,8 » doit vouloir dire", "environ 80 % de positifs"]),
                      ("yellow", "classes déséquilibrées", ["l'accuracy ne dit plus rien :", "precision, recall, F1"])],
            x0=30, x1=690, gap=30, step=16)


@schema(C15, "sauvegarder", "15.15", "Sauvegarder le pipeline entier, avec ses versions",
        "Un pipeline, préparation et modèle, est écrit par joblib.dump dans un fichier, accompagné d'un petit fichier de "
        "métadonnées : les versions de scikit-learn, de NumPy et de Python, le score de validation et les features. "
        "Dessous, trois règles : le pipeline entier, pas le modèle seul ; les mêmes versions pour relire ; ne jamais "
        "charger un fichier pickle ou joblib d'une source douteuse, il peut exécuter du code.",
        "Ce sont les trois règles de la §15.15 ; skops et ONNX servent à partager sans ce risque.", 266)
def c15_sauvegarder(d):
    d.box(20, 50, 180, 60, "le pipeline", "préparation + modèle", color="blue")
    d.arrow(204, 80, 276, 80, head=8)
    d.text(240, 68, "joblib.dump", size=9, **MONO)
    d.box(280, 50, 192, 60, "modele.joblib", None, color="orange", mono=True)
    d.box(500, 50, 200, 60, "meta.json", "versions, score, features", color="yellow", mono=True)
    d.line(474, 80, 498, 80, color=MUTED, ls="--")
    d.cards(136, 106, [("aqua", "1. tout le pipeline", ["un modèle sans son", "prétraitement exact", "ne sert à rien"]),
                       ("yellow", "2. mêmes versions", ["sinon la relecture", "n'est pas fiable"]),
                       ("red", "3. source sûre", ["charger un pickle", "peut exécuter du code"])], gap=14, step=16)


@schema(C15, "estimateur", "15.16", "Ton estimateur se branche s'il a les bonnes méthodes",
        "Une classe MonAdaptateur, qui hérite de ClassifierMixin à gauche puis de BaseEstimator en dernier, avec "
        "fit qui renvoie self et predict. Des flèches la branchent dans Pipeline, cross_val_score et GridSearchCV, qui ne "
        "vérifient pas l'héritage mais la présence des bonnes méthodes : c'est le duck typing.",
        "L'ordre compte : les mixins à gauche, BaseEstimator en dernier.", 236)
def c15_estimateur(d):
    d.code(20, 52, ["class MonAdaptateur(ClassifierMixin, BaseEstimator):", "    def fit(self, X, y):",
                    "        ...", "        return self", "    def predict(self, X):", "        ..."], w=400, step=18,
           size=9.5)
    for i, name in enumerate(("Pipeline", "cross_val_score", "GridSearchCV")):
        d.arrow(426, 100, 476, 62 + i * 46, head=8)
        d.box(480, 46 + i * 46, 220, 34, name, color="aqua", mono=True, size=10)
    d.note(196, "Duck typing : scikit-learn vérifie les méthodes (fit, predict, get_params), pas l'héritage.")
