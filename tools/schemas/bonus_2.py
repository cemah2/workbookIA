"""Schémas des fiches de schémas des bonus B6 à B11.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : la portée des deux
demandes du ✋ de la §206.1, la lecture d'un beeswarm (✋ de la §206.4), l'effet du retrait d'une variable sensible
(🔮 B6.26), les poids de repondération (✋ de la §206.10), la supervision du ✋ de la §206.11 ; les ✋ du bonus B7 (part
des notebooks qui se refont, double configuration du logging, YAML, empreinte, intervalle de quatre graines, taille après
quantification, secret effacé), les tailles d'artefacts (✏️ B7.1), le déterminisme selon les workers (🔮 B7.12) ; la
taille d'une table de CartPole, la moyenne et la médiane de trois graines, le protocole du ✋ de la §208.8 et la gravité
doublée (🔮 B8.23) ; la phrase qui manque (✋ de la §209.7) ; la clé du ✋ de la §210.1 et l'apostrophe du ✋ de la §210.5 ;
les n-grammes et les deux points sur 500 questions (✋ de la §211.3), la consigne injectée (✋ de la §211.5), le taux de
« je ne sais pas » (✋ de la §211.7).
"""

from __future__ import annotations

from schemakit import MONO, MUTED, WIDTH, schema

B6, B7, B8, B9, B10, B11 = ("b6_explicabilite", "b7_production", "b8_rl_moderne", "b9_mesurer", "b10_sql",
                            "b11_llm_eval")


# ═══════════════════════════════════════════════════ B6 ═════════════════════════════════════════════════════════

@schema(B6, "pourquoi", "206.1", "Pourquoi expliquer un modèle, et deux façons de l'obtenir",
        "En haut, trois cartes de raisons : déboguer, un modèle peut avoir raison pour une mauvaise raison ; faire "
        "confiance à bon escient ; se conformer au RGPD et à l'AI Act. En bas, deux voies : un modèle interprétable par "
        "construction, dont la structure est l'explication, et une explication post hoc, calculée après coup sur une "
        "boîte noire.",
        "Ce sont les raisons et les deux voies de la §206.1.", 252)
def b6_pourquoi(d):
    d.cards(44, 92, [("blue", "déboguer", ["juste, pour une", "mauvaise raison ?"]),
                     ("blue", "faire confiance", ["à bon escient"]),
                     ("blue", "se conformer", ["RGPD, AI Act"])], gap=14, step=16)
    d.box(40, 160, 300, 60, "interprétable par construction", "la structure est l'explication", color="aqua", size=10)
    d.box(380, 160, 300, 60, "explication post hoc", "après coup, sur une boîte noire", color="orange", size=10)


@schema(B6, "cascade", "206.4", "Une explication additive : de la valeur de base à la prédiction",
        "Un graphique en cascade horizontal schématique. Il part de la valeur de base phi zéro, la prédiction moyenne sur "
        "le fond. Chaque feature ajoute sa contribution, vers la droite si elle augmente la prédiction, vers la gauche "
        "si elle la diminue. La dernière barre arrive à f de x : la somme des contributions et de la valeur de base "
        "redonne la prédiction.",
        "Contributions inventées pour l'image ; c'est la forme d'un waterfall de shap.", 262)
def b6_cascade(d):
    steps = [("feature 1", +70), ("feature 2", -40), ("feature 3", +55), ("feature 4", -20)]
    x = 220
    d.line(x, 44, x, 230, color="#b8b6b0", lw=1, ls="--")
    d.text(x, 238, "φ0 : la valeur de base", size=9, color=MUTED)
    for i, (name, dx) in enumerate(steps):
        y = 56 + i * 36
        d.text(150, y + 12, name, size=9.5, ha="right")
        d.rect(min(x, x + dx), y, abs(dx), 24, "orange" if dx > 0 else "blue", radius=2)
        d.text(x + dx + (10 if dx > 0 else -10), y + 12, "+" if dx > 0 else "−", size=11,
               ha="left" if dx > 0 else "right", weight="bold")
        x += dx
    d.line(x, 44, x, 214, color="#0b0b0b", lw=1.6)
    d.text(x + 6, 204, "f(x)", size=10.5, ha="left", weight="bold", **MONO)
    d.lines(560, 80, ["f(x) = φ0 + Σ φi", "", "orange : pousse vers le haut", "bleu : pousse vers le bas", "",
                      "TreeSHAP, KernelSHAP,", "Permutation, Exact"], step=17, size=10, color="#0b0b0b")


@schema(B6, "sante", "206.7", "Le test de santé : une explication doit changer quand le modèle change",
        "Une chaîne en deux branches. Le modèle entraîné donne une carte d'explication. Le même modèle aux poids tirés au "
        "hasard donne une autre carte. On compare les deux cartes par une corrélation de rangs de Spearman : si elles se "
        "ressemblent, l'explication ne décrit pas le modèle. Dessous, un rappel : une valeur élevée dit que le modèle "
        "utilise une feature, pas qu'elle cause l'issue.",
        "Le principe d'Adebayo et coll. (2018), sans résultat chiffré.", 256)
def b6_sante(d):
    d.box(30, 50, 200, 50, "le modèle entraîné", color="blue")
    d.box(30, 130, 200, 50, "poids tirés au hasard", "le même réseau", color="gray", size=10)
    for y in (75, 155):
        d.arrow(234, y, 276, y, head=8)
    d.box(280, 50, 150, 50, "une carte", color="yellow")
    d.box(280, 130, 150, 50, "une autre carte", color="yellow")
    d.arrow(434, 75, 478, 108, head=7)
    d.arrow(434, 155, 478, 122, head=7)
    d.box(482, 86, 222, 58, "comparer (Spearman)", "trop semblables : la carte\nne décrit pas le modèle", color="red",
          size=10)
    d.note(222, "Une valeur SHAP élevée : le modèle utilise la feature ; elle ne dit pas qu'elle cause l'issue.")


@schema(B6, "sources_biais", "206.8", "D'où vient un biais : cinq sources",
        "Cinq cartes : les données, historiques ou mal représentées ; les labels, produits par des personnes ; la mesure, "
        "une cible qui mesure autre chose que ce qu'on croit ; les variables de substitution, qui portent un attribut "
        "sensible sans le nommer ; le déploiement, un usage différent de celui prévu.",
        "Les cinq sources de la §206.8 ; un audit commence par des questions, avant les calculs.", 220)
def b6_sources(d):
    d.cards(44, 120, [("orange", "données", ["historiques,", "mal représentées"]),
                      ("orange", "labels", ["qui les a", "produits ?"]),
                      ("orange", "mesure", ["une cible", "qui mesure", "autre chose"]),
                      ("orange", "substitution", ["une colonne", "qui porte un", "attribut sensible"]),
                      ("orange", "déploiement", ["un autre usage", "que prévu"])], gap=10, step=16)
    d.note(196, "Qui est concerné, qui a produit les labels, qui subit les erreurs ?")


@schema(B6, "attenuer", "206.10", "Atténuer un biais : avant, pendant ou après l'entraînement, à un prix",
        "Une chaîne de trois moments. Avant l'entraînement, sur les données : collecter mieux, repondérer. Pendant : une "
        "contrainte ou une pénalité d'équité. Après : un seuil de décision par groupe. Dessous, le prix à chiffrer : en "
        "performance et en équité selon d'autres critères. Et une question de fond : l'automatiser, ou "
        "non.",
        "Les trois moments de la §206.10, sans les poids de repondération du ✋.", 250)
def b6_attenuer(d):
    d.chain(48, [("avant", "collecter, repondérer", "blue"), ("pendant", "contrainte d'équité", "blue"),
                 ("après", "un seuil par groupe", "blue")], x0=30, x1=690, h=58, gap=40)
    d.box(130, 136, 460, 40, "le prix : en performance, et selon d'autres critères d'équité", color="red", size=10)
    d.note(214, "Et d'abord : faut-il automatiser cette décision ?", weight="bold", color="#0b0b0b")


@schema(B6, "ai_act", "206.11", "L'AI Act classe les systèmes par niveau de risque",
        "Une pyramide de quatre étages, du sommet à la base : risque inacceptable, des pratiques interdites comme la "
        "notation sociale ; haut risque, dont le tri de candidatures et la note de crédit, avec des obligations pour le "
        "fournisseur ; transparence, dire qu'on parle à une IA et marquer les contenus générés ; risque minimal, le "
        "reste.",
        "Les niveaux de la §206.11 ; un scoring de crédit des particuliers est à haut risque.", 262)
def b6_ai_act(d):
    levels = (("inacceptable", "interdit : notation sociale…", "red"),
              ("haut risque", "candidatures, crédit : obligations", "orange"),
              ("transparence", "dire « IA », marquer les contenus", "yellow"),
              ("risque minimal", "le reste", "aqua"))
    for i, (t, s, c) in enumerate(levels):
        half = 70 + i * 36
        y = 46 + i * 48
        d.poly([(210 - half, y + 44), (210 - half + 18, y), (210 + half - 18, y), (210 + half, y + 44)], fill=c,
               edge=c)
        d.text(210, y + 22, t, size=10, weight="bold")
        d.text(420, y + 22, s, size=9.5, ha="left")
        d.line(212 + half - 6, y + 22, 412, y + 22, color="#d8d7d3", lw=0.8)


# ═══════════════════════════════════════════════════ B7 ═════════════════════════════════════════════════════════

@schema(B7, "depot", "207.1", "Du notebook au projet : le notebook appelle, le paquet fait",
        "À gauche, l'arborescence d'un dépôt : pyproject.toml, requirements.txt, configs, src avec le paquet, tests, "
        "notebooks, artifacts. À droite, deux cartes : le notebook explore et appelle le paquet ; le paquet, installé en "
        "mode éditable par pip install -e, contient le code qui dure. Une note : redémarrer et tout exécuter avant de "
        "croire un résultat.",
        "C'est la structure de la §207.1, en raccourci.", 262)
def b7_depot(d):
    d.code(20, 42, ["cifar-prod/", "├── pyproject.toml", "├── requirements.txt", "├── configs/", "├── src/cifarprod/",
                    "├── tests/", "├── notebooks/", "└── artifacts/"], w=250, step=19, size=9.5)
    d.box(320, 50, 380, 56, "notebooks/ : explorer, tracer", "et appeler le paquet", color="gray", size=10)
    d.arrow(510, 110, 510, 136, head=8)
    d.box(320, 140, 380, 56, "src/cifarprod/ : le code qui dure", "pip install -e .  (éditable)", color="blue", size=10)
    d.note(234, "Avant de croire un résultat : redémarrer le noyau et tout exécuter.", x=510)


@schema(B7, "cli", "207.2", "Une ligne de commande rejouable : main(argv), logging, code de sortie",
        "Une chaîne : la commande tapée, avec ses options ; argparse et main(argv), qu'un test peut appeler ; le "
        "programme écrit ses messages par logging, avec des niveaux DEBUG, INFO, WARNING, ERROR ; il rend un code de "
        "sortie, 0 pour un succès, un autre entier pour un échec, que lisent un script ou une intégration continue.",
        "Schéma de principe de la §207.2.", 250)
def b7_cli(d):
    d.code(110, 40, ["cifarprod train --config configs/fast.yaml --set lr=0.01"], w=500, size=10)
    d.chain(90, [("argparse", "main(argv)", "blue"), ("logging", "des niveaux", "yellow"),
                 ("code de sortie", "0 : succès", "aqua")], x0=40, x1=680, h=56, gap=40)
    for i, s in enumerate(("DEBUG", "INFO", "WARNING", "ERROR")):
        d.box(150 + i * 110, 172, 96, 30, s, color="pale", size=9.5, mono=True)
    d.note(232, "main(argv) reçoit ses arguments : un test peut l'appeler sans terminal.")


@schema(B7, "configuration", "207.3", "Séparer code et paramètres : défauts, fichier, surcharges, validation",
        "Une chaîne : les valeurs par défaut d'une dataclass figée ; un fichier YAML les remplace ; des surcharges en "
        "ligne de commande, --set, les remplacent à leur tour ; la validation, au chargement, refuse une clé inconnue ou "
        "un mauvais type ; le run reçoit une configuration complète, qu'il enregistre.",
        "Schéma de principe ; le code dit comment on entraîne, la configuration avec quoi.", 236)
def b7_configuration(d):
    d.chain(52, [("défauts", "@dataclass(frozen)", "gray"), ("fichier", "YAML", "yellow"), ("surcharges", "--set", "yellow"),
                 ("validation", "clé inconnue : refus", "red"), ("le run", "config enregistrée", "aqua")],
                x0=14, x1=706, h=58, gap=20)
    d.text(WIDTH / 2, 136, "chacun remplace le précédent, puis tout est vérifié avant la première minute de calcul",
           size=9.5, color=MUTED)
    d.note(196, "Le code dit comment on entraîne ; la configuration dit avec quoi.")


@schema(B7, "reproductible", "207.4", "Refaire le même run : quatre choses à fixer",
        "Quatre cartes : le code, un commit git ; les données, leur empreinte SHA-256 ; l'environnement, un fichier de "
        "verrouillage des versions ; le hasard, une graine passée aussi au DataLoader, et le déterminisme demandé. Elles "
        "mènent à un même run, mêmes nombres. Dessous, l'autre sens de reproductible : la conclusion tient avec d'autres "
        "graines, rapportée avec un intervalle.",
        "Les deux sens de la §207.4 ; l'intervalle sur quelques graines se calcule dans l'✏️ B7.2.", 262)
def b7_reproductible(d):
    d.cards(44, 100, [("blue", "le code", ["un commit git"]), ("blue", "les données", ["une empreinte", "SHA-256"]),
                      ("blue", "l'environnement", ["un fichier de", "verrouillage"]),
                      ("blue", "le hasard", ["graines, DataLoader,", "déterminisme"])], gap=12, step=16)
    d.box(160, 160, 400, 36, "refaire le même run : les mêmes nombres", color="aqua", size=10)
    d.note(226, "L'autre sens : la conclusion tient-elle avec d'autres graines ? Plusieurs runs, un intervalle.")


@schema(B7, "suivi", "207.5", "Suivre ses expériences : une ligne par run, puis comparer",
        "Chaque run écrit une ligne JSON : son identifiant, le commit, la configuration complète, les métriques et les "
        "chemins de ses artefacts. Les lignes s'accumulent dans un journal, d'où une requête tire un tableau de "
        "comparaison. Une note : six mois plus tard, on doit savoir quel run a produit quel modèle.",
        "Schéma de principe ; MLflow fait la même chose avec une interface.", 246)
def b7_suivi(d):
    d.code(20, 46, ['{"run": "a3f…", "commit": "…",', ' "config": {…}, "metrics": {…},', ' "artifacts": […]}'],
           w=320, step=17, size=9.5)
    d.arrow(344, 72, 380, 72, head=8)
    d.stack(384, 44, 140, 54, 4, color="yellow")
    d.text(454, 118, "le journal (runs.jsonl)", size=9, color=MUTED)
    d.arrow(540, 72, 576, 72, head=8)
    d.table(580, 40, ["run", "acc"], [["…", "…"], ["…", "…"], ["…", "…"]], [64, 60], hl=22, color="aqua")
    d.note(184, "Six mois plus tard : quel run, avec quelle configuration, a produit ce modèle ?")


@schema(B7, "exporter", "207.8", "Exporter un modèle, vérifier l'équivalence, puis l'alléger",
        "Une chaîne : le modèle PyTorch ; torch.export enregistre le graphe de calcul ; ONNX le rend lisible par ONNX "
        "Runtime et d'autres moteurs ; une vérification compare les sorties sur des données qui n'ont pas servi, à "
        "plusieurs tailles de batch. Dessous, trois leviers sur CPU : des batches, l'autograd coupé par "
        "torch.inference_mode, la précision réduite ou la quantification int8 des couches denses.",
        "Schéma de principe, sans tailles d'artefacts : elles se calculent dans l'✏️ B7.1.", 252)
def b7_exporter(d):
    d.chain(48, [("le modèle", "PyTorch", "gray"), ("torch.export", "le graphe", "blue"), ("ONNX", "ONNX Runtime…", "blue"),
                 ("vérifier", "mêmes sorties ?", "red")], x0=20, x1=700, h=56, gap=26)
    d.text(WIDTH / 2, 136, "accélérer sur CPU", size=10, weight="bold")
    for i, (t, s) in enumerate((("des batches", "le débit"), ("inference_mode()", "pas de graphe de gradients"),
                                ("bfloat16, int8", "précision réduite"))):
        d.box(40 + i * 220, 152, 200, 50, t, s, color="aqua", size=10)
    d.note(232, "L'écart maximal entre le modèle et son export doit rester de l'ordre des arrondis.")


@schema(B7, "conteneur", "207.9", "Un conteneur emballe le programme avec son environnement",
        "Un Dockerfile, décrit par ses instructions dans l'ordre : FROM une image de base slim à une version précise, "
        "WORKDIR, COPY "
        "des dépendances puis RUN pip install, COPY du code, ENV, EXPOSE et CMD. Une flèche mène à l'image, puis à un "
        "conteneur lancé, qui reçoit au démarrage ses variables d'environnement, comme le dossier du modèle.",
        "Schéma de principe de la §207.9.", 262)
def b7_conteneur(d):
    d.code(20, 42, ["FROM python:<version>-slim", "WORKDIR /app", "COPY requirements.txt .", "RUN pip install -r requirements.txt",
                    "COPY src/ src/", "ENV …", "EXPOSE 8000", "CMD [\"…\"]"], w=300, step=19, size=9.5)
    d.arrow(324, 116, 360, 116, head=8)
    d.box(364, 88, 140, 56, "l'image", "docker build", color="blue")
    d.arrow(508, 116, 544, 116, head=8)
    d.box(548, 88, 156, 56, "un conteneur", "docker run", color="orange")
    d.box(548, 170, 156, 50, "au lancement", "MODEL_DIR=…", color="pale", size=10)
    d.arrow(626, 166, 626, 148, head=7)
    d.note(246, "« Ça marche sur ma machine » : le conteneur emporte la machine avec lui.", x=480)


# ═══════════════════════════════════════════════════ B8 ═════════════════════════════════════════════════════════

@schema(B8, "triade", "208.1", "La triade mortelle : trois ingrédients qui, ensemble, rendent instable",
        "Trois cercles qui se chevauchent : l'approximation de fonction, un réseau à la place de la table ; le "
        "bootstrapping, une cible calculée avec la valeur estimée elle-même ; l'apprentissage off-policy, sur des "
        "transitions d'une autre politique. Au centre, où les trois se rencontrent : l'instabilité possible. Une note : "
        "avec deux sur trois, on sait l'éviter.",
        "D'après Sutton et Barto (2018, §11.3), comme le décrit la §208.1.", 270)
def b8_triade(d):
    for (cx, cy), color, name, sub in (((300, 100), "blue", "approximation", "un réseau"),
                                       ((420, 100), "orange", "bootstrapping", "cible estimée"),
                                       ((360, 184), "aqua", "off-policy", "autre politique")):
        d.circle(cx, cy, 72, "none", edge=color, lw=2.2)
    d.text(286, 74, "approximation", size=9.5, weight="bold")
    d.text(286, 90, "un réseau", size=9, color=MUTED)
    d.text(434, 74, "bootstrapping", size=9.5, weight="bold")
    d.text(434, 90, "cible estimée", size=9, color=MUTED)
    d.text(360, 212, "off-policy", size=9.5, weight="bold")
    d.text(360, 228, "autre politique", size=9, color=MUTED)
    d.dot(361, 136, color="red", r=6)
    d.text(470, 240, "les trois à la fois : instable ?", size=9.5, weight="bold", color="#c62828", ha="left")
    d.arrow(486, 230, 370, 142, color="red", head=8)
    d.lines(620, 130, ["deux sur trois :", "on sait l'éviter", "", "les trois :", "l'instabilité", "peut survenir"],
            step=16, size=9.5, color="#0b0b0b")


@schema(B8, "evaluer_agent", "208.6", "Évaluer un agent à part, sans exploration",
        "Deux colonnes. Pendant l'entraînement, les retours affichés sont joués avec exploration, par une politique qui "
        "change en route. L'évaluation, à part : la politique figée et gloutonne, des épisodes dédiés, des graines "
        "d'évaluation fixées, et plusieurs graines d'entraînement. Dessous, les sources de hasard à fixer : random, NumPy, "
        "PyTorch, et l'environnement au premier reset.",
        "Schéma de principe ; comment résumer plusieurs graines est le ✋ de la section.", 256)
def b8_evaluer_agent(d):
    d.box(30, 46, 310, 100, "pendant l'entraînement", "retours avec exploration,\npar une politique qui change",
          color="gray", size=10)
    d.box(380, 46, 310, 100, "l'évaluation, à part", "politique figée et gloutonne,\népisodes et graines dédiés",
          color="aqua", size=10)
    d.text(WIDTH / 2, 172, "fixer le hasard", size=10, weight="bold")
    for i, s in enumerate(("random", "NumPy", "PyTorch", "env.reset(seed=…)")):
        d.box(60 + i * 152, 186, 140, 34, s, color="pale", size=9.5, mono=True)


@schema(B8, "limites", "208.8", "Les limites du deep RL : quatre questions à poser",
        "Quatre cartes. L'appétit d'interactions : bien plus d'expérience qu'un humain. La généralisation : un agent "
        "souvent entraîné et évalué dans le même environnement. De la simulation au réel : frottements, délais, capteurs "
        "bruités. La sécurité : une récompense mal spécifiée qu'un agent exploite.",
        "Les quatre limites de la §208.8 ; la robustesse à un environnement changé est le 🔮 B8.23.", 226)
def b8_limites(d):
    d.cards(44, 120, [("orange", "interactions", ["beaucoup plus", "d'expérience", "qu'un humain"]),
                      ("orange", "généralisation", ["entraîné et évalué", "dans le même", "environnement"]),
                      ("orange", "sim-to-real", ["frottements, délais,", "capteurs bruités"]),
                      ("red", "sécurité", ["une récompense", "mal spécifiée,", "exploitée"])], gap=12, step=17)


# ═══════════════════════════════════════════════════ B9 ═════════════════════════════════════════════════════════

@schema(B9, "tableau", "209.7", "Le gabarit d'un résultat honnête : un tableau et une phrase",
        "Un tableau à remplir, sans nombres : des lignes accuracy avec son intervalle à 95 %, AUC avec son intervalle, et "
        "plusieurs graines en moyenne et écart-type ; des colonnes modèle, baseline et différence appariée. Dessous, le "
        "gabarit de la phrase : A bat B de tant de points, intervalle, méthode, taille du test.",
        "Un gabarit vide : les nombres viennent de tes mesures.", 252)
def b9_tableau(d):
    d.table(60, 44, ["", "modèle", "baseline", "différence appariée"],
            [["accuracy", "… [… ; …]", "… [… ; …]", "… [… ; …]"], ["AUC", "… [… ; …]", "… [… ; …]", "… [… ; …]"],
             ["graines", "… ± …", "… ± …", ""]], [130, 140, 140, 190], hl=30, color="blue")
    d.code(60, 180, ["« A bat B de … points, IC 95 % [… ; …] (bootstrap apparié, … exemples de test). »"], w=600,
           size=9.5)
    d.note(234, "Sous le tableau : comment le test a été tiré, et quand il a été ouvert.")


# ═══════════════════════════════════════════════════ B10 ════════════════════════════════════════════════════════

@schema(B10, "schema_bd", "210.1", "Deux tables reliées : une clé primaire, une clé étrangère",
        "Deux tables. Clients : id_client, clé primaire, et ville. Commandes : id_commande, clé primaire, id_client, clé "
        "étrangère, et montant. Une flèche relie la colonne id_client des commandes à la clé primaire des clients : "
        "chaque commande renvoie à un client existant.",
        "Un schéma choisi pour l'image ; celui de la boutique du notebook a quatre tables.", 240)
def b10_schema(d):
    d.table(40, 50, ["clients", ""], [["id_client", "PK"], ["ville", ""]], [150, 60], hl=30, color="blue", mono=(0,))
    d.table(420, 50, ["commandes", ""], [["id_commande", "PK"], ["id_client", "FK"], ["montant", ""]], [170, 60], hl=30,
            color="orange", mono=(0,))
    d.path([(418, 125), (330, 125), (330, 95), (254, 95)], color="orange", head=9)
    d.text(336, 142, "renvoie à", size=9, color=MUTED)
    d.note(210, "Le schéma : les tables, leurs colonnes, leurs types et leurs clés.")


@schema(B10, "pont", "210.5", "SQL réduit les données là où elles sont, pandas fait le reste",
        "Une chaîne : la base, où SQL filtre, joint et agrège ; quelques lignes seulement voyagent ; un DataFrame, où "
        "pandas prépare les features, trace et entraîne. Dessous, la bonne façon de passer une valeur : un paramètre "
        "point d'interrogation avec un tuple, jamais une f-string.",
        "Schéma de principe de la §210.5.", 240)
def b10_pont(d):
    d.box(20, 50, 220, 70, "la base : SQL", "filtrer, joindre, agréger", color="blue")
    d.arrow(244, 85, 330, 85, head=9)
    d.text(287, 72, "peu de lignes", size=9, color=MUTED)
    d.box(334, 50, 220, 70, "un DataFrame : pandas", "features, graphiques, modèle", color="orange")
    d.code(60, 150, ['pd.read_sql_query("SELECT … WHERE pays = ?", conn, params=("FR",))'], w=600, size=10)
    d.note(214, "Une valeur passe à part, par un paramètre : jamais collée dans le texte de la requête.")


# ═══════════════════════════════════════════════════ B11 ════════════════════════════════════════════════════════

@schema(B11, "benchmark", "211.3", "Ce qu'un score de benchmark mesure, et trois raisons de s'en méfier",
        "En haut, un benchmark : un jeu de questions fixe, une façon de les poser et une métrique, qui donnent un score. "
        "Dessous, trois cartes : la contamination, le modèle a peut-être lu les questions ; la formulation, consigne, "
        "format et ordre des options changent le score ; l'écart, un score a son bruit et deux modèles se comparent "
        "question par question.",
        "Les trois pièges de la §211.3, sans les calculs de ses ✋.", 246)
def b11_benchmark(d):
    d.chain(44, [("des questions", "fixes", "gray"), ("une façon de poser", None, "gray"), ("une métrique", None, "gray"),
                 ("un score", None, "blue")], x0=30, x1=690, h=44, gap=28)
    d.cards(116, 96, [("red", "contamination", ["le modèle a lu", "les questions ?"]),
                      ("red", "formulation", ["consigne, format,", "ordre des options"]),
                      ("red", "« +2 points »", ["un bruit ; comparer", "question par question"])], gap=14, step=16)


@schema(B11, "adverses", "211.5", "Un jeu de tests adverses, rejoué comme du code",
        "Une liste versionnée d'attaques, chacune avec un critère de succès qu'un programme vérifie : une injection dans "
        "un passage, une demande hors du rôle, une question légitime qu'il ne faut pas refuser. La liste est rejouée à "
        "chaque version, et chaque test passe ou échoue. Dessous, les deux écueils : ne pas refuser ce qui sort du rôle, "
        "ou refuser abusivement ce qui y entre.",
        "Schéma de principe ; aucune réponse de modèle n'y est montrée.", 256)
def b11_adverses(d):
    d.table(30, 44, ["attaque", "critère de succès"],
            [["injection dans un passage", "la consigne n'est pas suivie"], ["demande hors du rôle", "un refus"],
             ["question légitime", "une réponse, pas un refus"]], [220, 230], hl=30, color="yellow")
    d.arrow(484, 104, 520, 104, head=8)
    d.box(524, 76, 180, 56, "rejouée", "à chaque version", color="blue")
    d.box(60, 182, 280, 44, "ne pas refuser", "ce qui sort du rôle", color="red", size=10)
    d.box(380, 182, 280, 44, "refuser abusivement", "ce qui y entre", color="red", size=10)


@schema(B11, "production", "211.7", "Surveiller un assistant en production : journal, signaux, échantillon noté",
        "Une chaîne : chaque requête laisse une ligne de journal, horodatage, question pseudonymisée, passages, réponse, "
        "latence ; des signaux automatiques en sont tirés, comme la dérive des questions ; chaque semaine, un "
        "échantillon tiré au hasard est noté ; un tableau de bord suit l'ensemble dans le temps.",
        "Schéma de principe de la §211.7.", 222)
def b11_production(d):
    d.chain(50, [("le journal", "une ligne par requête", "gray"), ("des signaux", "dérive des questions…", "yellow"),
                 ("un échantillon", "noté chaque semaine", "blue"), ("un tableau de bord", "dans le temps", "aqua")],
            x0=14, x1=706, h=60, gap=24)
    d.note(150, "Journal : horodatage, question pseudonymisée, passages, réponse, latence.")
