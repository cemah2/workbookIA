"""Schémas des fiches de schémas de la partie VI : ch. 25 à 29.

Rien ici ne donne la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮. Écartés pour cette raison : le nombre de
paramètres et les formes des autoencodeurs (✏️ 25.1, 25.3, 25.4), la compression chiffrée (🧮 25.9, 🧮 25.10), ce que
devient un autoencodeur entraîné sur une seule image ou face à un vêtement (🔮 25.14, 25.17), la carte latente et sa
grille (🎨 25.18, 25.33), les deux bouts du réglage β (✋ de la §25.11) ; l'effet du camion sur la table L (🔮 26.16),
les tailles de tables (✏️ 26.2, 🧮 26.9), les chemins appris au bord de la falaise (🔮 26.28) et la comparaison des
deux cibles du ✋ de la §26.7 ; le discriminateur optimal (∂ 27.5) ; l'image qu'excite chaque filtre (🔮 28.12, 🎨 28.14)
et les deux ✋ de la §28.2 ; la mémoire des datasets (✏️ 29.1, ✋ de la §29.3), leurs écarts d'accuracy (🔮 29.8,
29.9), le décalage du ✋ de la §29.7 et l'empreinte du ✋ de la §29.8.
"""

from __future__ import annotations

import numpy as np

from schemakit import MONO, MUTED, WIDTH, Frame, schema

C25, C26, C27, C28, C29 = "ch25_autoencodeurs", "ch26_rl", "ch27_gan", "ch28_creatif", "ch29_datasets"


# ═══════════════════════════════════════════════════ Ch. 25 ══════════════════════════════════════════════════════

@schema(C25, "detour", "25.1", "Un autoencodeur rend l'entrée elle-même, après un passage étroit",
        "En haut, un classifieur : une image entre, une classe sort. En dessous, un autoencodeur : une image entre, passe "
        "par un passage étroit, et la même image ressort, reconstruite. Trois cartes donnent ses usages : réduire la "
        "dimension, retirer le bruit, et, pour la variante variationnelle, fabriquer de nouvelles données.",
        "Schéma de principe : le code est appris pour son dataset, ce n'est pas un format de compression universel.", 294)
def c25_detour(d):
    d.text(80, 62, "classifieur", size=10, weight="bold", ha="left")
    d.chain(76, [("une image", None, "gray"), ("le réseau", None, "blue"), ("une classe", None, "aqua")],
            x0=200, x1=700, h=36, gap=40)
    d.text(80, 140, "autoencodeur", size=10, weight="bold", ha="left")
    d.box(200, 122, 110, 40, "une image", color="gray")
    d.poly([(330, 118), (420, 132), (420, 152), (330, 166)], fill="orange", edge="orange")
    d.poly([(440, 132), (530, 118), (530, 166), (440, 152)], fill="orange", edge="orange")
    d.text(430, 178, "passage étroit", size=9, color=MUTED)
    d.box(550, 122, 150, 40, "la même image", "reconstruite", color="gray", size=9.5)
    d.arrow(312, 142, 328, 142, head=6)
    d.arrow(532, 142, 548, 142, head=6)
    d.cards(198, 66, [("blue", "réduire la dimension", ["un résumé de", "quelques nombres"]),
                      ("blue", "retirer le bruit", ["des images", "nettoyées"]),
                      ("violet", "générer (VAE)", ["de nouvelles", "données"])], gap=14, step=15)


@schema(C25, "goulot", "25.3", "Encodeur, goulot, décodeur : la loss compare l'entrée à sa reconstruction",
        "Une chaîne : l'entrée x passe dans l'encodeur f, qui rend un code z de moins de nombres, le goulot ; le décodeur g "
        "rend x chapeau. Une flèche de retour compare x et x chapeau : c'est la loss de reconstruction, erreur "
        "quadratique ou cross-entropy binaire pixel par pixel. Aucune étiquette n'est nécessaire.",
        "Schéma de principe, sans tailles : compter les paramètres est l'exercice ✏️ 25.1.", 252)
def c25_goulot(d):
    d.box(20, 70, 96, 70, "x", "l'entrée", color="gray", size=12)
    d.poly([(140, 60), (260, 85), (260, 125), (140, 150)], fill="blue", edge="blue")
    d.text(200, 105, "encodeur f", size=10, weight="bold")
    d.box(282, 84, 76, 42, "z", "le goulot", color="orange", size=12)
    d.poly([(380, 85), (500, 60), (500, 150), (380, 125)], fill="blue", edge="blue")
    d.text(440, 105, "décodeur g", size=10, weight="bold")
    d.box(522, 70, 96, 70, "x̂", "reconstruite", color="gray", size=12)
    for x1, x2 in ((118, 138), (262, 280), (360, 378), (502, 520)):
        d.arrow(x1, 105, x2, 105, head=6)
    d.path([(570, 144), (570, 184), (68, 184), (68, 144)], color="red", head=8)
    d.text(320, 198, "loss de reconstruction : comparer x et x̂ (MSE, ou cross-entropy binaire par pixel)", size=9.5)
    d.note(232, "La cible est l'entrée elle-même : aucun label n'est nécessaire.")


@schema(C25, "profond", "25.4", "L'autoencodeur profond : de plus en plus étroit, puis de plus en plus large",
        "À gauche, des couches denses dessinées comme des barres verticales de hauteur décroissante jusqu'au goulot, puis "
        "croissante jusqu'à la sortie. À droite, le code PyTorch : une classe avec deux sous-modules, encoder et decoder, "
        "et deux remarques : le code z n'a pas d'activation, et la sortie est faite de logits pour BCEWithLogitsLoss.",
        "Hauteurs schématiques, sans nombre de neurones.", 262)
def c25_profond(d):
    heights = [150, 110, 70, 34, 70, 110, 150]
    for i, h in enumerate(heights):
        x = 30 + i * 44
        d.rect(x, 130 - h / 2, 26, h, "orange" if i == 3 else "blue", radius=3)
        if i < 6:
            d.arrow(x + 28, 130, x + 42, 130, head=5)
    d.text(30 + 3 * 44 + 13, 222, "z", size=11, **MONO)
    d.text(90, 222, "encoder", size=9.5, color=MUTED)
    d.text(260, 222, "decoder", size=9.5, color=MUTED)
    d.code(340, 52, ["class AE(nn.Module):", "    def __init__(self):", "        self.encoder = ...",
                     "        self.decoder = ...", "    def forward(self, x):",
                     "        return self.decoder(self.encoder(x))"], w=360, step=16, size=9)
    d.box(340, 170, 172, 52, "z sans activation", "négatif ou grand : permis", color="orange", size=9.5)
    d.box(528, 170, 172, 52, "sortie : des logits", "BCEWithLogitsLoss", color="blue", size=9.5)


@schema(C25, "convolutif", "25.7", "L'autoencodeur convolutif : réduire par convolution, agrandir par transposée",
        "Des blocs dessinés comme des images de plus en plus petites et de plus en plus épaisses : des convolutions à "
        "stride réduisent l'image jusqu'à un bloc latent. Puis des convolutions transposées l'agrandissent de nouveau "
        "jusqu'à une image de la taille de l'entrée.",
        "Schéma de principe, sans les formes : les suivre est l'exercice ✏️ 25.3.", 252)
def c25_convolutif(d):
    blocks = [(120, 3), (84, 6), (56, 9), (84, 6), (120, 3)]
    x = 40
    centers = []
    for i, (s, k) in enumerate(blocks):
        color = "orange" if i == 2 else ("gray" if i in (0, 4) else "blue")
        for j in range(k):
            d.rect(x + j * 4, 118 - s / 2 + j * 2, s * 0.8, s, color, radius=2, z=2 + j)
        centers.append(x + s * 0.4 + k * 2)
        x += s * 0.8 + k * 4 + 40
    for i in range(4):
        a, b = centers[i] + blocks[i][0] * 0.4 + blocks[i][1] * 2 + 6, centers[i + 1] - blocks[i + 1][0] * 0.4 - 6
        d.arrow(a, 118, b, 118, head=7, color="blue" if i < 2 else "aqua")
    d.text(centers[1] - 40, 206, "convolutions à stride : réduire", size=9.5, color=MUTED)
    d.text(centers[3] + 40, 206, "convolutions transposées : agrandir", size=9.5, color=MUTED)
    d.text(centers[2], 46, "le bloc latent", size=9.5, weight="bold")
    d.note(236, "La sortie a la taille de l'entrée : c'est ce que règlent le padding et l'output_padding.")


@schema(C25, "anomalies", "25.11", "Détecter des anomalies avec l'erreur de reconstruction, et ses trois pièges",
        "Une chaîne : entraîner l'autoencodeur sur des données normales ; mesurer l'erreur de reconstruction d'un exemple, "
        "qui sert de score d'anomalie ; fixer un seuil sur des erreurs de validation normales, par exemple leur 99ᵉ "
        "centile ; évaluer avec la ROC-AUC. Dessous, trois cartes de pièges : un autoencodeur trop capable reconstruit "
        "tout ; une anomalie simple est parfois mieux reconstruite ; un modèle génératif peut juger plus probables des "
        "données d'un autre domaine.",
        "Ce sont la méthode et les pièges de la §25.11 ; le 🔬 25.37 les met à l'épreuve.", 270)
def c25_anomalies(d):
    d.chain(52, [("entraîner", "sur du normal", "blue"), ("le score", "erreur de reconstruction", "orange"),
                 ("un seuil", "99ᵉ centile du normal", "yellow"), ("évaluer", "ROC-AUC (ch. 3)", "aqua")],
            x0=14, x1=706, h=56, gap=24)
    d.cards(138, 112, [("red", "trop capable", ["il reconstruit tout,", "anomalies comprises"]),
                       ("red", "anomalie simple", ["une image presque vide", "peut passer mieux"]),
                       ("red", "autre domaine", ["une vraisemblance", "parfois plus haute"])], gap=14, step=16)


# ═══════════════════════════════════════════════════ Ch. 26 ══════════════════════════════════════════════════════

@schema(C26, "entre_deux", "26.1", "Entre le supervisé et le non supervisé : apprendre par récompense",
        "Trois cartes. L'apprentissage supervisé reçoit la bonne réponse pour chaque exemple. Le non supervisé n'en reçoit "
        "aucune. L'apprentissage par renforcement reçoit seulement une récompense, après ses actions, et apprend par "
        "essais et erreurs, comme un animal qu'on dresse.",
        "Le renforcement est un cadre, que des dizaines d'algorithmes savent résoudre.", 210)
def c26_entre_deux(d):
    d.cards(48, 120, [("gray", "supervisé", ["la bonne réponse", "pour chaque exemple"]),
                      ("orange", "renforcement", ["une récompense, après", "coup : essais et", "erreurs"]),
                      ("gray", "non supervisé", ["aucune réponse"])], gap=16, step=17)
    d.note(192, "Le renforcement n'est pas un algorithme mais un cadre, avec des dizaines d'algorithmes.")


@schema(C26, "morpion", "26.2", "Apprendre un jeu sans savoir que c'est un jeu : nous sommes l'environnement",
        "À gauche, l'amie qui apprend, l'agent, avec ses notes privées. À droite, nous, l'environnement. De nous vers elle "
        "partent le plateau, la liste des coups permis et un nombre qui récompense son dernier coup ; d'elle vers nous "
        "part un coup. Elle ne connaît ni les règles ni le but, seulement la consigne de chercher les grandes "
        "récompenses.",
        "C'est le morpion de la §26.2.1, sans ses récompenses chiffrées.", 252)
def c26_morpion(d):
    d.box(30, 70, 190, 90, "l'amie : l'agent", "cherche les grandes\nrécompenses", color="blue")
    d.box(40, 178, 170, 40, "ses notes privées", color="pale", size=9.5)
    d.box(500, 70, 190, 90, "nous : l'environnement", "connaît les règles", color="orange")
    for i, s in enumerate(("le plateau", "les coups permis", "une récompense")):
        d.arrow(496, 80 + i * 22, 224, 80 + i * 22, head=7)
        d.text(360, 74 + i * 22, s, size=9.5)
    d.arrow(224, 150, 496, 150, head=8, color="blue")
    d.text(360, 142, "un coup", size=9.5, weight="bold")
    d.note(238, "Elle ne connaît ni les règles ni le but : seulement des nombres.")


@schema(C26, "table_l", "26.5", "La table L : une ligne par état, une colonne par action",
        "Une table : une ligne par plateau, une colonne par tuile à retourner, toutes les valeurs à 0 au départ. Dans "
        "chaque état, l'agent joue la colonne de plus grande valeur, au hasard entre les ex æquo. À la fin de la partie, "
        "chaque coup joué reçoit une valeur, d'autant plus grande que la victoire est venue vite.",
        "Schéma de principe, au départ de l'apprentissage ; ce qu'y fait le camion est le 🔮 26.16.", 262)
def c26_table_l(d):
    rows = [["plateau 1", "0", "0", "0", "0"], ["plateau 2", "0", "0", "0", "0"], ["plateau 3", "0", "0", "0", "0"],
            ["…", "", "", "", ""]]
    bottom = d.table(30, 50, ["état", "tuile 1", "tuile 2", "tuile 3", "…"], rows, [96, 66, 66, 66, 50], hl=28,
                     color="blue")
    d.text(210, bottom + 18, "au départ : toutes les valeurs à 0", size=9, color=MUTED)
    d.box(420, 56, 286, 60, "jouer", "la colonne de plus grande valeur\n(au hasard entre les ex æquo)", color="aqua",
          size=10)
    d.box(420, 134, 286, 60, "en fin de partie", "chaque coup joué reçoit une valeur :\nplus grande si la partie est courte",
          color="orange", size=10)


@schema(C26, "deux_cibles", "26.7", "Q-learning et SARSA : la même mise à jour, deux cibles",
        "Deux colonnes. Le Q-learning vise r plus gamma fois le maximum de Q sur les actions de l'état suivant : il est "
        "off-policy et apprend la valeur de la meilleure politique. SARSA vise r plus gamma fois Q de l'action a prime "
        "réellement tirée : il est on-policy et apprend la valeur de la politique qu'il joue, exploration comprise.",
        "Ce sont les deux formules de la §26.7, sans valeurs : la comparaison chiffrée est le ✋ et l'✏️ 26.4.", 240)
def c26_deux_cibles(d):
    for i, (title, target, kind, sub, color) in enumerate((
            ("Q-learning", "r + γ · max Q(s', ·)", "off-policy", "la valeur de la meilleure politique", "blue"),
            ("SARSA", "r + γ · Q(s', a')", "on-policy", "la valeur de la politique jouée", "orange"))):
        x = 30 + i * 345
        d.box(x, 48, 315, 40, title, color=color)
        d.code(x + 30, 100, [target], w=255, size=10.5)
        d.text(x + 157, 148, "a' : l'action que la politique ε-greedy tire" if i else "a' : la meilleure de s'",
               size=9, color=MUTED)
        d.box(x + 30, 166, 255, 50, kind, sub, color="pale", size=10)


@schema(C26, "table_reseau", "26.8", "Quand la table devient trop grande, on calcule les valeurs",
        "À gauche, une table de valeurs, une case par couple état et action, qui grandit avec le nombre d'états. Une "
        "flèche mène à droite : un réseau de neurones reçoit l'état et rend une valeur par action. On ne range plus les "
        "valeurs, on les calcule.",
        "Schéma de principe ; les tailles de tables se calculent dans ✏️ 26.2 et 🧮 26.9.", 236)
def c26_table_reseau(d):
    d.grid(40, 60, [[""] * 6 for _ in range(5)], c=24, fill="pale")
    d.text(112, 196, "une case par état et action", size=9, color=MUTED)
    d.text(112, 212, "et le nombre d'états explose", size=9, color=MUTED)
    d.arrow(210, 120, 270, 120, head=10)
    d.box(290, 96, 90, 48, "l'état", color="gray")
    d.network(410, 76, [3, 4, 3], dx=70, dy=26, r=8, colors=["gray", "blue", "orange"])
    d.arrow(382, 120, 400, 120, head=6)
    d.text(560, 186, "une valeur par action", size=9.5, weight="bold")
    d.note(222, "On ne range plus les valeurs, on les calcule.", x=520)


@schema(C26, "rejeu", "26.9", "Le rejeu d'expérience : apprendre sur des transitions tirées au hasard",
        "L'agent joue et range chaque transition s, a, r, s prime, fin dans une mémoire de capacité fixe, d'où les plus "
        "anciennes sortent. Des mini-batches tirés au hasard dans cette mémoire servent à apprendre : chaque transition "
        "sert plusieurs fois et des transitions qui se suivent ne sont plus côte à côte. Un réseau cible, copie figée "
        "recopiée de temps en temps, calcule les cibles.",
        "C'est le schéma de DQN décrit dans la §26.9.", 262)
def c26_rejeu(d):
    d.box(20, 70, 120, 56, "l'agent joue", color="blue")
    d.arrow(144, 98, 180, 98, head=8)
    d.text(80, 142, "range chaque", size=9, color=MUTED)
    d.text(80, 158, "(s, a, r, s', fin)", size=9, **MONO)
    d.group(186, 54, 250, 88, "la mémoire de rejeu (capacité fixe)", color="orange")
    for k in range(8):
        d.rect(198 + k * 29, 84, 24, 40, "orange" if k in (1, 4, 6) else "pale", radius=3)
    d.text(311, 158, "les plus anciennes sortent", size=9, color=MUTED)
    d.arrow(440, 98, 480, 98, head=8)
    d.box(484, 70, 220, 56, "un mini-batch au hasard", "pour apprendre", color="orange")
    d.box(484, 170, 220, 56, "le réseau cible", "copie figée, recopiée parfois", color="pale")
    d.arrow(594, 166, 594, 130, head=7)
    d.text(470, 200, "calcule les cibles", size=9, color=MUTED, ha="right")


@schema(C26, "applications", "26.10", "Deux applications : le go et l'image de synthèse",
        "Deux cartes. Le go : AlphaGo, en 2016, apprenait sur des parties humaines avec un réseau de politique, un réseau "
        "de valeur et une recherche arborescente de Monte-Carlo ; AlphaGo Zero, en 2017, n'a reçu que les règles et a "
        "tout appris contre lui-même. L'image de synthèse : l'équation du transport de la lumière ressemble à celle de "
        "Bellman, et sert à apprendre où lancer les rayons utiles.",
        "Dans l'auto-apprentissage, l'adversaire fait partie de l'environnement de chaque joueur.", 236)
def c26_applications(d):
    d.cards(46, 136, [("blue", "le go", ["AlphaGo (2016) : parties humaines,", "politique, valeur et MCTS",
                                         "AlphaGo Zero (2017) : les règles", "seules, puis jouer contre soi"]),
                      ("orange", "l'image de synthèse", ["le transport de la lumière", "ressemble à Bellman :",
                                                         "apprendre où lancer", "les rayons utiles"])],
            x0=40, x1=680, gap=30, step=17)
    d.note(212, "Auto-apprentissage : l'adversaire fait partie de l'environnement de chaque joueur.")


@schema(C26, "graines", "26.12", "Rapporter un résultat de RL : plusieurs graines, une moyenne et un intervalle",
        "À gauche, cinq courbes d'apprentissage schématiques, une par graine, très différentes les unes des autres, et "
        "leur moyenne avec une bande d'intervalle. À droite, la liste de ce qu'un résultat sérieux donne : plusieurs "
        "graines, au moins cinq ; une moyenne et un intervalle par bootstrap ; la configuration complète ; les mêmes "
        "graines d'évaluation pour toutes les méthodes.",
        "Courbes inventées pour l'image, schématiques.", 262)
def c26_graines(d):
    f = Frame(d, 40, 54, 300, 160, xlim=(0, 100), ylim=(0, 1.05))
    f.axes("épisodes", "retour")
    rng = np.random.default_rng(3)
    xs = np.linspace(0, 100, 60)
    curves = []
    for k in range(5):
        rate = 0.025 + 0.02 * k / 4
        y = (1 - np.exp(-rate * xs)) * (0.7 + 0.06 * k) + rng.normal(0, 0.04, xs.size)
        curves.append(np.clip(y, 0, 1))
        f.curve(xs, curves[-1], color="#b8b6b0", lw=1.0)
    mean, std = np.mean(curves, 0), np.std(curves, 0)
    d.poly(list(zip(f.px(xs), f.py(mean + std))) + list(zip(f.px(xs[::-1]), f.py((mean - std)[::-1]))), fill="blue",
           z=2)
    f.curve(xs, mean, color="blue", lw=2.2)
    d.text(190, 244, "5 graines (gris), leur moyenne et une bande", size=9, color=MUTED)
    d.lines(540, 70, ["plusieurs graines (au moins cinq)", "une moyenne et un intervalle (bootstrap)",
                      "la configuration complète", "les mêmes graines d'évaluation", "pour toutes les méthodes"],
            step=26, size=10, color="#0b0b0b")


# ═══════════════════════════════════════════════════ Ch. 27 ══════════════════════════════════════════════════════

@schema(C27, "generer", "27.1", "Générer : un nouveau bruit, un nouvel échantillon",
        "Plusieurs bruits z tirés au hasard entrent dans le générateur, gardé seul après l'entraînement ; chacun donne un "
        "échantillon nouveau. Le discriminateur, en pointillés, est jeté. Dessous, un piège : les échantillons ne contiennent pas "
        "plus d'information que les données d'entraînement ; ils complètent un jeu réel, par exemple pour une classe "
        "rare.",
        "Schéma de principe ; les deux réseaux s'entraînent ensemble dans la suite du chapitre.", 252)
def c27_generer(d):
    for i in range(3):
        y = 56 + i * 46
        d.box(30, y, 90, 34, f"bruit z{i + 1}", color="pale", size=9.5)
        d.arrow(124, y + 17, 214, 112, head=7)
        d.arrow(366, 112, 456, y + 17, head=7)
        d.box(460, y, 140, 34, f"échantillon {i + 1}", color="aqua", size=9.5)
    d.box(220, 84, 140, 56, "le générateur", "gardé", color="orange")
    d.box(606, 84, 108, 56, "D : jeté", "le discriminateur", color="gray", ls="--", size=10)
    d.note(222, "Piège : pas plus d'information que les vraies données ; ils complètent un jeu réel, sans le remplacer.")


@schema(C27, "antagonistes", "27.3", "Antagonistes : D fait monter la même fonction de valeur, G la fait baisser",
        "Une fonction de valeur V au centre. Le discriminateur D pousse vers le haut ; le générateur G pousse vers le "
        "bas. À gauche, la lecture fausse, des complices qui progressent ensemble, barrée ; à droite, la lecture exacte, "
        "des adversaires, celle de la théorie des jeux et de l'article de Goodfellow et coll. en 2014.",
        "Schéma de principe ; le discriminateur optimal se dérive dans ∂ 27.5.", 250)
def c27_antagonistes(d):
    d.box(260, 100, 200, 56, "V(D, G)", "une seule fonction de valeur", color="yellow")
    d.arrow(360, 96, 360, 50, head=10, color="blue")
    d.text(372, 60, "D la fait monter", size=10, weight="bold", ha="left")
    d.arrow(360, 160, 360, 206, head=10, color="orange")
    d.text(372, 196, "G la fait baisser", size=10, weight="bold", ha="left")
    d.box(20, 100, 200, 56, "des complices ?", "progresser ensemble", color="gray", size=10)
    d.line(30, 128, 210, 128, color="red", lw=1.6)
    d.box(500, 100, 200, 56, "des adversaires", "la lecture exacte", color="aqua", size=10)
    d.note(232, "La théorie des jeux : des joueurs aux intérêts opposés (Goodfellow et coll., 2014).")


@schema(C27, "conditionnel", "27.9", "Le GAN conditionnel donne la même information y aux deux réseaux",
        "En haut, le générateur reçoit un bruit z et un label y, par exemple 7, et rend une image. En bas, le "
        "discriminateur juge des couples image et label : un vrai 7 avec le label 7 est vrai, un vrai 7 présenté avec "
        "le label 3 devient un faux. Le label entre par un embedding appris, concaténé au bruit, ou ajouté à l'image "
        "comme un canal.",
        "C'est le principe de Mirza et Osindero (2014), l'ancêtre du conditionnement par le texte.", 270)
def c27_conditionnel(d):
    d.box(30, 50, 90, 36, "bruit z", color="pale", size=9.5)
    d.box(30, 96, 90, 36, "label y", color="yellow", size=9.5)
    d.arrow(124, 68, 186, 88, head=7)
    d.arrow(124, 114, 186, 96, head=7)
    d.box(190, 66, 140, 52, "générateur G", "(z, y)", color="orange")
    d.arrow(334, 92, 380, 92, head=8)
    d.box(384, 66, 120, 52, "une image", "du chiffre y", color="aqua", size=9.5)
    d.box(190, 160, 140, 52, "discriminateur D", "juge (x, y)", color="blue", size=9.5)
    d.box(384, 146, 320, 34, "un vrai 7 avec le label 7 : vrai", color="aqua", size=9.5)
    d.box(384, 190, 320, 34, "un vrai 7 avec le label 3 : faux", color="red", size=9.5)
    d.arrow(334, 178, 380, 163, head=7)
    d.arrow(334, 194, 380, 207, head=7)
    d.note(250, "Le label entre par un embedding appris : concaténé au bruit dans G, un canal de plus dans D.")


# ═══════════════════════════════════════════════════ Ch. 28 ══════════════════════════════════════════════════════

@schema(C28, "inverser", "28.1", "Un réseau entraîné est une fonction dérivable de son entrée",
        "Deux panneaux. À gauche, l'entraînement : l'image est fixe, le gradient modifie les poids. À droite, ce "
        "chapitre : les poids sont figés, le gradient modifie l'image. Dessous, quatre usages du même calcul : comprendre "
        "un filtre, tromper un réseau, l'expliquer, comparer deux images.",
        "Schéma de principe de la §28.1.", 252)
def c28_inverser(d):
    for i, (title, img, weights, ci, cw) in enumerate((("entraîner", "image fixe", "les poids bougent", "gray", "orange"),
                                                       ("ce chapitre", "l'image bouge", "poids figés", "orange", "gray"))):
        x = 30 + i * 345
        d.text(x + 157, 50, title, size=10.5, weight="bold")
        d.box(x, 66, 130, 56, img, color=ci, size=9.5)
        d.arrow(x + 134, 94, x + 176, 94, head=7)
        d.box(x + 180, 66, 130, 56, "le réseau", weights, color=cw, size=10)
    d.cards(150, 70, [("blue", "comprendre", ["que détecte", "ce filtre ?"]), ("blue", "tromper", ["exemples", "adversariaux"]),
                      ("blue", "expliquer", ["Grad-CAM", "(bonus B6)"]), ("blue", "comparer", ["losses", "perceptuelles"])],
            gap=12, step=15)


@schema(C28, "montee", "28.2", "Visualiser un filtre : une montée de gradient sur l'image",
        "Une boucle. Une image de bruit entre dans le réseau, coupé après la couche voulue, aux poids figés. On résume la "
        "réponse du filtre cible par un nombre, son activation, la moyenne des carrés de sa carte. Son gradient par "
        "rapport à l'image dit comment changer chaque pixel ; on fait un pas pour monter, puis on recommence. Une note : "
        "sans régularisation, l'image tourne au bruit de haute fréquence.",
        "Schéma de principe ; l'image obtenue pour chaque filtre est à découvrir dans le 🔮 28.12.", 262)
def c28_montee(d):
    d.chain(60, [("l'image", "au départ, du bruit", "orange"), ("le réseau coupé", "poids figés", "gray"),
                 ("le filtre cible", "sa carte", "blue"), ("l'activation", "moyenne des carrés", "yellow")],
            x0=14, x1=706, h=58, gap=26)
    d.path([(620, 122), (620, 160), (90, 160), (90, 122)], color="orange", head=9)
    d.text(355, 174, "le gradient par rapport à l'image : un pas pour monter", size=9.5, weight="bold")
    d.note(214, "Sans précaution, l'image tourne au bruit de haute fréquence :",
           "des décalages, un flou et des octaves la régularisent.")


@schema(C28, "reve", "28.3", "Le deep dream part d'une photo et fait monter plusieurs couches",
        "Une photo entre dans le réseau. On additionne, avec des poids, les activations de plusieurs couches, des "
        "précoces et des profondes. Le gradient renforce dans la photo ce qui ressemble déjà un peu à un motif appris : "
        "des traits pour les couches précoces, des yeux et des museaux pour les profondes. Un masque limite le rêve à une "
        "zone. Un réseau ne rêve que de ce qu'il a appris.",
        "Schéma de principe ; le détail des octaves est en annexe repliée.", 262)
def c28_reve(d):
    d.box(20, 80, 110, 60, "une photo", color="orange")
    d.arrow(134, 110, 170, 110, head=8)
    for i, (name, sub) in enumerate((("précoce", "des traits"), ("moyenne", None),
                                     ("profonde", "yeux, museaux"))):
        d.box(160 + i * 124, 80, 116, 60, f"couche {name}", sub, color="blue", size=9)
        d.arrow(218 + i * 124, 144, 345 + (i - 1) * 30, 174, head=6)
    d.box(250, 176, 230, 40, "une somme pondérée", color="yellow", size=10)
    d.box(548, 80, 158, 60, "un masque", "le rêve dans une zone", color="pale", size=10)
    d.line(484, 196, 627, 196)
    d.line(627, 196, 627, 144)
    d.path([(250, 196), (75, 196), (75, 144)], color="orange", head=8)
    d.text(160, 210, "le gradient", size=9, color=MUTED)
    d.note(244, "Un réseau ne rêve que de ce qu'il a appris : ImageNet-1k compte beaucoup de races de chiens.")


@schema(C28, "aujourdhui", "28.6", "De Gatys à la diffusion : optimiser des pixels, ou des poids une fois",
        "Quatre cartes, de gauche à droite. Le deep dream et le transfert de style de Gatys optimisent les pixels d'une "
        "image, en des centaines de pas. Le transfert rapide, de Johnson ou AdaIN, entraîne une fois les poids d'un "
        "réseau, puis une passe avant suffit. La diffusion guidée entraîne une fois un débruiteur sur des centaines de "
        "millions d'images légendées, puis génère en des dizaines de passes.",
        "Ce sont les lignes du tableau de la §28.6.", 246)
def c28_aujourdhui(d):
    d.cards(70, 120, [("orange", "deep dream", ["les pixels", "d'une photo", "des centaines", "de pas"]),
                      ("orange", "Gatys", ["les pixels", "d'une image", "des centaines", "de pas"]),
                      ("blue", "transfert rapide", ["les poids,", "une fois", "puis une passe", "avant"]),
                      ("blue", "diffusion guidée", ["un débruiteur,", "une fois", "puis des dizaines", "de passes"])],
            gap=12, step=17)
    d.line(20, 56, 352, 56, color="orange", lw=2)
    d.text(186, 46, "optimiser l'image", size=9.5, weight="bold")
    d.line(368, 56, 700, 56, color="blue", lw=2)
    d.text(534, 46, "entraîner des poids, une fois", size=9.5, weight="bold")
    d.note(222, "Leurs briques sont partout : losses perceptuelles, statistiques de style, gradients sur l'entrée.")


# ═══════════════════════════════════════════════════ Ch. 29 ══════════════════════════════════════════════════════

@schema(C29, "partir_existant", "29.1", "D'abord l'existant, la collecte en dernier recours, et trois réflexes",
        "Une chaîne de trois choix dans l'ordre : un modèle déjà entraîné, ajusté sur nos données ; un entraînement complet "
        "sur un dataset choisi ; la collecte, en dernier recours. Dessous, trois réflexes : lire les règles du dataset, "
        "licence et données personnelles ; l'inspecter à la main ; se souvenir qu'une liste de liens vieillit vite.",
        "C'est l'ordre de la §29.1 ; les licences CC BY, CC BY-NC et « recherche seulement » y sont décrites.", 250)
def c29_existant(d):
    d.chain(50, [("un modèle existant", "ajusté (bonus B1)", "aqua"), ("un dataset choisi", "entraînement complet", "blue"),
                 ("collecter", "en dernier recours", "orange")], x0=30, x1=690, h=56, gap=40)
    d.cards(132, 96, [("yellow", "lire les règles", ["licence, données", "personnelles, retraits"]),
                      ("yellow", "inspecter à la main", ["fautes, cases vides,", "classes d'un exemple"]),
                      ("yellow", "liens qui vieillissent", ["des datasets naissent,", "d'autres disparaissent"])],
            gap=14, step=16)


@schema(C29, "propres", "29.2", "MNIST et Fashion-MNIST : des images propres, loin du monde réel",
        "Trois cartes. MNIST : des chiffres centrés, nets, sans fond. Fashion-MNIST : le même format, des vêtements. Le "
        "monde réel : des fonds, des angles, des écritures et des appareils variés. Une note : un bon score sur MNIST ne "
        "dit presque rien de ce que le modèle fera ailleurs.",
        "Schéma de principe ; les écarts mesurés sont à prédire dans les 🔮 29.8 et 29.9.", 220)
def c29_propres(d):
    d.cards(48, 112, [("gray", "MNIST", ["des chiffres centrés,", "nets, sans fond"]),
                      ("gray", "Fashion-MNIST", ["le même format,", "des vêtements"]),
                      ("orange", "le monde réel", ["fonds, angles,", "écritures, appareils"])], gap=16, step=17)
    d.note(196, "Un bon score sur MNIST ne dit presque rien de ce que le modèle fera ailleurs.")


@schema(C29, "bibliotheques", "29.3", "Des datasets en une ligne : quatre bibliothèques",
        "Quatre cartes : scikit-learn avec ses trois familles, les datasets livrés load, téléchargés fetch et générés "
        "make ; keras.datasets ; torchvision.datasets ; Hugging Face datasets avec load_dataset. Dessous, un piège : une "
        "taille annoncée se vérifie en la mesurant.",
        "Les noms viennent de la §29.3.", 236)
def c29_bibliotheques(d):
    d.cards(48, 130, [("blue", "scikit-learn", ["load_* : livrés", "fetch_* : téléchargés", "make_* : générés"]),
                      ("blue", "Keras", ["keras.datasets", "MNIST, CIFAR,", "IMDB, Reuters…"]),
                      ("blue", "torchvision", ["torchvision.datasets", "des images"]),
                      ("blue", "Hugging Face", ["load_dataset(…)", "le Hub"])], gap=12, step=17)
    d.note(204, "Piège : une taille annoncée vieillit et se trompe ; elle se mesure (len, shape).")


@schema(C29, "collections", "29.4", "Où chercher un dataset en 2026",
        "En haut, quatre sources actuelles : le Hugging Face Hub, avec une dataset card, une licence et des versions ; "
        "Kaggle, avec un compte et une clé d'API ; OpenML et fetch_openml ; le dépôt UCI refait. En bas, barrées, des "
        "sources fermées : deeplearning.net, DataMarket et Papers with Code, fermé en 2025.",
        "D'après l'encadré « les collections » de la §29.4.", 232)
def c29_collections(d):
    d.cards(48, 100, [("aqua", "Hugging Face Hub", ["dataset card,", "licence, versions"]),
                      ("aqua", "Kaggle", ["un compte et", "une clé d'API"]),
                      ("aqua", "OpenML", ["fetch_openml"]), ("aqua", "dépôt UCI", ["refait"])], gap=12, step=17)
    for i, s in enumerate(("deeplearning.net", "DataMarket", "Papers with Code (2025)")):
        x = 100 + i * 180
        d.box(x, 172, 160, 36, s, color="gray", size=9.5)
        d.line(x + 8, 190, x + 152, 190, color="red", lw=1.5)
    d.text(WIDTH / 2, 222, "des sources fermées", size=9, color=MUTED)


@schema(C29, "retires", "29.5", "Des datasets célèbres retirés ou restreints",
        "Une frise : MS-Celeb-1M retiré en 2019, des photos sans consentement ; 80 Million Tiny Images retiré en 2020, "
        "pour des labels racistes et injurieux ; LAION-5B retiré fin 2023, puis republié nettoyé en 2024 sous le nom "
        "Re-LAION-5B. À part, CelebA, réservé à la recherche non commerciale. Une note : une copie sur un miroir reste un "
        "problème.",
        "D'après l'encadré « des datasets retirés ou restreints » de la §29.5.", 240)
def c29_retires(d):
    d.line(60, 110, 660, 110, color="#b8b6b0", lw=2)
    for x, year, name, sub in ((110, "2019", "MS-Celeb-1M", "sans consentement"),
                               (300, "2020", "80 Million Tiny Images", "labels injurieux"),
                               (490, "fin 2023", "LAION-5B", "liens illicites"),
                               (630, "2024", "Re-LAION-5B", "republié nettoyé")):
        d.dot(x, 110, color="red" if year != "2024" else "aqua", r=6)
        d.text(x, 92, year, size=10, weight="bold")
        d.text(x, 132, name, size=9.5)
        d.text(x, 148, sub, size=9, color=MUTED)
    d.box(170, 172, 380, 36, "CelebA : réservé à la recherche non commerciale", color="yellow", size=9.5)
    d.note(226, "Une copie sur un miroir reste un problème : vérifier l'histoire d'un dataset fait partie du choix.")


@schema(C29, "decalages", "29.7", "Trois décalages de distribution, et le seul moyen de les voir",
        "Trois cartes. Le décalage des entrées, covariate shift : par exemple une autre caméra. Le décalage des classes, "
        "label shift : des classes plus ou moins fréquentes. Le décalage de la relation entre les deux, concept shift : "
        "le même mot change de sens. Dessous : seul un jeu de test qui vient d'ailleurs les révèle.",
        "Ce sont les trois familles de la §29.7, avec des exemples choisis pour l'image.", 226)
def c29_decalages(d):
    d.cards(48, 116, [("blue", "les entrées", ["covariate shift", "une autre caméra"]),
                      ("orange", "les classes", ["label shift", "des fréquences", "qui changent"]),
                      ("violet", "la relation", ["concept shift", "le même mot change", "de sens"])], gap=16, step=17)
    d.note(204, "Seul un jeu de test qui vient d'ailleurs les révèle.")


@schema(C29, "data_card", "29.8", "Une data card en six questions, et un téléchargement vérifié",
        "En haut, six cartes : d'où viennent les données, quoi, sous quelles conditions, pour quoi, avec quelles limites, "
        "comment l'obtenir à l'identique. En bas, une chaîne : télécharger le fichier, calculer son empreinte SHA-256, "
        "la comparer à l'empreinte attendue ; si elles diffèrent, refuser le fichier.",
        "Ce sont les questions de la §29.8 ; ce que change un octet est le ✋ de la section.", 250)
def c29_data_card(d):
    d.cards(46, 82, [("blue", "d'où ?", ["source, date"]), ("blue", "quoi ?", ["variables,", "labels"]),
                     ("blue", "conditions ?", ["licence,", "retraits"]), ("blue", "pour quoi ?", ["usages"]),
                     ("blue", "limites ?", ["biais,", "défauts"]), ("aqua", "à l'identique ?", ["le script"])],
            gap=8, step=16)
    d.chain(158, [("télécharger", None, "gray"), ("SHA-256", "du fichier", "yellow"),
                  ("comparer", "à l'attendue", "yellow"), ("garder ou refuser", None, "aqua")],
            x0=30, x1=690, h=50, gap=30)
    d.note(232, "Une empreinte notée dans la data card garantit qu'on travaille sur les mêmes octets.")
