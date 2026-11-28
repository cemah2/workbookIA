#!/usr/bin/env python
"""Write the three notebooks of 00_setup/ from one source (session 80, day 1).

    python tools/chapters/build_setup_notebooks.py          # demo.ipynb, demo_solutions.ipynb, hello_ml.ipynb

- ``demo.ipynb``: the check of the installation in less than 60 seconds (no download: Penguins, MNIST and
  synthetic data only), a first slider on Penguins (``wb.widgets.explore``), ``wb.check`` in its three states,
  the mechanism of ``mylearn``, and a last cell that starts chapter 0A (``start_chapter.py``), never the syllabus;
- ``demo_solutions.ipynb``: the answers of demo.1 to demo.4 (``wb.record``), harvested by ``build_answers.py``;
- ``hello_ml.ipynb``: twenty minutes before 0A: a first prediction on Penguins with a scikit-learn model, the
  learner's own penguin, an accuracy, ten digits of MNIST predicted, and the map of the workbook (« tu es ici »).

The last cell of the demo copies the files of 0A into mon_travail/ for the learner; when the notebook is executed
by a tool (``tools/run_all_notebooks.py`` sets ``WB_HEADLESS=1``), it only simulates the copy (``--dry-run``), so
that the generation never writes into mon_travail/ (BIBLE §7).

After a rebuild: ``python tools/run_all_notebooks.py 00_setup/demo_solutions.ipynb --inplace`` then
``python tools/build_answers.py 00_setup/demo_solutions.ipynb``; ``run_all_notebooks.py 00_setup/demo.ipynb
00_setup/hello_ml.ipynb`` must pass (the first-day test does it).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from nbbuild import badge, code, md, setup_cell, write_notebook  # noqa: E402

SETUP = ROOT / "00_setup"

# ------------------------------------------------------------------------------------------------ shared cells
START_0A = '''
# ▶️ Commencer le chapitre 0A : copie le notebook et ta librairie dans mon_travail/ (jamais écrasés)
import os

headless = bool(os.environ.get("WB_HEADLESS"))          # exécuté par un outil, sans personne au clavier
script = ROOT / "tools" / "start_chapter.py"
extra = ["--dry-run"] if headless else []
for args in (["--init"], ["0A"]):
    run = subprocess.run([sys.executable, str(script), *args, *extra], cwd=ROOT, capture_output=True, text=True)
    print(run.stdout.strip() or run.stderr.strip())
    print()

copy = ROOT / "mon_travail" / "ch00a_python" / "03_notebook.ipynb"
if IN_COLAB:
    print("👉 Ta copie du notebook 0A est dans ton Google Drive :")
    print("   Mon Drive › workbookIA › mon_travail › ch00a_python › 03_notebook.ipynb")
    print("   Trois clics : drive.google.com → ce fichier → clic droit → Ouvrir avec → Google Colaboratory.")
    print("   (Le badge « Open in Colab » d’un notebook ouvre la version du dépôt : ce que tu y écris n’est pas gardé.)")
else:
    print(f"👉 Ta copie du notebook 0A : {copy}")
    print("   Ouvre-la dans Jupyter (le panneau de gauche : mon_travail › ch00a_python › 03_notebook.ipynb).")
print("👉 La fiche du chapitre se lit sur GitHub : chapitres/ch00a_python/01_fiche.md (commence par « L’essentiel »).")
if headless:
    print("ℹ️ Exécution automatique (WB_HEADLESS) : simulation seulement, rien n’a été copié.")
'''

PENGUIN_SLIDER = '''
import matplotlib.pyplot as plt
import numpy as np
from wb import widgets as wbw

clean = penguins.dropna(subset=["flipper_length_mm", "bill_length_mm"]).reset_index(drop=True)
ORDER = np.random.default_rng(0).permutation(len(clean))       # un ordre fixé une fois : n grandit, l'échantillon s'étend
COLORS = dict(zip(sorted(clean["species"].unique()), wb.plot.CATEGORICAL))


def draw_sample(ax, n=40):
    sample = clean.iloc[ORDER[:n]]
    for species, group in sample.groupby("species"):
        ax.scatter(group["flipper_length_mm"], group["bill_length_mm"], s=22, color=COLORS[species],
                   edgecolor="white", linewidth=0.5, label=species)
    mean = sample["flipper_length_mm"].mean()
    ax.axvline(mean, color=wb.plot.TEXT_MUTED, linestyle="--")
    ax.set_xlim(170, 235)                 # repère fixe : les axes ne bougent pas quand n change
    ax.set_ylim(30, 62)
    ax.set_xlabel("longueur des nageoires (mm)")
    ax.set_ylabel("longueur du bec (mm)")
    ax.set_title(f"{n} manchots : nageoires en moyenne {mean:.1f} mm")
    ax.legend(loc="lower right", fontsize=8)


wbw.explore(draw_sample, n=(5, len(clean), 5))
plt.show()
'''


def demo_cells() -> list:
    return [
        md("# 00 · Démo : vérifier que tout fonctionne (1 minute)\n\n" + badge("00_setup/demo.ipynb") + """

Ce notebook vérifie ton installation, sur Colab comme sur ton ordinateur, et finit **dans le chapitre 0A**.
Menu **Exécution → Tout exécuter** (*Runtime → Run all*) : il doit aller jusqu'au bout sans erreur, en moins
d'une minute (rien n'est téléchargé). Si tu suis [`JOUR_1.md`](JOUR_1.md), tu es à l'étape 3.

| Étape | Ce que tu vérifies |
|---|---|
| 1. Setup | Python, les bibliothèques, la graine aléatoire, le device (CPU ou GPU) |
| 2. Données | les datasets du dépôt se chargent ; un premier curseur à bouger |
| 3. `wb.check` | une réponse juste passe ✅, une réponse fausse échoue ❌ avec une piste, un exercice pas fait affiche ⏳ |
| 4. mylearn | le mécanisme de ta future librairie et de ses tests |
| 5. Commencer | la dernière cellule prépare ta copie du chapitre 0A |
"""),
        md("""## 1. Setup

Chaque notebook du workbook commence par **la même cellule**. Sur Colab, elle monte ton Google Drive, récupère la
dernière version du dépôt (`git pull`) ou le clone la première fois, puis appelle `wb.setup()`. En local, elle
retrouve simplement le dossier du dépôt.

`FAST_MODE = True` garde des calculs courts (sous-échantillons, peu d'epochs) : c'est le mode par défaut, pensé
pour un CPU."""),
        setup_cell("demo"),
        md("""> 💡 Le rapport ci-dessus doit afficher tes versions de Python et des bibliothèques. Une ligne ⚠️ signale
> une version différente de celle du workbook : en général ça marche quand même, mais des résultats peuvent varier
> légèrement.

## 2. Les données

Tous les datasets se chargent avec une fonction de `wb.datasets`, et chacun a sa fiche descriptive (*data card*)
dans `data/cards/`. Les trois ci-dessous sont dans le dépôt : rien à télécharger. Les autres (California Housing,
les textes de Holmes et de Verne, les taches solaires, Fashion-MNIST, CIFAR-10, les environnements de jeu) arrivent
dans les chapitres qui s'en servent."""),
        code("wb.datasets.list_datasets()"),
        md("""### Palmer Penguins (tabulaire)
344 manchots de 3 espèces, mesurés sur trois îles de l'Antarctique. Il y a des valeurs manquantes : c'est voulu,
on apprendra à les traiter."""),
        code('penguins = wb.datasets.load_penguins()\nprint(penguins.shape)\npenguins.head()'),
        md("""### Ton premier curseur

Dans les notebooks, certaines cellules te laissent **faire varier** un paramètre et regarder. Ici : le nombre de
manchots `n` que l'on regarde. Avant de bouger le curseur, devine : la moyenne (la ligne en pointillés) bouge-t-elle
beaucoup entre 5 et 40 manchots ? Entre 200 et 340 ?

(Sur GitHub, ou quand le notebook tourne sans personne au clavier, la cellule affiche à la place une grille de
quatre valeurs de `n` : c'est normal.)"""),
        code(PENGUIN_SLIDER),
        md("""### MNIST (images de chiffres, 28 × 28)
Versionné dans le dépôt. En FAST_MODE, on ne charge qu'un sous-échantillon."""),
        code('X_mnist, y_mnist = wb.datasets.load_mnist("train", n=wb.by_mode(fast=2000, full=60000))\n'
             'print(X_mnist.shape, X_mnist.dtype, "labels:", y_mnist[:10])\n'
             'wb.plot.show_images(X_mnist[:16], labels=y_mnist[:16], ncols=8, title="MNIST")\nplt.show()'),
        md("""### Données synthétiques
Générées à la demande avec une graine : on contrôle tout (bruit, nombre de points, forme). Elles servent à voir
une idée avant de l'appliquer à de vraies données."""),
        code('''generators = {
    "moons": wb.synth.make_moons(200, noise=0.1),
    "circles": wb.synth.make_circles(200, noise=0.06),
    "blobs": wb.synth.make_blobs(200, centers=3),
    "spirals": wb.synth.make_spirals(300, n_classes=3),
    "xor": wb.synth.make_xor(200),
}
fig, axes = plt.subplots(1, 5, figsize=(13, 2.8))
for ax, (name, (X, y)) in zip(axes, generators.items()):
    for k in range(y.max() + 1):
        ax.scatter(X[y == k, 0], X[y == k, 1], s=8)
    ax.set_title(name)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
plt.show()'''),
        md("""## 3. Vérifier ses réponses avec `wb.check`

Dans les notebooks d'exercices, tu compares ta réponse à la solution **sans jamais la voir** : `wb.check` compare
une empreinte (*hash*) de ta valeur à celle de la solution.

**Ex demo.1** : combien de manchots contient le dataset ?"""),
        code('n_penguins = len(penguins)\nwb.check("demo.1", n_penguins)'),
        md("""**Ex demo.2** : quelle est la longueur moyenne des nageoires (`flipper_length_mm`), arrondie à 1 décimale, en
ignorant les valeurs manquantes ?

Voici d'abord une réponse **fausse**, pour voir le message : il donne une piste sans révéler la réponse."""),
        code('wrong_answer = penguins["flipper_length_mm"].sum()  # oops: a sum, not a mean\nwb.check("demo.2", wrong_answer)'),
        code('right_answer = penguins["flipper_length_mm"].mean()  # pandas ignores missing values\nwb.check("demo.2", right_answer)'),
        md("""**Ex demo.3** : quelle espèce a la masse moyenne la plus élevée ? Tant que la réponse vaut `...`, l'exercice est
marqué ⏳ (pas encore fait), sans erreur."""),
        code('heaviest_species = ...  # TODO (try it: penguins.groupby("species")["body_mass_g"].mean())\nwb.check("demo.3", heaviest_species)'),
        md("""**Ex demo.4** : une fonction pas encore écrite lève `NotImplementedError`. Le bloc `with wb.attempt(...)` l'affiche
comme ⏳ au lieu d'arrêter le notebook : c'est ce qui permet de faire « Tout exécuter » même quand rien n'est
rempli."""),
        code('''def count_islands(df):
    """Return the number of distinct islands in the dataset."""
    # TODO: replace the line below with your code
    raise NotImplementedError("count_islands() is not written yet")


with wb.attempt("demo.4"):
    wb.check("demo.4", count_islands(penguins))'''),
        md("""## 4. mylearn : ta librairie

Au fil des chapitres, tu construis ta propre librairie de machine learning, `mylearn`, dans `mon_travail/mylearn/`
(ton espace : les mises à jour du dépôt n'y touchent jamais). Elle n'existe pas encore : c'est normal, la dernière
cellule la crée."""),
        code('mylearn = wb.load_mylearn("learner", missing_ok=True)\nwith wb.attempt("demo.5"):\n    print(mylearn._example.mean([1, 2, 3, 4]))'),
        md("""Une **implémentation de référence** existe dans `solutions/mylearn_ref/` : c'est elle qu'utilisent les notebooks de
solutions. Les tests `pytest` comparent chaque fonction de mylearn à une bibliothèque de confiance (ici
`numpy.mean`). Le même test tourne sur **ton** code (`--impl=learner`, par défaut) ou sur **la référence**
(`--impl=ref`) :"""),
        code('''mylearn_ref = wb.load_mylearn("ref", alias="mylearn_ref")
print("reference mean:", mylearn_ref._example.mean([1, 2, 3, 4]))
for impl in ["ref", "learner"]:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_example_mylearn.py", f"--impl={impl}", "-q",
         "-p", "no:cacheprovider", "--color=no"],
        cwd=ROOT, capture_output=True, text=True,
    )
    print(f"--impl={impl}:", result.stdout.strip().splitlines()[-1])'''),
        md("""Pour `--impl=learner`, les tests sont ignorés (*skipped*) tant que ta librairie n'existe pas. Tu écriras `mean`
dans `mon_travail/mylearn/_example.py` en 0A.26, une fois les fonctions et les exceptions vues : les 5 tests
passeront alors.

## ✅ Bilan

Si toutes les cellules ont tourné, ton environnement est prêt :
- [ ] le rapport de setup affiche Python et les bibliothèques ;
- [ ] les manchots, MNIST et les données synthétiques se chargent, le curseur (ou sa grille) s'affiche ;
- [ ] `demo.1` ✅, `demo.2` ❌ puis ✅, `demo.3` et `demo.4` ⏳ ;
- [ ] les tests passent avec `--impl=ref`.

**Pour aller plus loin** (facultatif, plus facile après les premiers pas pandas de 0A, partie E) : remplace le `...`
de demo.3 et écris `count_islands` (demo.4), puis relance les cellules : tu dois obtenir ✅.

## 5. Commencer

La cellule suivante crée ta librairie `mon_travail/mylearn/` et tes fichiers de suivi (`--init`), puis copie le
notebook du chapitre 0A dans `mon_travail/ch00a_python/`. Elle n'écrase jamais un fichier existant : tu peux la
relancer sans risque. Elle t'indique ensuite où ouvrir **ta copie** (le pas à pas avec les clics :
[`JOUR_1.md`](JOUR_1.md), étape 5).

Si tu n'as encore jamais vu un modèle apprendre, fais d'abord [`hello_ml.ipynb`](hello_ml.ipynb) (20 minutes) :
une première prédiction, pour savoir où tout cela mène."""),
        code(START_0A),
    ]


def demo_solutions_cells() -> list:
    return [
        md("# 00 · Démo : corrigé et réponses\n\n" + badge("00_setup/demo_solutions.ipynb") + """

Notebook de **solutions** de la démo. Chaque cellule taguée `answer` appelle `wb.record(...)`, qui enregistre une
empreinte de la bonne réponse ; `python tools/build_answers.py` récolte ces empreintes dans `src/wb/answers.json`.
C'est le même mécanisme que pour tous les chapitres."""),
        setup_cell("demo"),
        code('penguins = wb.datasets.load_penguins()\nflippers = penguins["flipper_length_mm"]'),
        md("**Ex demo.1** : nombre de manchots."),
        code('wb.record("demo.1", len(penguins))', tags=["answer"]),
        md("""**Ex demo.2** : longueur moyenne des nageoires, 1 décimale, valeurs manquantes ignorées. `Series.mean()` ignore
les `NaN` par défaut. Erreurs classiques : la somme au lieu de la moyenne ; remplacer les valeurs manquantes par
0."""),
        code('''wb.record(
    "demo.2",
    flippers.mean(),
    decimals=1,
    mistakes={
        "tu as calculé une somme ; la moyenne divise par le nombre de valeurs": flippers.sum(),
        "les valeurs manquantes ont été comptées comme des zéros ; ignore-les (dropna)": flippers.fillna(0).mean(),
    },
)''', tags=["answer"]),
        md("**Ex demo.3** : espèce la plus lourde en moyenne."),
        code('mean_mass = penguins.groupby("species")["body_mass_g"].mean()\nprint(mean_mass.round(0))\nwb.record("demo.3", mean_mass.idxmax())',
             tags=["answer"]),
        md("**Ex demo.4** : nombre d'îles distinctes."),
        code('''def count_islands(df):
    """Return the number of distinct islands in the dataset."""
    return df["island"].nunique()


wb.record("demo.4", count_islands(penguins))''', tags=["answer"]),
        md("**mylearn** : la référence passe ses tests."),
        code('''result = subprocess.run([sys.executable, "-m", "pytest", "tests/test_example_mylearn.py", "--impl=ref",
                         "-q", "-p", "no:cacheprovider", "--color=no"], cwd=ROOT, capture_output=True, text=True)
print(result.stdout.strip().splitlines()[-1])'''),
    ]


# ------------------------------------------------------------------------------------------------ hello_ml
HELLO_TREE = '''
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
X = known[FEATURES]            # ce que le modèle voit : quatre mesures par manchot
y = known["species"]           # ce qu'il doit deviner : l'espèce

model = DecisionTreeClassifier(max_depth=3, random_state=0)
model.fit(X, y)                # « apprendre » = fit : le modèle lit les 333 exemples

print("Le modèle a appris. Il distingue :", list(model.classes_))
'''

HELLO_PREDICT = '''
import pandas as pd

# Mesure un manchot imaginaire : bec 45 mm de long, 15 mm d'épaisseur, nageoires 210 mm, 4 500 g
mine = pd.DataFrame([[45.0, 15.0, 210.0, 4500.0]], columns=FEATURES)
print("Mon manchot est un", model.predict(mine)[0])

# Change les quatre nombres et relance la cellule : arrive-t-on à faire un Adelie ? Un Chinstrap ?
# (Repères : un Adelie a un bec court (≈ 39 mm) et épais (≈ 18 mm) ; un Chinstrap un bec long et épais.)
'''

HELLO_BOUNDARY = '''
fig, ax = plt.subplots(figsize=(7, 4.5))
X2 = known[["flipper_length_mm", "bill_length_mm"]].to_numpy()
two = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X2, y)
wb.plot.plot_decision_boundary(two, X2, y.to_numpy(), ax=ax,
                               title="Ce que le modèle a appris (deux mesures sur quatre)")
ax.plot([mine["flipper_length_mm"][0]], [mine["bill_length_mm"][0]], marker="*", color=wb.plot.TEXT, markersize=18,
        label="mon manchot")
ax.set_xlabel("longueur des nageoires (mm)")
ax.set_ylabel("longueur du bec (mm)")
ax.legend(loc="lower right")
plt.show()
'''

HELLO_ACCURACY = '''
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
honest = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_train, y_train)   # n'a jamais vu X_test
accuracy = (honest.predict(X_test) == y_test).mean()
print(f"Sur {len(X_test)} manchots jamais vus, le modèle trouve l'espèce {accuracy:.0%} du temps.")
'''

HELLO_MNIST = '''
from sklearn.linear_model import LogisticRegression

X_img, y_img = wb.datasets.load_mnist("train", n=3000, flatten=True, normalize=True)   # 3 000 chiffres de 28 × 28 pixels
X_new, y_new = wb.datasets.load_mnist("test", n=200, flatten=True, normalize=True)      # 200 autres, jamais vus
digits = LogisticRegression(max_iter=300).fit(X_img, y_img)                             # une minute au plus sur CPU
predictions = digits.predict(X_new)
print(f"Chiffres reconnus sur les 200 nouveaux : {(predictions == y_new).mean():.0%}")

wrong = np.flatnonzero(predictions != y_new)[:2]                 # deux erreurs, pour les voir
shown = np.concatenate([np.arange(8), wrong])
wb.plot.show_images(X_new[shown].reshape(-1, 28, 28), labels=y_new[shown], preds=predictions[shown], ncols=10,
                    title="Ce que le modèle a lu : en vert, juste ; en rouge, sa lecture (et le vrai chiffre entre parenthèses)")
plt.show()
'''

HELLO_MAP = '''
fig, ax = plt.subplots(figsize=(11, 2.2))
stations = [("0A\\nPython", 22), ("0B\\nMaths", 17), ("1 à 6\\nFondations", 72), ("7 à 11\\nConcepts", 74),
            ("12 à 15\\nton arbre", 72), ("16 à 20\\nton réseau", 74), ("21 à 24\\nimages, textes", 72),
            ("25 à 29\\ngénératif, RL", 86), ("B1 à B8\\nTransformers, LLM", 135), ("Projet\\nfinal", 41)]
x = 0.0
for i, (label, hours) in enumerate(stations):
    color = wb.plot.CATEGORICAL[1] if "ton " in label else wb.plot.CATEGORICAL[0]
    ax.barh(0, hours, left=x, height=0.6, color=color, alpha=0.35 + 0.5 * (i == 0), edgecolor="white")
    narrow = hours < 30                              # 0A et 0B sont étroits : le seul numéro, en petit
    ax.text(x + hours / 2, 0, label.split("\\n")[0] if narrow else label, ha="center", va="center",
            fontsize=7 if narrow else 8)
    x += hours
ax.annotate("tu es ici", xy=(11, -0.32), xytext=(60, -0.55), fontsize=10, fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color=wb.plot.TEXT))
ax.set_xlim(0, x)
ax.set_ylim(-0.8, 0.9)
ax.set_yticks([])
ax.set_xlabel("heures d'exercices du parcours complet (≈ 670 h ; avec les lectures et les projets ≈ 920 h ; parcours rapide ≈ 550 h)")
ax.set_title("Ce que tu viens de faire en boîte noire, tu l'écriras toi-même : l'arbre au ch. 13, le réseau aux ch. 16 à 18")
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
plt.show()
'''


def hello_cells() -> list:
    return [
        md("# 00 · Hello ML : ta première prédiction (20 minutes)\n\n" + badge("00_setup/hello_ml.ipynb") + """

Avant d'apprendre Python (0A) et les maths (0B), **vois** ce que ces deux chapitres préparent : un modèle qui apprend
à reconnaître l'espèce d'un manchot à partir de quatre mesures, puis un autre qui lit des chiffres manuscrits.
Rien à écrire : exécute les cellules une à une (`Maj + Entrée`), lis les commentaires, et **change les nombres**
là où on te le propose. Chaque notion nouvelle est expliquée en deux lignes ; tout le reste viendra en son temps.

Si tu suis [`JOUR_1.md`](JOUR_1.md), tu es à l'étape 4. Il n'y a aucun exercice noté ici : c'est une visite."""),
        md("""## 1. Setup

La même cellule que dans tous les notebooks (sur Colab, elle monte ton Google Drive ; en local, elle retrouve le
dossier du dépôt). Elle affiche un rapport : les versions, et la graine aléatoire qui rend les résultats
reproductibles."""),
        setup_cell("demo"),
        md("""## 2. Des manchots dans un tableau

Un **dataset** est un tableau : une ligne par exemple (ici un manchot), une colonne par mesure. Les 344 manchots de
Palmer ont été mesurés par des biologistes sur trois îles de l'Antarctique. Quelques mesures manquent : pour cette
visite, on garde les 333 manchots complets."""),
        code('''import matplotlib.pyplot as plt
import numpy as np

penguins = wb.datasets.load_penguins()
known = penguins.dropna().reset_index(drop=True)      # on garde les manchots dont toutes les mesures sont connues
print(f"{len(known)} manchots complets ; espèces :", known["species"].value_counts().to_dict())
known.head()'''),
        md("""## 3. Un modèle qui apprend

En machine learning, on ne programme pas les règles (« si le bec dépasse 45 mm alors… ») : on donne des **exemples**
(les mesures et l'espèce de chaque manchot) et un algorithme en déduit les règles lui-même. Ici, un **arbre de
décision** : une suite de questions « la mesure dépasse-t-elle tel seuil ? », apprise à partir des exemples.

Deux mots à retenir, qui reviennent partout : `fit` (apprendre à partir des exemples) et `predict` (deviner pour un
nouveau cas)."""),
        code(HELLO_TREE),
        md("""## 4. Ta première prédiction

Le modèle n'a jamais vu ce manchot-là ; il applique ce qu'il a appris. Modifie les quatre nombres, relance : tu fais
« tourner un modèle de ML ». C'est exactement le geste d'un data scientist, en plus petit."""),
        code(HELLO_PREDICT),
        md("""Pour **voir** ce que l'arbre a appris, on le réentraîne sur deux mesures seulement (sinon il faudrait quatre
dimensions) et on colorie le plan par l'espèce qu'il prédit en chaque point. Les frontières sont des droites
horizontales et verticales : des seuils sur une mesure, les questions de l'arbre. L'étoile noire, c'est ton
manchot."""),
        code(HELLO_BOUNDARY),
        md("""## 5. A-t-il raison souvent ?

Un modèle qui a *vu* un manchot n'a aucun mérite à le reconnaître. Pour mesurer honnêtement, on met **un quart des
manchots de côté** avant d'apprendre, puis on compte la proportion de bonnes réponses sur ceux-là : l'**accuracy**
(le taux de bonnes réponses)."""),
        code(HELLO_ACCURACY),
        md("""> Un chiffre autour de 95 % : bien, mais un seul chiffre ne dit pas *quelles* erreurs le modèle fait, ni si le
> tirage des manchots mis de côté était favorable. Le chapitre 3 (mesurer la qualité) et le chapitre 8 (entraînement
> et test) sont consacrés à ces questions ; tu écriras toi-même cette mesure au ch. 3 (`mylearn.metrics`).

## 6. Et des images ?

Le même geste marche sur des images : une image de 28 × 28 pixels, c'est une ligne de 784 nombres (le gris de chaque
pixel). Un modèle linéaire apprend à lire des chiffres manuscrits (MNIST) sur 3 000 exemples, puis on lui en montre
200 nouveaux."""),
        code(HELLO_MNIST),
        md("""> Les deux dernières images montrent deux erreurs : regarde-les, elles sont souvent ambiguës pour un humain aussi.
> Aux chapitres 16 à 18, ton réseau de neurones écrit en NumPy fera mieux ; au ch. 21, un réseau convolutif
> dépassera 99 %.

## 7. Où tu en es

Tu viens d'utiliser deux modèles **en boîte noire** : scikit-learn a fait le travail. Le workbook t'apprend à les
écrire toi-même, et à les évaluer honnêtement. Pour cela il te faut Python (0A : lire et écrire les quelques lignes
ci-dessus sans aide) et un peu de maths (0B : ce qu'est une moyenne, une pente, une probabilité)."""),
        code(HELLO_MAP),
        md("""## Et maintenant

1. Reviens dans [`demo.ipynb`](demo.ipynb) et exécute sa **dernière cellule** (elle prépare ta copie du chapitre 0A),
   ou lance `python tools/start_chapter.py 0A` dans un terminal.
2. Ouvre la fiche du chapitre 0A sur GitHub : [`chapitres/ch00a_python/01_fiche.md`](../chapitres/ch00a_python/01_fiche.md),
   « L'essentiel en 10 lignes » d'abord.
3. Quand 0A te paraîtra long, reviens ici : change les nombres du manchot, et souviens-toi que c'est pour ça."""),
    ]


def main() -> int:
    write_notebook(SETUP / "demo.ipynb", demo_cells())
    write_notebook(SETUP / "demo_solutions.ipynb", demo_solutions_cells())
    write_notebook(SETUP / "hello_ml.ipynb", hello_cells())
    print("✅ 00_setup/demo.ipynb, demo_solutions.ipynb, hello_ml.ipynb écrits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
