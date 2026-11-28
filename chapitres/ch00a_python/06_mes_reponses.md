# 0A · Mes réponses

> Ta copie de ce fichier est dans `mon_travail/ch00a_python/06_mes_reponses.md` (créée par `python tools/start_chapter.py 0A`) : c'est **elle** que tu remplis, et c'est elle que Claude lit s'il corrige ton travail (prompt P9).
> Écris ta démarche, pas seulement le résultat : une réponse juste pour une mauvaise raison ne vaut rien en entretien.

## 🧠 Quiz

### 0A.Q1 — Cellules, noyau, « Tout exécuter » et terminal : vrai ou faux

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q2 — Le workbook : où j'écris, comment je vérifie

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q3 — Que vaut cette expression ? Types et opérateurs

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q4 — Liste, tuple, dict, set ou Counter ?

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q5 — Conditions, boucles, compréhensions : qu'affiche ce code ?

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q6 — Paramètres, valeurs par défaut, *args et **kwargs

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q7 — Lire une signature : annotations, Callable, lambda, fermeture

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q8 — Quel outil de la bibliothèque standard pour quelle tâche ?

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :
- 6 :

### 0A.Q9 — Classes : self, méthodes spéciales, héritage, yield

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q10 — NumPy : dtype, shape, vue ou copie, images

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q11 — axis, broadcasting, reshape et graine

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :

### 0A.Q12 — pandas, matplotlib, git, pytest : quelle commande pour quoi ?

- 1 :
- 2 :
- 3 :
- 4 :
- 5 :
- 6 :

## ✏️ Papier-crayon

Reporte ensuite chaque réponse dans le bloc « Partie 0 » du notebook qui suit la partie concernée (`answer_0A_1a = ...`) pour la vérifier.

### Ex 0A.1 — Évaluer des expressions à la main : //, %, **, conversions

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :
- g :

### Ex 0A.2 — Indices et tranches à la main : listes, tuples, chaînes

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :
- g :
- h :

### Ex 0A.3 — Dérouler une boucle et une compréhension pas à pas

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :

### Ex 0A.4 — Un groupby à la main sur huit manchots

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :

### Ex 0A.5 — Mini-batches : combien de batches, de quelle taille, combien de mises à jour ?

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :

### Ex 0A.6 — Portée, valeurs par défaut et arguments nommés : qui vaut quoi ?

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :

### Ex 0A.7 — Formes NumPy à la main : indexation, réductions, reshape

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :
- g :
- h :
- i :

### Ex 0A.8 — Broadcasting : compatibles ou non, et quelle forme ?

Démarche (tableau de suivi des variables, calculs…) :


Réponses :

- a :
- b :
- c :
- d :
- e :
- f :
- g :

## 🗣️ 🛠️ Réflexion et outils

### Ex 0A.9 — Liste Python ou array NumPy : l'expliquer en cinq lignes

(cinq lignes au plus)


### Ex 0A.10 — Premier commit propre depuis le terminal

- Couleur du fichier dans `git status`, avant et après `git add` :
- Sortie de `git log --oneline -3` :

```text

```

- Différence entre `git add` et `git commit` (une phrase) :

### Ex 0A.11 — .gitignore : ce qui ne doit jamais entrer dans le dépôt

| Fichier | Versionner ou ignorer ? | Pourquoi |
|---|---|---|
| `03_notebook.ipynb` | | |
| `.ipynb_checkpoints/…` | | |
| `mylearn/utils.py` | | |
| `mylearn/__pycache__/…` | | |
| `notes/idees.md` | | |
| `.env` | | |
| `models/cnn_cifar.pt` | | |
| `data_perso/releve_bancaire.csv` | | |

Mon `mon_travail/.gitignore` :

```text

```

- Et si `.env` avait déjà été commité :

### Ex 0A.12 — Une branche pour essayer sans risque (aperçu)

- Question 3 (la ligne est-elle encore là sur `main` ?) :
- Sortie de `git log --oneline -3` après la fusion :

```text

```

- `git branch -d` ou `-D` :

## 💼 Entretien

Écris les mots-clés de ta réponse, puis entraîne-toi à la dire en une minute.

### 0A.E1 — Data analyst, data scientist, ML engineer : qui fait quoi, avec quels outils ?



### 0A.E2 — Liste, tuple, dictionnaire ou ensemble : comment choisir ?



### 0A.E3 — Pourquoi vectoriser avec NumPy plutôt qu'écrire une boucle ?



### 0A.E4 — Ton notebook est-il reproductible ? « Tout exécuter », graine, versions



### 0A.E5 — Ton workflow git : commit, branche, pull request



## 📝 Notes sur le notebook

Ce qui m'a bloqué, ce que j'ai compris, les questions à poser (par exercice) :
