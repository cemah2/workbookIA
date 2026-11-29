# Ton premier jour (45 minutes)

De la page GitHub à la première cellule du chapitre 0A, dans **ta** copie, sans rien installer : six étapes, une
seule fenêtre à la fois. Chaque étape dit quoi cliquer et **ce que tu dois voir**. Si tu préfères travailler sur ton
ordinateur plutôt que sur Google Colab, suis [`INSTALL_LOCAL.md`](INSTALL_LOCAL.md) (une heure de plus la première
fois), puis reprends ici à l'étape 3 avec `jupyter lab`.

| Étape | Temps | Fenêtre | Tu as fini quand… |
|---|---|---|---|
| 1. Ouvrir la démo | 2 min | Colab | le notebook `demo.ipynb` est ouvert dans Colab |
| 2. Autoriser Google Drive | 3 min | Colab | la cellule de setup affiche un rapport d'environnement |
| 3. Tout exécuter | 5 min | Colab | `demo.1` ✅, `demo.2` ❌ puis ✅, le curseur des manchots bouge |
| 4. Une première prédiction | 20 min | Colab | `hello_ml.ipynb` a prédit l'espèce de ton manchot |
| 5. Préparer le chapitre 0A | 5 min | Colab | la dernière cellule de la démo a copié 0A dans `mon_travail/` |
| 6. Ouvrir ta copie | 10 min | Drive, puis Colab | la première cellule de **ta copie** de 0A a tourné |

## 1. Ouvrir la démo (2 min)

1. Connecte-toi à ton compte Google dans ton navigateur.
2. Clique sur ce badge : [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cemah2/workbookIA/blob/main/00_setup/demo.ipynb)
   (ou, sur <https://colab.research.google.com> : **Fichier → Ouvrir un notebook → onglet GitHub**, tape
   `cemah2/workbookIA`, choisis `00_setup/demo.ipynb`).

**Ce que tu dois voir** : un notebook intitulé « 00 · Démo : vérifier que tout fonctionne », une suite de cellules
de texte et de code, et en haut à droite un bouton **Connecter** (ou RAM / Disque si Colab est déjà connecté).

> ⚠️ **Piège classique — l'avertissement « Ce notebook n'a pas été créé par Google »** — Il apparaît à la première
> exécution de tout notebook venu de GitHub. Clique **Exécuter quand même** : le code est celui du dépôt, que tu
> peux lire.

## 2. Autoriser Google Drive (3 min)

1. Clique dans la première cellule de code (elle commence par `# ⚙️ SETUP`) et appuie sur **Maj + Entrée** (ou le
   bouton ▶ à gauche de la cellule).
2. Une fenêtre demande **l'accès à Google Drive** : clique **Se connecter à Google Drive**, choisis ton compte,
   puis **Autoriser** (fais défiler la liste des autorisations jusqu'en bas, le bouton est là). Cette autorisation
   est à redonner à chaque nouvelle session Colab : c'est normal.
3. La cellule **clone le dépôt** dans ton Drive, dans un dossier `workbookIA` (30 secondes à 2 minutes la première
   fois ; ensuite, elle fait seulement `git pull`).

**Ce que tu dois voir** : sous la cellule, `Mounted at /content/drive`, puis un rapport qui commence par
« 🧪 Deep Learning Workbook : environnement » avec les versions de Python et des bibliothèques, `Device : cpu` et
`FAST_MODE : True`. Une ligne ⚠️ sur une version différente n'est pas un problème.

> ⚠️ **Piège classique — « Drive already mounted »** — Si tu relances la cellule, ce message s'affiche : ce n'est
> pas une erreur. Les autres messages de git (« index.lock », « dubious ownership », « destination path already
> exists ») sont expliqués dans [`COLAB.md`](COLAB.md#6-problèmes-fréquents).

## 3. Tout exécuter (5 min)

1. Menu **Exécution → Tout exécuter** (*Runtime → Run all*, `Ctrl + F9`).
2. Regarde défiler : les manchots, un curseur, seize chiffres manuscrits, des nuages de points, puis des lignes ✅,
   ❌ et ⏳. Moins d'une minute, rien n'est téléchargé.

**Ce que tu dois voir** :
- sous « Ton premier curseur », un **curseur** `n` : fais-le glisser et regarde la ligne en pointillés (la moyenne)
  se stabiliser quand `n` grandit. Si Colab affiche une grille de quatre petites figures à la place, le mode
  interactif n'est pas actif : relance la cellule une fois ;
- `✅ Ex demo.1 : …` : **ta première réponse juste**, vérifiée sans que la réponse soit écrite nulle part ;
- `❌ Ex demo.2 : …` suivi d'un message qui dit **où** chercher, pas la réponse : c'est comme cela que le workbook
  t'aidera pendant des centaines d'heures ; puis `✅ Ex demo.2` quand la bonne valeur est proposée ;
- `⏳ Ex demo.3` et `⏳ Ex demo.4` : un exercice pas encore fait n'arrête jamais le notebook ;
- la dernière cellule, « Commencer », a tourné aussi : on y revient à l'étape 5.

## 4. Une première prédiction (20 min)

Ouvre [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cemah2/workbookIA/blob/main/00_setup/hello_ml.ipynb)
`00_setup/hello_ml.ipynb` (le badge ouvre un second onglet ; l'autorisation Drive est à redonner). Exécute les
cellules **une à une** avec `Maj + Entrée`, lis les commentaires, et change les quatre mesures du manchot quand le
notebook te le propose. Aucun exercice n'est noté : c'est une visite de ce que 0A et 0B préparent.

**Ce que tu dois voir** : « Mon manchot est un Gentoo », une figure colorée par l'espèce prédite avec une étoile
pour ton manchot, « 98 % » sur des manchots jamais vus, dix chiffres manuscrits lus par un modèle (dont deux
erreurs), et une frise « tu es ici ».

## 5. Préparer le chapitre 0A (5 min)

Reviens dans l'onglet de `demo.ipynb` et lis la sortie de la **dernière cellule** (section « 5. Commencer » ;
relance-la avec `Maj + Entrée` si besoin). Elle a lancé pour toi `tools/start_chapter.py --init` puis
`tools/start_chapter.py 0A`.

**Ce que tu dois voir** : une liste de fichiers marqués `✅ copié` (`mon_travail/mylearn/…`,
`mon_travail/suivi/…`, `mon_travail/ch00a_python/03_notebook.ipynb`, `06_mes_reponses.md`), puis le **plan du
chapitre 0A en cinq lignes** et le chemin de ta copie. Si tu relances la cellule, les fichiers apparaissent
`🔒 conservé` : rien n'est jamais écrasé dans `mon_travail/`.

## 6. Ouvrir ta copie (10 min)

Le notebook du chapitre doit être **ta copie dans Drive**, pas la version du dépôt ouverte par un badge (ce que tu
écrirais dans celle-ci ne serait pas enregistré).

1. Ouvre <https://drive.google.com> dans un nouvel onglet.
2. **Mon Drive → workbookIA → mon_travail → ch00a_python**.
3. Clic droit sur `03_notebook.ipynb` → **Ouvrir avec → Google Colaboratory** (la première fois, Colab peut ne pas
   être dans la liste : **Ouvrir avec → Associer d'autres applications**, cherche « Colaboratory », installe-le,
   puis recommence).
4. Dans ce notebook, exécute la première cellule (setup) : `Maj + Entrée`, autorisation Drive.
5. Ouvre en parallèle, dans un autre onglet, la fiche du chapitre sur GitHub :
   [`chapitres/ch00a_python/01_fiche.md`](../chapitres/ch00a_python/01_fiche.md). Lis « L'essentiel en 10 lignes »,
   puis suis son ordre conseillé.

**Ce que tu dois voir** : l'onglet Colab s'appelle `03_notebook.ipynb` et son adresse commence par
`colab.research.google.com/drive/` (et non `/github/`) : tes modifications sont enregistrées dans ton Drive. Pour
y revenir demain : <https://colab.research.google.com> → **Récents**, ou le même chemin dans Drive.

Deux fenêtres suffisent ensuite : la fiche sur GitHub, le notebook dans Colab. Tes réponses papier
(`06_mes_reponses.md`) et ta librairie (`mon_travail/mylearn/*.py`) se modifient dans Colab même, par le panneau
**Fichiers** ([`COLAB.md` §2](COLAB.md#modifier-tes-fichiers-py-et-md-dans-colab)).

## Les pièges connus de Colab et de Drive

| Symptôme | Cause | Que faire |
|---|---|---|
| Le curseur de la démo n'apparaît pas (une grille de figures à la place) | la cellule a tourné avant que l'interface des widgets soit prête | relance la cellule ; sinon **Exécution → Redémarrer la session**, puis la cellule de setup et celle du curseur |
| « Ce notebook n'a pas été créé par Google » | tout notebook venu de GitHub | **Exécuter quand même** |
| La session se déconnecte, « Environnement d'exécution déconnecté » | inactivité (environ 90 minutes), ou la limite quotidienne de Colab | relance la cellule de setup (autorisation Drive comprise), puis les cellules qu'il te faut ; ton travail dans `mon_travail/` est dans Drive, rien n'est perdu |
| Le notebook s'ouvre mais tes modifications d'hier ont disparu | tu as ouvert la version du dépôt (badge, adresse `/github/`) et non ta copie (adresse `/drive/`) | reprends l'étape 6 ; Colab : **Fichier → Ouvrir un notebook → Google Drive** retrouve aussi ta copie |
| `fatal: destination path ... already exists` à la cellule de setup | un dossier `workbookIA` existait déjà dans ton Drive sans être un dépôt git | renomme-le dans Drive, relance la cellule |
| `⚠️ git pull a échoué` ou « entrent en conflit » | un fichier **hors** de `mon_travail/` a été modifié et enregistré par Colab | ne travaille que dans `mon_travail/` ; la réparation est dans [`COLAB.md` §6](COLAB.md#6-problèmes-fréquents) |
| Les figures ne s'affichent pas dans la fiche ouverte depuis Drive | l'aperçu Drive ne rend ni les images relatives ni les formules | lis les fiches sur GitHub, pas dans Drive |
| « Pas de GPU disponible » | inutile aujourd'hui : rien dans 0A, 0B ni la partie I n'en a besoin | les cellules 🚀 qui en profitent arrivent à la partie IV ([`COLAB.md` §3](COLAB.md#3-activer-le-gpu-cellules-)) |

## Ce qui t'attend

![Le parcours rapide en une image : une case par chapitre, proportionnelle à son temps, les checkpoints et le projet final en noir](../docs/figures/frise_rapide.svg)

Le parcours rapide, chapitre par chapitre, dans l'ordre conseillé ([l'ordre 2026](../docs/PARCOURS.md#ordre-2026) : les données, le transfer learning et les Transformers avant les GAN) : chaque case a la largeur de son temps, les
cases noires sont les checkpoints (un examen blanc et un mini-projet à la fin de chaque partie) et le projet final.
Les autres parcours ont leur frise dans [`docs/PARCOURS.md`](../docs/PARCOURS.md) ; on choisit le sien en cinq
questions dans [`docs/METHODE.md` §1](../docs/METHODE.md).

## Et demain ?

Chaque séance commence par la cellule de setup de ta copie : elle met le dépôt à jour et, dès que ton journal
existe, affiche un bandeau de reprise (dernière séance, prochain exercice). La routine complète d'un chapitre est
dans [`docs/METHODE.md`](../docs/METHODE.md) ; une séance type y tient en cinq lignes. Première victoire du jour 1 :
`demo.1` ✅, un manchot prédit, et ta copie de 0A ouverte. C'est tout ce qu'il fallait.
