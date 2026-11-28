# Travailler sur Google Colab (avec Google Drive)

Colab exécute les notebooks dans ton navigateur, sur une machine de Google, avec toutes les bibliothèques déjà installées et un **GPU gratuit** (selon disponibilité). Le dépôt est gardé dans ton **Google Drive** : ton travail y est sauvegardé et `git pull` y récupère les nouveaux chapitres.

## 1. Première ouverture

> 🧭 **Premier jour ?** Suis [`JOUR_1.md`](JOUR_1.md) : les six étapes, clic par clic, de la page GitHub à ta copie du
> chapitre 0A, en 45 minutes. Cette page est la référence détaillée ; elle n'est pas à lire d'une traite.

1. Connecte-toi à ton compte Google.
2. Ouvre la démo : [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cemah2/workbookIA/blob/main/00_setup/demo.ipynb)
   (ou, sur <https://colab.research.google.com> : *Fichier → Ouvrir un notebook → GitHub*, saisis `cemah2/workbookIA`, choisis `00_setup/demo.ipynb`).
3. Exécute la première cellule (**setup**, `Maj + Entrée`). Colab demande l'accès à Google Drive : accepte.
4. La cellule **clone le dépôt** dans `Mon Drive/workbookIA` (une seule fois, environ 30 secondes), puis affiche un rapport de l'environnement.
5. *Exécution → Tout exécuter* : tout doit aller jusqu'au bout.

Ce que fait la cellule de setup, à chaque ouverture de n'importe quel notebook :

| Action | Détail |
|---|---|
| monte Google Drive | dans `/content/drive/MyDrive` |
| met le dépôt à jour | `git pull --rebase --autostash` dans `Mon Drive/workbookIA` (ou le clone la première fois) : tes fichiers de `mon_travail/` sont mis de côté pendant la mise à jour puis remis en place |
| rend `wb` importable | ajoute `workbookIA/src` au chemin de Python |
| `wb.setup(seed=42, fast=FAST_MODE)` | graines aléatoires, device (GPU si activé), style des graphiques, rapport des versions |

Rien n'est installé : Colab a déjà tout. Si un jour Colab retire une bibliothèque, `wb.ensure("nom")` l'installe à la version du workbook.

## 2. Démarrer un chapitre

Tes copies de travail vont dans `mon_travail/`, dans ton Drive. Pour le chapitre 0A, la **dernière cellule de la démo** fait tout (`--init`, puis la copie de 0A). Pour les chapitres suivants, dans n'importe quel notebook où le setup a tourné, crée une cellule et exécute :

```python
import subprocess, sys
print(subprocess.run([sys.executable, "tools/start_chapter.py", "3"], cwd=ROOT, capture_output=True, text=True).stdout)
```

(`!python /content/drive/MyDrive/workbookIA/tools/start_chapter.py 3` fait la même chose en une ligne.) Le script liste les fichiers copiés, imprime **le plan du chapitre en cinq lignes** et le chemin de ta copie.

**Ouvrir ta copie** (trois clics, le repli tant qu'un lien direct n'est pas disponible) : <https://drive.google.com> → **Mon Drive › workbookIA › mon_travail › ch03_… › `03_notebook.ipynb`** → clic droit → **Ouvrir avec → Google Colaboratory**. Ce notebook est **ta copie** : Colab l'enregistre automatiquement dans ton Drive, et son adresse commence par `colab.research.google.com/drive/`. Le badge « Open in Colab » d'un notebook, lui, ouvre la version du dépôt sur GitHub (adresse `/github/`) : ce que tu y écris n'est pas enregistré (sauf *Fichier → Enregistrer une copie*), et Claude ne peut pas le corriger. Pour y revenir plus tard : <https://colab.research.google.com> → **Récents**, ou **Fichier → Ouvrir un notebook → Google Drive**.

La première fois (ou avec `--init`), `start_chapter.py` crée aussi `mon_travail/suivi/` : ton tableau de bord, ton journal et ton auto-évaluation, que tu modifies dans Colab (section suivante). Les modèles de `suivi/` sont tenus par Claude : n'y écris pas.

### Modifier tes fichiers `.py` et `.md` dans Colab

Ta librairie (`mon_travail/mylearn/*.py`), tes réponses (`06_mes_reponses.md`) et ton suivi ne sont pas des notebooks : Google Drive ne sait pas les modifier, et *Fichier → Ouvrir un notebook* ne les montre pas. Dans Colab même, clic par clic :

1. **Le panneau Fichiers** : l'icône 📁 dans la barre verticale à gauche (sous la clé 🔑 et la loupe). Il montre `/content` ; si `drive` n'y est pas, la cellule de setup n'a pas encore tourné dans cette session.
2. **Descendre** : `drive` → `MyDrive` → `workbookIA` → `mon_travail` → `mylearn` (un clic sur le triangle ouvre un dossier ; le panneau est étroit : agrandis-le en tirant sa bordure droite).
3. **Double-clic** sur le fichier (`stats.py`) : il s'ouvre dans un **éditeur à droite du notebook**, avec coloration et numéros de ligne. Modifie, puis **`Ctrl+S`** : le point devant le nom de l'onglet disparaît, le fichier est enregistré dans ton Drive. Sans `Ctrl+S`, rien n'est enregistré.
4. **Relance la cellule de vérification** du notebook : elle recharge ta librairie `mylearn` (le message « module rechargé » le confirme), puis les tests.

Un fichier Markdown (`06_mes_reponses.md`) s'édite de la même façon ; l'éditeur ne le met pas en forme, c'est normal : il sera lu par toi et par Claude (P9) tel quel.

> ⚠️ Travaille toujours dans `mon_travail/`. Si tu modifies un fichier ailleurs (par exemple `chapitres/`), le prochain `git pull` pourra refuser de s'exécuter.

Pour tester ta librairie `mylearn` depuis Colab (les notebooks lancent déjà les tests du chapitre) :
```python
!cd /content/drive/MyDrive/workbookIA && python -m pytest tests/ -q -m mylearn
```

## 3. Activer le GPU (cellules 🚀)

*Exécution → Modifier le type d'exécution → Accélérateur matériel : GPU T4*, puis relance la cellule de setup : le rapport affiche `Device : cuda`. Le GPU gratuit est limité en durée : ne l'active que pour les cellules marquées 🚀 ou le mode complet (`FAST_MODE = False`).

**Entraînements longs.** Le mode complet d'un mini-projet ou de certaines parties (MP5, MP6, la partie C du ch. 24) dure de quelques dizaines de minutes à plus d'une heure. Lance-le avec le GPU, l'onglet ouvert. Ce que le notebook écrit dans `mon_travail/` (ton Drive) survit à une coupure de Colab ; ce qui est dans `/content` (le cache des données, les poids téléchargés) disparaît. Si Colab coupe : relance la cellule de setup, puis seulement les cellules de l'étape interrompue (pas « Tout exécuter »). Un entraînement qui sauvegarde ses checkpoints dans `mon_travail/` peut reprendre là où il s'est arrêté, comme la reprise exacte que tu écris au 🛠️ 27.27 et au MP6.4.

## 4. Données et cache

- Les petits datasets (Penguins, MNIST, textes, taches solaires, California) sont dans le dépôt : rien à télécharger.
- Fashion-MNIST et CIFAR-10 sont téléchargés dans `/content/wb_cache` (disque local de la machine Colab, bien plus rapide que Drive), comme la révision de Fashion-MNIST que le ch. 29 lit sur le Hub de Hugging Face. Ce cache disparaît quand la session se termine ; il est retéléchargé en moins d'une minute.
- Les poids des réseaux pré-entraînés (MobileNet V3 Small au ch. 20, ResNet-18 aux ch. 21 et 23 et dans MP5, SqueezeNet 1.1 au ch. 28, VGG16 en option) vont dans le cache de PyTorch de la machine (`/root/.cache/torch`) : retéléchargés eux aussi à chaque nouvelle session (5 à 45 Mo, 550 Mo pour VGG16).
- En local, la liste complète des téléchargements et une commande pour tout préparer avant de travailler hors ligne sont dans [INSTALL_LOCAL.md](INSTALL_LOCAL.md#travailler-hors-ligne-à-partir-du-ch-20).

## 5. Sauvegarder ton travail sur GitHub (optionnel, pour ton portfolio)

Tes notebooks sont déjà sauvegardés dans Drive. Pour les publier aussi sur GitHub :

1. Sur GitHub : *Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token*. Limite-le au dépôt `workbookIA`, permission **Contents : Read and write**.
2. Dans Colab : icône 🔑 (*Secrets*) à gauche → ajoute un secret nommé `GITHUB_TOKEN` avec ce token, et active l'accès pour le notebook.
3. Dans une cellule :
   ```python
   import subprocess
   from google.colab import userdata

   repo = "/content/drive/MyDrive/workbookIA"
   token = userdata.get("GITHUB_TOKEN")

   def git(*args):
       """Run git in the repository; its messages never show the token."""
       result = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
       message = (result.stdout + result.stderr).replace(token, "***").strip()
       if result.returncode != 0:
           raise RuntimeError(f"git {args[0]} a échoué (code {result.returncode}) : {message}") from None
       print(message)

   git("config", "user.name", "Prénom Nom")
   git("config", "user.email", "ton.email@example.com")
   git("pull", "--rebase", "--autostash")
   git("add", "mon_travail")
   git("commit", "-m", "ch03: exercices 3.1 à 3.8")
   git("push", f"https://x-access-token:{token}@github.com/cemah2/workbookIA.git", "main")
   ```
   N'affiche jamais le token et ne l'écris jamais dans un notebook (la fonction `git` ci-dessus le masque dans ses messages, même en cas d'échec).

## 6. Problèmes fréquents

| Symptôme | Solution |
|---|---|
| « ⚠️ Tes modifications de … entrent en conflit » ou « ⚠️ git pull a échoué » | Un fichier **hors de `mon_travail/`** a été modifié (par exemple un notebook du dépôt ouvert et enregistré par Colab), et Claude l'a modifié aussi. Dans une cellule : `!git -C /content/drive/MyDrive/workbookIA status` montre lequel ; `!git -C /content/drive/MyDrive/workbookIA restore --source=HEAD --staged --worktree <fichier>` reprend la version du dépôt. Si git a mis ta modification de côté (« autostash »), `!git -C /content/drive/MyDrive/workbookIA stash show -p` l'affiche ; recopie ce qui t'intéresse dans `mon_travail/`, puis `!git -C /content/drive/MyDrive/workbookIA stash drop`. |
| `Unable to create '.../.git/index.lock': File exists` | Une session Colab coupée pendant une opération git a laissé un verrou : `!rm /content/drive/MyDrive/workbookIA/.git/index.lock`, puis relance la cellule de setup. |
| `detected dubious ownership in repository` | La cellule de setup le règle (`safe.directory`) ; si le message persiste, relance-la. |
| `fatal: destination path ... already exists` | Un dossier `workbookIA` existe déjà dans ton Drive sans être un dépôt git : renomme-le, puis relance la cellule de setup. |
| « Drive already mounted » | Normal quand on relance la cellule : ce n'est pas une erreur. |
| La session se déconnecte | Colab coupe après une période d'inactivité (et au bout de quelques heures au maximum). Relance la cellule de setup puis les cellules nécessaires. |
| `Device : cpu` alors que je veux un GPU | Active le GPU (section 3) puis relance la cellule de setup. Le GPU gratuit n'est pas toujours disponible. |
| Une version différente est signalée ⚠️ | Colab a mis à jour ses bibliothèques. En général ça fonctionne ; sinon, *Exécution → Modifier le type d'exécution → Version de l'environnement d'exécution* permet de revenir à une version antérieure. Signale-le à Claude (prompt P6) pour mettre le workbook à jour. |
