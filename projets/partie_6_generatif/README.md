# Mini-projet MP6 — Banc d'essai génératif : VAE contre GAN sur Fashion-MNIST

> Le mini-projet du checkpoint VI, à faire après l'examen blanc (environ 10 h). Il réunit les chapitres 25 et 27 (et le 29 pour la data card) dans un vrai banc d'essai (*benchmark*) : un VAE convolutif et un DCGAN entraînés sur les mêmes images, puis jugés par un protocole d'évaluation écrit **avant** les expériences. Si tu as fait le bonus B5, une troisième entrée facultative, le DDPM, se mesure avec le même protocole : le banc d'essai compare alors les trois familles de générateurs. Un projet de portfolio : des résultats reproductibles (graines, configuration), une galerie, un README et une fiche modèle qui discutent les limites et les usages responsables.

| | |
|---|---|
| **Problème** | générer des images de vêtements 28 × 28 en niveaux de gris, et dire honnêtement lequel de deux générateurs le fait le mieux |
| **Données** | Fashion-MNIST (Xiao, Rasul et Vollgraf, 2017 ; licence MIT ; data card : `data/cards/fashion_mnist.md`) : les 60 000 images d'entraînement, coupées une fois pour toutes en 50 000 pour l'entraînement et 10 000 pour la validation (`data.py`, fourni) ; le test n'est pas utilisé |
| **Méthode imposée** | PyTorch dans le package `genbench/` ; un VAE convolutif et un DCGAN selon les règles de Radford (un GAN conditionnel en option) ; le protocole d'évaluation fixé avant les expériences ; trois graines par générateur ; ta fonction `interpolate_latents` (« Ta librairie », plus bas) |
| **Prérequis** | chapitres 25 (VAE) et 27 (GAN, distance de Fréchet) ; la sauvegarde complète d'un entraînement (ch. 23) ; la data card (ch. 29) |
| **Évaluation** | sur 20, avec la grille ci-dessous |

**En images** : la [fiche de schémas](SCHEMAS.md) montre la mission, le protocole, les idées clés, le déroulé et la grille, sans aucun résultat.

## Le contexte

Juger un générateur est plus difficile que juger un classifieur : il n'y a pas de bonne réponse à comparer. Une loss qui baisse ne dit rien (celle d'un GAN oscille par construction), une belle grille d'images peut cacher un générateur qui ne sait faire que des pantalons, ou qui recopie ses images d'entraînement. Un recruteur qui ouvre ton dépôt cherche donc moins de jolies images qu'une **méthode** : des mesures choisies à l'avance, plusieurs graines, des contrôles de l'effondrement de mode et de la mémorisation, et un texte qui dit ce que les chiffres ne disent pas. Ce projet t'y entraîne sur deux générateurs que tu connais (ch. 25 et 27), assez petits pour tourner sur un CPU en mode rapide.

## L'architecture du code

Le package `genbench/` a trois modules ; leurs docstrings sont le contrat (le kit de départ les donne).

| Module | Contenu | Ce qu'il appelle dans ta librairie |
|---|---|---|
| `models.py` | le classifieur de référence (`Classifier`, ses `features`), le VAE convolutif (`ConvVAE` : `encode`, `reparameterize`, `decode`, `forward`), le DCGAN (`generator_body`, `discriminator_body`, `Generator` et `Discriminator`, conditionnels en option, `init_dcgan_weights`) ; fournie : `n_parameters` | |
| `train.py` | `set_seed`, `save_config`, `train_classifier`, `vae_loss` et `train_vae`, `gan_step` (loss non saturante), `save_checkpoint` et `load_checkpoint`, `train_gan` (journal `log.csv`, checkpoint complet, reprise exacte) ; fournies : `images_to_tensor`, `library_versions` | |
| `evaluate.py` | `classifier_features`, `predict_proba`, `accuracy`, `decode_codes`, `sample_images`, `kl_per_latent`, `class_report` (effondrement de mode), `nearest_neighbors` (mémorisation), `interpolate` (la galerie) ; fournies : `frechet_distance`, `image_grid`, `interpolation_gif` (la galerie animée) | `vae.interpolate_latents` ; `gen_metrics.frechet_distance_from_features` si tu l'as écrite |

Le fichier `data.py` (fourni) charge Fashion-MNIST et fait le découpage. Les deux fonctions qui se servent de `mylearn` l'importent à l'intérieur de leur corps : le package se recharge sans ta librairie, et `frechet_distance` calcule alors la même formule avec SciPy.

## Le protocole d'évaluation

Il s'écrit **avant** les expériences, dans ton README (étape MP6.1), et ne change plus ensuite ; s'il doit changer, le README le dit et explique pourquoi.

1. **L'instrument** : un classifieur de référence (un petit CNN) entraîné sur les images d'entraînement ; au moins 90 % d'accuracy de validation en mode complet. Ses **features** (les 128 valeurs de l'avant-dernière couche) servent à toutes les mesures, comme celles d'Inception pour le FID (ch. 27). Avant de s'en servir, on vérifie qu'il voit la différence entre des images réelles et des images floutées ou bruitées.
2. **La distance de Fréchet** entre les features de `n_eval` images générées et celles de `n_eval` images de **validation**, que ni le classifieur ni les générateurs n'ont vues. Le même nombre d'images pour chaque modèle (la distance en dépend), à côté du **plancher** : la distance entre deux échantillons d'images réelles, ce que vaudrait un générateur parfait.
3. **Trois graines** d'entraînement par générateur, écrites dans `config.json` ; on rapporte la moyenne et l'écart entre graines, jamais la meilleure seule.
4. **L'effondrement de mode** : la répartition des classes que le classifieur prédit pour les images générées (son entropie, la plus grande part), comparée à celle des images réelles. Une classe absente ou envahissante est un effondrement partiel.
5. **La mémorisation** : pour chaque image générée, la distance (entre pixels) à sa plus proche image d'entraînement, comparée à la même distance pour de vraies images de validation. Une **quasi-copie** est plus proche de l'entraînement que le quantile `copy_quantile` (1 % par exemple) des images de validation ; une part de quasi-copies bien au-dessus de ce quantile signale une mémorisation. La distance de Fréchet ne la voit pas : un générateur qui recopierait l'entraînement aurait une distance proche du plancher.
6. **Le réglage de β** du VAE se fait par une règle écrite avant la comparaison (par exemple : la plus petite distance de Fréchet, avec une graine de tirage réservée à ce choix), sur la graine 0 ; les mesures finales tirent d'autres images.
7. **L'inspection visuelle** : des grilles pour un bruit fixé, les plus proches voisins des échantillons les plus suspects, des interpolations. Elle complète les nombres, elle ne les remplace pas.

## Les contraintes

- **Deux modes** : le mode rapide (`FAST_MODE = True`) tourne en 4 minutes environ sur un CPU à deux cœurs (3,6 min mesurées pour la solution), sur des sous-ensembles (10 000 images pour les générateurs, 2 000 images par mesure) ; le mode complet (les 50 000 images, 10 000 images par mesure) se lance sur un GPU de Colab (🚀 ; 48 min mesurées sur un CPU à deux cœurs). Les fichiers du mode rapide sont suffixés `_rapide` et n'écrasent jamais ceux du mode complet.
- **Les deux modes et la note** : un projet fait en mode rapide seulement peut avoir tous les points de la grille, à condition que le README le dise, montre les figures `…_rapide.png` et donne les chiffres de `results_rapide.json`. Le mode complet sur Colab est recommandé pour le portfolio (des images plus nettes, des mesures sur 10 000 images), pas exigé ; le notebook accepte les fichiers du mode rapide avec une ligne ℹ️.
- **Un package réutilisable** : le notebook n'a pas de boucle d'entraînement à lui ; il appelle `genbench`.
- **Reproductible** : les graines et la configuration dans `config.json`, les versions dans `config.json` et `results.json` ; la reprise d'un GAN interrompu donne les mêmes poids, au bit près.
- **Lisible** : des docstrings, des annotations de type, des tests dont le message dit ce qui était attendu.

## Les livrables

1. Le notebook `mp6_generatif.ipynb` : propre, « Tout exécuter » sans erreur (moins de 10 minutes en mode rapide sur CPU), avec tes observations ; il se reproduit en une commande, depuis la racine du dépôt : `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 mon_travail/projets/partie_6_generatif/mp6_generatif.ipynb` (précédée de `WB_FAST_MODE=0` pour le mode complet ; sur Colab, *Exécution → Tout exécuter*).
2. Le package `genbench/` (`models.py`, `train.py`, `evaluate.py`) et `test_genbench.py`, au moins **trois** tests, qui attrapent au moins deux des cinq mutants de l'étape MP6.7.
3. `config.json` (écrit avant les expériences) et `results.json` (les métriques par modèle et par graine, le choix de β, la mémorisation, les historiques d'entraînement).
4. Les figures (`figures/`) : les courbes d'entraînement du VAE et du GAN, les grilles d'échantillons, les interpolations slerp, les classes générées, les plus proches voisins, la distance de Fréchet par graine ; et la **galerie animée** `figures/galerie_animee.gif` : les interpolations slerp du VAE et du DCGAN parcourues en 3 secondes, en boucle, que le notebook écrit avec ta fonction `interpolate` (et `interpolation_gif`, fournie), pour le haut de ton README de portfolio : un dépôt qui bouge se remarque et se partage.
5. Le **README de portfolio** (`README.md` : objectif, protocole, méthode, résultats chiffrés, galerie légendée, limites, reproduction en une commande) et la **fiche modèle** (`MODEL_CARD.md` : usage prévu, données, métriques, limites, risques et usages responsables) : leurs modèles sont dans le kit.

6. *(facultatif)* **La troisième entrée** : le DDPM du bonus B5, mesuré avec le même protocole (une graine), sa ligne dans `results.json`, sa figure `figures/ddpm.png` et une phrase du README qui le compare aux deux autres (voir la section suivante).

## Une troisième entrée, facultative : le DDPM du bonus B5

Le bonus B5 entraîne un petit DDPM sur MNIST (B5.23) et le situe face à un VAE et à un DCGAN avec le code d'évaluation de ce projet (B5.29). Si tu l'as fait, ton banc d'essai peut accueillir ce troisième générateur, sur Fashion-MNIST cette fois :

- **Comment** : à la fin de l'étape MP6.5, la cellule facultative (`WITH_DDPM = True`) entraîne le DDPM avec la recette de B5.23 (le U-Net de référence de `wb.diffusion`, ou le tien, de même signature ; la moyenne exponentielle des poids ; le planning linéaire) sur les mêmes images d'entraînement que le DCGAN, le sauvegarde hors du dépôt, puis tire `n_eval` images par DDIM en 50 pas.
- **Le même protocole** : la distance de Fréchet aux mêmes images de validation, avec le même nombre d'images ; la répartition des classes ; la mémorisation contre le même seuil de copie. Une seule graine (le DDPM coûte plus cher que les deux autres) : écris-le à côté de l'écart entre graines du VAE et du DCGAN, et ne conclus pas sur un écart plus petit que celui-ci.
- **Le coût** : environ 3 minutes sur un CPU à deux cœurs en mode rapide (l'entraînement est plafonné à 150 s : le DDPM y est sous-entraîné, et le README doit le dire), une vingtaine de minutes en mode complet sur un GPU de Colab (🚀). La cellule ne tourne pas tant que `WITH_DDPM` vaut `False` : le notebook garde son budget de mode rapide.
- **Un repère** : avec la solution de référence en mode rapide (2 000 images par mesure), le DDPM entraîné 96 s (1 252 pas) obtient une distance de Fréchet de 116,9 sur une graine, contre 127,0 ± 2,9 pour le DCGAN et 220,6 ± 27,5 pour le VAE, sans aucune quasi-copie ; il a fallu 48 s pour générer ses 2 000 images (50 passes du réseau par image, contre une pour les deux autres). Tes chiffres n'ont pas à être les mêmes.
- **Ce qu'il faut en dire** : à coût d'entraînement voisin, le DDPM paie à la génération (50 passes du réseau par image, contre une pour le VAE et le DCGAN) ; la distance de Fréchet le classe-t-elle comme ton œil ? Ses images sont-elles plus variées (l'entropie des classes) ? Plus proches de l'entraînement (la mémorisation) ?

## Les étapes

| Étape | Ce que tu fais | Ce que tu produis | ⏱️ |
|---|---|---|---|
| MP6.1 | Cadrage : protocole d'évaluation écrit, data card relue, configuration et graines | « L'objectif » et « Le protocole d'évaluation » du README, `set_seed`, `save_config`, `config.json`, `figures/donnees.png` | 60 min |
| MP6.2 | Classifieur de référence Fashion-MNIST (features pour la distance de Fréchet, accuracy ≥ 90 %) | `Classifier`, `train_classifier`, `classifier_features`, `predict_proba`, `accuracy`, les repères de la distance | 60 min |
| MP6.3 | VAE convolutif : entraînement, réglage de β, courbes reconstruction/KL | `ConvVAE`, `vae_loss`, `train_vae`, `sample_images`, `kl_per_latent`, la règle de β, deux figures | 120 min |
| MP6.4 | DCGAN (option cGAN) : entraînement journalisé, checkpoints, reprise | `generator_body`, `discriminator_body`, `Generator`, `Discriminator`, `gan_step`, `train_gan` et le checkpoint, `log.csv`, deux figures | 150 min |
| MP6.5 | Évaluation : distance de Fréchet sur 3 graines, classes générées, plus proches voisins | `class_report`, `nearest_neighbors`, `results.json`, trois figures ; *(facultatif)* le DDPM de B5, sa ligne et `figures/ddpm.png` | 90 min (+ 30 min pour la troisième entrée) |
| MP6.6 | Galerie : grilles, interpolations sphériques, échantillons conditionnels | `interpolate`, deux ou trois figures légendées, la galerie animée | 45 min |
| MP6.7 | README, fiche modèle, tests pytest et nettoyage du dépôt | `test_genbench.py`, `README.md`, `MODEL_CARD.md` | 75 min (sans compter le temps de machine du mode complet sur Colab, qui tourne sans toi) |

## La grille d'évaluation (sur 20)

| Critère | Points | Tous les points | La moitié des points |
|---|---|---|---|
| **Reproductibilité** | 3 | graines et configuration écrites avant les expériences (`config.json`), versions notées, notebook exécutable de bout en bout et reproductible en une commande (la reprise exacte du GAN compte dans le critère suivant) | des graines fixées mais une configuration incomplète, ou un notebook qui ne tourne qu'avec des cellules relancées à la main |
| **VAE correct et analysé** | 4 | une loss à la bonne échelle (reconstruction sommée sur les pixels, comme la KL), courbes de reconstruction et de KL lues, latents actifs comptés, β choisi par une règle écrite avant la comparaison | un VAE qui génère, mais un β choisi sans règle ou des courbes sans commentaire |
| **GAN stable, journalisé, repris** | 4 | règles de Radford, loss non saturante, faux détachés, `log.csv` et courbes commentées, un entraînement interrompu puis repris depuis `last.pt` (deux réseaux, deux optimiseurs, états aléatoires), la reprise au bit près vérifiée (c'est ce critère qui la note) | un GAN qui génère, mais sans checkpoint complet ou sans journal |
| **Évaluation rigoureuse** | 4 | protocole fixé à l'avance et suivi, trois graines par générateur avec leur écart, plancher et repères de la distance, effondrement de mode et mémorisation vérifiés et interprétés | une seule graine, ou une distance de Fréchet sans repère ni contrôle de mémorisation |
| **Galerie** | 2 | des grilles pour un bruit fixé, des interpolations slerp (et la ligne droite à côté), la galerie animée dans le README, des échantillons conditionnels si le cGAN est fait, chaque figure légendée | des figures sans légende |
| **README et fiche modèle** | 3 | résultats chiffrés (moyenne et écart sur trois graines), limites honnêtes (petits modèles, features d'un petit CNN, distance non comparable aux FID publiés), usages responsables et risques des images générées | un README sans chiffres, ou une fiche modèle sans limites ni risques |

**La troisième entrée facultative** (le DDPM de B5) ne rapporte pas de point en plus et n'en fait perdre aucun si elle manque. Si tu la fais, elle compte dans les critères existants : « Évaluation rigoureuse » (le même protocole, la graine unique dite et discutée) et « README et fiche modèle » (ses chiffres à côté des deux autres, son coût de génération, ses limites).

## Les extensions (pour aller plus loin)

- **Une diffusion latente miniature** : un petit modèle de diffusion dans l'espace latent du VAE, comparé au DDPM en pixels de la troisième entrée avec le même protocole.
- **Deux extracteurs de features** : la distance de Fréchet sur les features de ton classifieur et sur celles d'un autre réseau (un autre CNN, ou un réseau pré-entraîné sur des images agrandies) ; le classement des générateurs change-t-il ? Discute la dépendance de la mesure.
- **Une démo interactive** (Gradio) publiée sur un Space Hugging Face, avec la fiche modèle.
- **Un volet apprentissage par renforcement** : un agent de morpion entraîné par auto-apprentissage (ch. 26), évalué contre minimax, présenté dans le même dépôt.

## Ta librairie : les fonctions que le projet appelle

Le projet appelle une fonction de ta librairie `mylearn` que les quatre parcours écrivent, et une seconde si tu l'as écrite. Avant l'étape qui s'en sert, vérifie qu'elle passe ses tests : le repli sur la référence ne remplace qu'un module **absent** de `mon_travail/mylearn/`. Dans un module que tu as copié, une fonction que tu n'as pas encore écrite lève `NotImplementedError`, et l'étape s'arrête.

| Étape | Fonction de `mylearn` | Exercice qui l'écrit |
|---|---|---|
| MP6.6 | `vae.interpolate_latents` (avec `method="slerp"`) | 25.20 |
| MP6.2 à MP6.5 | `gen_metrics.frechet_distance_from_features`, si tu l'as écrite (parcours maths et code) ; sinon, `genbench.frechet_distance` calcule la même formule avec SciPy | 27.22 |

Pour vérifier une fonction, lance depuis la racine du dépôt les tests de son chapitre, filtrés sur son nom :

```bash
python -m pytest tests/test_ch25_vae.py -q -k "interpolate"
```

## Démarrer

```bash
python tools/start_chapter.py CP6
```

copie le kit de départ dans `mon_travail/projets/partie_6_generatif/` : `mp6_generatif.ipynb` (les sept étapes), le package `genbench/` (les classes, les signatures et les docstrings ; les fonctions à écrire lèvent `NotImplementedError`), `test_genbench.py` (un test d'exemple, à compléter), `data.py` (fourni : Fashion-MNIST et le découpage), `conftest.py` (fourni : pytest trouve ta librairie), et les modèles de `README.md` et de `MODEL_CARD.md`. Travaille **dans ce dossier-là** ; les tests se lancent depuis la racine du dépôt :

```bash
python -m pytest mon_travail/projets/partie_6_generatif -q
```

Fashion-MNIST se charge avec `data.load_split()` (environ 30 Mo la première fois, puis le cache du workbook). Pour le mode complet sur Colab : *Exécution → Modifier le type d'exécution → GPU*, puis `FAST_MODE = False` dans la cellule de setup ; enregistre ensuite ta copie et les fichiers produits (`config.json`, `results.json`, `figures/`) dans ton dépôt. Les checkpoints du GAN (`runs/`) sont lourds et se régénèrent : ils ne se commitent pas.

Tu peux faire corriger ton projet par Claude avec le prompt P9 : il lit ton dossier, sans jamais y écrire, et le note avec cette grille.

## La solution de référence

Le dossier [`solution/`](solution/) contient un projet complet : le package, ses tests, le notebook exécuté (en mode rapide), la configuration et les résultats des deux modes, avec un README de portfolio et une fiche modèle. **Ne l'ouvre qu'après avoir fini le tien** : c'est une façon de faire parmi d'autres, et tes chiffres n'ont pas à être les mêmes.
