# 20 · Deep learning et premiers pas en PyTorch — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 4 figures et animations de la [fiche](01_fiche.md), et 8 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [20.1](#201--pourquoi-ce-chapitre--) · [20.2](#202--le-deep-learning-en-bref-) · [20.3](#203--les-couches-dentrée-et-de-sortie) · [20.4](#204--un-tour-dhorizon-des-couches) · [20.5](#205--le-résumé-des-couches-) · [20.6](#206--quelques-exemples-) · [20.7](#207--construire-un-réseau-profond-) · [20.8](#208--interpréter-les-résultats-) · [20.9](#209--pytorch-en-pratique) · [20.10](#2010--régulariser-un-réseau) · [20.11](#2011--les-connexions-résiduelles)

## 20.1 · Pourquoi ce chapitre ? ⏩

→ Dans la fiche : [20.1](01_fiche.md#201--pourquoi-ce-chapitre--)

![Une chaîne de cinq briques, chacune avec son chapitre : le neurone (ch. 10), la couche dense et son graphe (ch. 16), les activations (ch. 17), la rétropropagation (ch. 18), les optimiseurs (ch. 19). Elles mènent au réseau profond du chapitre 20, écrit en PyTorch, qui fait désormais pour toi la passe avant, les gradients et la mise à jour.](schemas/briques.png)

*À regarder : ta librairie mylearn t'a fait tout écrire à la main ; PyTorch reprend les mêmes pièces.*

## 20.2 · Le deep learning en bref ⏩

→ Dans la fiche : [20.2](01_fiche.md#202--le-deep-learning-en-bref-)

![Un réseau dessiné de bas en haut : l'entrée, des pixels, en bas ; trois couches cachées, qui voient des pixels, puis des groupes de pixels, puis des parties d'objets et des objets entiers ; la sortie, la prédiction, en haut](figures/pile_couches.png)

*À regarder : chaque couche ne lit que la couche du dessous ; c'est ainsi que les motifs grandissent d'étage en étage. Le nombre de neurones par couche est arbitraire.*

## 20.3 · Les couches d'entrée et de sortie

→ Dans la fiche : [20.3](01_fiche.md#203--les-couches-dentrée-et-de-sortie)

![Une chaîne : le tenseur x, qui est toute la couche d'entrée, sans paramètre ; les couches cachées ; la couche de sortie, dont on fixe le nombre de neurones selon le problème, et qui rend des logits, des scores bruts ; la loss de PyTorch, qui applique elle-même la fonction de sortie. En rouge, le piège : une softmax ajoutée avant CrossEntropyLoss.](schemas/entree_sortie.png)

*À regarder : le tableau de la §20.3 dit quelle sortie et quelle loss pour chaque problème.*

## 20.4 · Un tour d'horizon des couches

→ Dans la fiche : [20.4](01_fiche.md#204--un-tour-dhorizon-des-couches)

![Trois copies du même réseau 3-6-6-2, une par exemple d'un mini-batch : à chaque passe avant d'entraînement, d'autres neurones cachés sont coupés (en gris), différents pour chaque exemple ; sous chaque copie, les six activations de la première couche cachée, coupées ou doublées, et leur somme, dont la moyenne sur les passes revient vers la somme sans dropout ; à la dernière image, model.eval() : plus rien n'est coupé](figures/anim_dropout.gif)

*Regarde les croix grises : elles changent à chaque passe et d'un exemple à l'autre, et les barres pleines (0 ou le double du contour) donnent en moyenne la somme sans dropout. — [version fixe](figures/anim_dropout.png) · [pas à pas](figures/anim_dropout_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Deux grilles de 6 exemples par 8 features : pour la batchnorm, une colonne entière est colorée (une feature, sur tous les exemples du mini-batch) ; pour la layer norm, une ligne entière (un exemple, sur toutes ses features)](figures/normalisations.png)

*À regarder : la batchnorm partage ses statistiques le long d'une colonne (tout le mini-batch), la layer norm le long d'une ligne (un exemple seul).*

## 20.5 · Le résumé des couches ⏩

→ Dans la fiche : [20.5](01_fiche.md#205--le-résumé-des-couches-)

![Deux groupes de cartes. Avec des paramètres appris : les couches de calcul, dense, convolution, récurrente, et les normalisations. Sans paramètre appris : les activations, le pooling, le dropout, l'aplatissement.](schemas/parametres.png)

*À regarder : c'est la règle à retenir du résumé des couches de la §20.5 ; les comptes sont dans les exercices.*

## 20.6 · Quelques exemples ⏩

→ Dans la fiche : [20.6](01_fiche.md#206--quelques-exemples-)

![Une image et les cinq classes les plus probables selon le modèle, classées de la première à la cinquième. Si la bonne classe est la première, la réponse compte pour le top-1 et pour le top-5. Si elle est seulement parmi les cinq, elle ne compte que pour le top-5. Une erreur top-5 est donc bien plus indulgente que l'accuracy usuelle.](schemas/top5.png)

*À regarder : exemple choisi pour l'image : des classes inventées, la bonne réponse en troisième position.*

## 20.7 · Construire un réseau profond ⏩

→ Dans la fiche : [20.7](01_fiche.md#207--construire-un-réseau-profond-)

![Une chaîne de cinq étapes : regarder les données ; les préparer ; choisir l'architecture ; régler les paramètres des couches puis les hyperparamètres, learning rate en tête ; entraîner et évaluer sur la validation. Une flèche de retour : essayer, mesurer, ajuster. Dessous, le conseil de départ : commencer petit, et faire d'abord overfitter quelques centaines d'exemples.](schemas/demarche.png)

*À regarder : les étapes sont celles de la §20.7 ; le test ne sert qu'une fois, à la fin.*

## 20.8 · Interpréter les résultats ⏩

→ Dans la fiche : [20.8](01_fiche.md#208--interpréter-les-résultats-)

![Deux cartes. Un score qui ajoute ou retire des points selon chaque critère : on lit pourquoi. Un réseau de neurones : même avec tous ses calculs montrés, neurone par neurone, l'explication ne satisfait pas, c'est une boîte noire. Dessous, ce qu'on garde dans un domaine régulé : la version des données, le code, les hyperparamètres, les graines, les métriques par sous-groupe.](schemas/interpreter.png)

*À regarder : l'exemple du prêt bancaire est celui de la §20.8 ; le bonus B6 y revient en détail.*

## 20.9 · PyTorch en pratique

→ Dans la fiche : [20.9](01_fiche.md#209--pytorch-en-pratique)

![Un tableau de cinq lignes. L'autograd remplace tes dérivées écrites à la main. nn.Module remplace la liste de poids et la passe avant de ta librairie. Dataset et DataLoader remplacent tes mini-batches. La boucle d'entraînement reprend les mêmes gestes. state_dict sauvegarde les paramètres et les buffers.](schemas/pytorch_objets.png)

*À regarder : c'est le fil de la §20.9 ; son tableau détaille chaque correspondance.*

## 20.10 · Régulariser un réseau

→ Dans la fiche : [20.10](01_fiche.md#2010--régulariser-un-réseau)

![Quatre cartes. La pénalité L2, ou weight decay. Le dropout, qui éteint des neurones au hasard pendant l'entraînement. L'early stopping, qui garde les poids de la meilleure epoch de validation. L'ablation, pour savoir ce qu'apporte chaque technique : on part de tout et l'on en retire une à la fois.](schemas/regulariser.png)

*À regarder : les techniques sont celles de la §20.10 ; la batchnorm est traitée plus haut dans la fiche.*

## 20.11 · Les connexions résiduelles

→ Dans la fiche : [20.11](01_fiche.md#2011--les-connexions-résiduelles)

![Deux rangées de 30 blocs ; une barre de hauteur 1, le gradient, part de la sortie à droite et remonte vers l'entrée : sans connexion résiduelle, chaque bloc la multiplie par un facteur entre 0,6 et 0,95 et elle fond jusqu'à 0,0003 ; avec, chaque bloc la multiplie par 1 plus un petit nombre, et elle reste autour de 1 jusqu'au premier bloc](figures/anim_voie_directe.gif)

*Regarde la rangée du haut fondre bloc après bloc, alors que celle du bas, que la voie directe recopie à chaque bloc, ne s'éloigne jamais beaucoup de 1. — [version fixe](figures/anim_voie_directe.png) · [pas à pas](figures/anim_voie_directe_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
