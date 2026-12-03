# 24 · PyTorch en pratique 2 : améliorer, chercher, CNN et RNN — fiche de cours

> **Ce que tu sauras faire.** Rendre un réseau meilleur par des expériences propres (un réglage à la fois, un journal de chaque essai), confier la validation croisée et la recherche d'hyperparamètres à scikit-learn, puis construire en PyTorch les deux grandes familles d'architectures que tu as écrites à la main aux ch. 21 et 22 : des CNN sur CIFAR-10 (stride, batchnorm, augmentation, blocs résiduels) et des LSTM sur des séries et du texte. Tu réutilises ta `fit()` du ch. 23 ; tout ce qui ne concerne que Keras est dans `annexes/keras_vers_pytorch.md`.

| | |
|---|---|
| **Livre** | vol. 2, ch. 24 « Keras Part 2 », p. 1209-1379 (§24.1 à §24.6) ; annexe repliée en fin de fiche |
| **Temps total estimé** | ≈ 20,5 h : la fiche ≈ 1 h 10 (ses ✋ et ses animations compris), exercices ≈ 18,5 h, 18 flashcards ≈ 0,6 h ; lecture d'origine facultative (annexe en fin de fiche) ; parcours rapide ≈ 10,8 h |
| **Prérequis** | ch. 8 et 15 (validation croisée, `Pipeline`, `GridSearchCV`) · ch. 12 (`MinMaxScaler`) · ch. 20 (dropout, batchnorm) · ch. 21 et 22 (convolution, LSTM) · ch. 23 (`fit()`) |
| **mylearn** | aucun nouveau module : le notebook réutilise `mylearn.sequences` (ch. 22) et `MinMaxScaler` (ch. 12) |

## Feuille de route

**Objectif en une phrase :** passer de « mon réseau tourne » à « je sais l'améliorer, le régler et le construire pour des images ou des séquences ». **Temps :** ≈ 20,5 h ; parcours rapide ≈ 10,8 h.

1. ☐ **Notebook d'abord** : la mise en bouche (2 minutes, rien à écrire).
2. ☐ **Lis** §24.1 à §24.2.7 (réponds à chaque ✋ avant de déplier) → quiz Q1 à Q3, rappel R1 → **notebook** partie A (la manipulation « bruit du gradient » avant 24.11).
3. ☐ **Lis** §24.3 → quiz Q4, Q5 → papier ✏️ 24.1, ⚖️ 24.9 → **notebook** partie B.
4. ☐ **Lis** §24.4 → quiz Q6 à Q9, rappel R2 → ✏️ 24.2, 24.3, 🗣️ 24.8 → **notebook** partie C (la manipulation « augmentation » après 24.22).
5. ☐ **Lis** §24.5 (regarde l'animation `output` contre `h_n`) → quiz Q10, Q11, rappel R3 → ✏️ 24.4, 24.5 → **notebook** partie D.
6. ☐ **Lis** §24.6 et §24.7 (regarde l'animation du bloc résiduel) → quiz Q12 → 🧮 24.7, 📄 24.10 → **notebook** partie E, puis la **partie 0** en fin de notebook : reporte tes réponses courtes.
7. ☐ **Entretien** 24.E1 à 24.E5 à voix haute, une minute chacune, puis les **flashcards** (10 min par jour jusqu'au checkpoint).

Si tu bloques : 15 minutes, puis `04_indices.md`. Les encadrés repliés et les exercices *facultatifs* se sautent sans dommage.

<details>
<summary>Quel exercice pour quelle section (tableau de correspondance)</summary>

| Section | Quiz 🧠 et rappels 🔁 | Papier ✏️ ∂ 🧮 et réflexion | Notebook | Entretien 💼 |
|---|---|---|---|---|
| 24.1 et 24.2.1 Pourquoi, combien d'hyperparamètres | Q1 | 24.1 | | E1 |
| 24.2.2 La taille de batch | Q1, Q2, R1 | | 24.11, 24.15 | E1 |
| 24.2.3 à 24.2.5 Capacité | Q3 | | 24.12 | |
| 24.2.6 et 24.2.7 Dropout, max-norm, learning rate | Q3 | 24.6 | 24.13 à 24.15 | E3 |
| 24.3 et 24.3.1 L'estimateur | Q4, Q5 | 24.1 | 24.16 | |
| 24.3.2 et 24.3.3 Validation croisée et normalisation | Q4 | | 24.17 | E4 |
| 24.3.4 et 24.4.8 Recherche d'hyperparamètres | Q5 | 24.1, 24.7, 24.9 | 24.18 | E1 |
| 24.4 à 24.4.3 Couches, données, convolutions | Q6, Q7, R2 | 24.2 | 24.19, 24.20 | E5 |
| 24.4.4 et 24.4.5 Des CNN, des motifs | Q9 | 24.2, 24.3, 24.10 | 24.20, 24.21, 24.31 | E3, E5 |
| 24.4.6 et 24.4.7 Augmentation, données synthétiques | Q8 | 24.8 | 24.22, 24.23, 24.24, 24.31 | E2 |
| 24.5 à 24.5.7 Des séries pour un LSTM | Q10 | 24.5 | 24.25, 24.26 | |
| 24.5.8 à 24.5.10 Sorties, état porté, couche par pas | Q11 | 24.4 | 24.27 | |
| 24.5.11 Générer du texte | R3 | | 24.30 | |
| 24.6 Au-delà de `nn.Sequential` | Q12 | 24.10 | 24.28, 24.31 | |
| 24.7 Précision mixte et compilation | | 24.7 | 24.29 | |

</details>

## Objectifs d'apprentissage

À la fin de ce chapitre, tu sais :
1. **Améliorer** un réseau par expériences (un réglage à la fois, un journal) et le **régulariser** (dropout, batchnorm, augmentation).
2. **Régler** un réseau PyTorch avec scikit-learn : estimateur maison, `Pipeline` sans fuite, validation croisée, recherches.
3. **Construire** des CNN sur CIFAR-10 (stride, batchnorm, blocs résiduels) et des LSTM sur des séries et du texte, en lisant `output` et `h_n`.
4. **Écrire** dans `forward()` des modèles qui ne sont pas une pile, et **mesurer** une accélération avant d'y croire.

> 🎯 **Où tu vas t'en servir**
> - **Mini-projet :** MP5.2 : l'augmentation `transforms.v2` de ton pipeline CIFAR-10 (📦 24.23) ; MP5.4 : tes blocs résiduels (📦 24.28) ; MP5.5 : la recherche au hasard puis le zoom (📦 24.18) et le journal de tes runs (🛠️ 24.15).
> - **Entretien :** « comment organises-tu une recherche avec un budget limité ? » (💼 24.E1), « pourquoi l'augmentation généralise ? » (24.E2), « dropout ou batchnorm ? » (24.E3), « la fuite dans une validation croisée » (24.E4), « que fait la batchnorm en évaluation ? » (24.E5).
> - **Métier :** améliorer un modèle existant est l'essentiel du travail quotidien : un réglage à la fois, un journal, des courbes qu'on sait lire, et un budget de calcul compté avant de lancer.
> - **Ce que tu sauras montrer :** un réseau PyTorch réglé par `GridSearchCV`, un CNN CIFAR-10 augmenté à blocs résiduels de moins de 100 000 paramètres, et le journal de tous tes essais.
> - **Si tu n'as que 20 minutes ce soir :** ✏️ 24.1, 🧠 24.Q8, les dix premières flashcards.

## L'essentiel en 10 lignes

1. Un petit MLP a déjà des dizaines d'hyperparamètres qui interagissent ; on améliore un modèle par petites étapes, un hyperparamètre et un objectif à la fois, en notant chaque essai.
2. La taille de batch $B$ règle le bruit de chaque pas (écart-type en $1/\sqrt{B}$), le nombre de pas par epoch ($\lceil N/B \rceil$) et le temps de calcul ; elle se règle avec le learning rate.
3. Plus de neurones n'est pas mieux : un réseau trop capable apprend les détails du train et surapprend plus vite ; le dropout (un nouveau masque à chaque passe avant) le freine.
4. Pour régler un réseau avec scikit-learn, on l'habille en **estimateur** : `__init__` range ses réglages, `fit` entraîne un réseau neuf et rend `self`, `predict` prédit.
5. Tout prétraitement qui apprend quelque chose (min, max, moyenne) va **dans** le `Pipeline`, pour être réappris sur le train de chaque fold.
6. Une grille coûte le produit des nombres de valeurs, fois le nombre de folds ; le hasard essaie plus de valeurs de chaque hyperparamètre pour le même budget ; un zoom resserre ensuite.
7. Un CNN PyTorch prend des tenseurs $(N, C, H, W)$ ; `nn.Conv2d` demande ses canaux d'entrée et n'a pas d'activation ; un stride de 2 remplace souvent le pooling pour bien moins de calculs ; la batchnorm se place entre la convolution et l'activation.
8. L'augmentation transforme chaque image d'entraînement au hasard, à chaque epoch, sans changer son label ; seulement le train, seulement des transformations plausibles.
9. Pour une série : scaler appris sur le train, fenêtres $(N, w, 1)$, `inverse_transform`, RMSE en unités d'origine ; `nn.LSTM` rend la sortie de tous les pas (`output`) et l'état final de chaque couche (`h_n`, `c_n`).
10. En PyTorch, toute architecture s'écrit dans `forward()` : une couche appelée deux fois partage ses poids, deux branches se somment par `+`, et le bloc résiduel $y = F(x) + x$ permet des réseaux très profonds.

![La carte du chapitre en cinq étapes : A améliorer un MLP, B scikit-learn, C des CNN sur CIFAR-10, D des séries et un LSTM, E au-delà de Sequential](figures/carte.png)

*À regarder : la carte du chapitre, qui est aussi le plan du notebook ; A et B règlent un réseau, C et D construisent les architectures des ch. 21 et 22, E sort de la pile de couches.*

> 📐 **Conventions de la fiche** — celles de PyTorch : images $(N, C, H, W)$, séquences $(N, T, D)$ avec `batch_first=True`, $H$ valeurs d'état pour un RNN. Les epochs se comptent à partir de 1 ; un « fold » est l'une des $K$ parts d'une validation croisée (ch. 8). Les durées de 2017 citées ici ne valent que par leurs rapports.

## 24.1 · Pourquoi ce chapitre ?

Le ch. 23 a mené un MLP de bout en bout. Celui-ci apprend à le rendre meilleur, puis à construire avec la bibliothèque les CNN et les RNN des ch. 21 et 22 ; ses architectures à branches (§24.6) préparent le ch. 25.

## 24.2 · Améliorer le modèle ⏩

Le point de départ est le MLP du ch. 23 (784 neurones cachés, ≈ 88 % sur Fashion-MNIST). Gagner encore quelques points est difficile : une amélioration est souvent l'addition de petits gains.

### 24.2.1 · Compter les hyperparamètres ⏩

Un hyperparamètre est un réglage que l'on choisit, par opposition aux poids, que l'entraînement apprend (ch. 1). Garder une valeur par défaut est aussi un choix : en les comptant, un petit MLP de deux couches avec Adam en a déjà 27, dans l'architecture (couches, neurones, activation, dropout), la loss, l'optimiseur (`lr`, `betas`, `weight_decay`), la boucle (taille de batch, epochs, planning, graine) et les données (normalisation, augmentation). Deux difficultés. Le nombre : $k$ hyperparamètres à $v$ valeurs donnent $v^k$ combinaisons (5 hyperparamètres à 4 valeurs : déjà $4^5 = 1\ 024$ entraînements). Et les **interactions** : le meilleur learning rate dépend de la taille de batch, le meilleur taux de dropout de la taille du réseau. Seule la compréhension de ce que fait chaque réglage permet de choisir où chercher.

### 24.2.2 · Changer un seul hyperparamètre ⏩

La règle de toute expérimentation est de ne changer qu'une chose à la fois, pour savoir à quoi attribuer l'effet. Elle est exacte quand les réglages sont **découplés** (indépendants) ; ce n'est presque jamais le cas en deep learning, mais c'est un bon début : on règle un hyperparamètre, puis le suivant, et l'on revient sur le premier si besoin.

Premier candidat : la **taille de batch**. Entraîne le même MLP avec des batches de 2 048, 512, 64 et 8 exemples et tu observes trois choses : les courbes sont d'autant plus agitées que le batch est petit ; l'accuracy d'entraînement finit au même niveau ; et, à learning rate égal, l'écart entre train et validation grandit plus tôt quand le batch rapetisse. Sur un CPU, une epoch dure aussi plus longtemps avec de petits batches.

> ✋ **Arrête-toi — combien de pas, et quel bruit ?** — 30 000 images, des batches de 64 : combien de mises à jour par epoch ? Et si l'on passe à des batches de 1 024, par combien le bruit de chaque pas est-il divisé ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $\lceil 30\ 000 / 64 \rceil = \lceil 468{,}75 \rceil = 469$ mises à jour (la dernière sur un batch incomplet). Le batch est multiplié par 16, l'écart-type du gradient divisé par $\sqrt{16} = 4$ ; mais il n'y a plus que 30 pas par epoch.
>
> </details>

Trois mécanismes expliquent ces courbes :
- **Le bruit.** Le gradient d'un mini-batch est une moyenne sur $B$ exemples : il estime le vrai gradient avec un écart-type proportionnel à $1/\sqrt{B}$ (encadré). Diviser le batch par 16 multiplie ce bruit par 4.
- **Le nombre de pas.** Une epoch de $N$ exemples fait $\lceil N/B \rceil$ mises à jour : un petit batch fait beaucoup plus de pas, chacun plus bruité ; à learning rate égal, il va plus loin en une epoch, et apprend aussi le train plus vite.
- **Le temps.** Un pas a un coût fixe : beaucoup de petits pas coûtent plus cher que quelques gros.

> 🧮 **Rappel maths — le bruit d'une moyenne** — Si les gradients des exemples ont une variance $\sigma^2$ autour du vrai gradient $g$ et sont tirés indépendamment, leur moyenne sur $B$ exemples a pour espérance $g$ et pour variance $\sigma^2/B$ (ch. 2) : son écart-type vaut $\sigma/\sqrt{B}$. Passer de $B = 16$ à $B = 256$ divise le bruit par $\sqrt{16} = 4$, mais multiplie par 16 le calcul de chaque pas.

La manipulation du notebook, avant le 🔬 24.11, te fait tourner le curseur $B$ et voir le nuage des gradients se resserrer.

> 🕰️ **Mise à jour (2026) — taille de batch et learning rate** — **En 2018 :** « les grands batches sont préférables », d'après des courbes à learning rate fixe. · **Aujourd'hui :** la taille de batch se règle **avec** le learning rate : la règle d'échelle linéaire (Goyal et coll., 2017) multiplie le learning rate par $k$ quand le batch est multiplié par $k$, avec un warmup ; le rapport learning rate / batch règle le niveau de bruit (Smith et Le, 2018). · **Faut-il quand même l'apprendre ?** Oui : changer le batch sans retoucher le learning rate change deux choses à la fois. · *Sources :* [Goyal et coll., arXiv:1706.02677](https://arxiv.org/abs/1706.02677), [Smith et Le, arXiv:1710.06451](https://arxiv.org/abs/1710.06451).

<details>
<summary>📚 Pour aller plus loin — grands batches et généralisation (≈ 1 min)</summary>

Keskar et coll. (2017) ont observé que les très grands batches généralisent souvent moins bien (des minima « pointus » : des creux étroits de la loss, où un petit déplacement des poids la fait beaucoup monter), Hoffer et coll. (2017) que cet écart se réduit en entraînant plus longtemps, et Smith et coll. (2018) qu'augmenter la taille de batch peut remplacer une baisse du learning rate. *Sources :* [Keskar et coll., arXiv:1609.04836](https://arxiv.org/abs/1609.04836), [Hoffer et coll., arXiv:1705.08741](https://arxiv.org/abs/1705.08741), [Smith et coll., arXiv:1711.00489](https://arxiv.org/abs/1711.00489).

</details>

Le 🔬 24.11 refait l'expérience sur Fashion-MNIST (loss, écart entre train et validation, temps par epoch), et le 🛠️ 24.15 te fait noter chaque **run** (*exécution* : un entraînement complet, avec ses réglages et ses résultats) dans un journal.

### 24.2.3 · Autres façons d'améliorer ⏩

Deux conseils. On ne cherche pas **le** meilleur réglage, seulement un réglage assez bon. Et l'on poursuit **un objectif à la fois** : réduire l'overfitting, baisser la loss de test, monter l'accuracy, accélérer l'entraînement, tenir dans la mémoire du GPU… Ces objectifs se contredisent souvent ; on en choisit un ou deux, on règle ce qui les sert, puis on passe aux suivants. Pour comparer des modèles entre eux, on fige le reste : même taille de batch (256 ici), même nombre d'epochs, pas d'early stopping.

### 24.2.4 · Ajouter une deuxième couche dense ⏩

Premier essai : une deuxième couche cachée de 784 neurones. Le modèle d'une couche surapprenait déjà ; avec plus de neurones, il surapprend plus vite : la loss de validation remonte plus tôt et plus haut, et l'accuracy de validation ne gagne presque rien. En PyTorch, le modèle s'écrit en une ligne de plus :

<details>
<summary>`make_mlp`, le MLP de tout le chapitre</summary>

```python
def make_mlp(hidden=(784,), n_classes=10, p_drop=0.0):
    """Flatten, then one Linear + ReLU (+ Dropout) per hidden size, then the output logits."""
    layers, n_in = [nn.Flatten()], 28 * 28
    for n_out in hidden:
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
        if p_drop > 0:
            layers.append(nn.Dropout(p_drop))
        n_in = n_out
    layers.append(nn.Linear(n_in, n_classes))
    return nn.Sequential(*layers)

model = make_mlp(hidden=(784, 784))      # two hidden layers of 784 neurons
```

</details>

### 24.2.5 · Moins, c'est mieux ⏩

On cherche en général **le plus petit réseau** qui donne le résultat voulu : il entraîne et prédit plus vite, et il a moins de capacité inutile à consacrer aux détails du train. Une seule couche de 64 neurones perd un peu d'accuracy, et surapprend encore ; la couper en deux couches de 32 n'apporte rien de plus. On note l'essai et l'on passe au suivant. Le 🔮 24.12 te fait prédire, avant de les entraîner, comment ces quatre MLP se classent.

### 24.2.6 · Ajouter du dropout ⏩

On ajoute alors du dropout (ch. 20) après chacune des deux couches de 32 neurones, avec un taux de 0,2. Résultat typique : les deux losses ne divergent plus, et l'accuracy de validation dépasse même celle d'entraînement (le 📈 24.14 te fait expliquer pourquoi).

En PyTorch, `nn.Dropout(p)` se place **après** l'activation de la couche qu'il touche, et `p` est la fraction des valeurs mises à zéro. C'est le dropout **inversé** du ch. 20 : à l'entraînement, chaque valeur est gardée avec la probabilité $1 - p$ et divisée par $1 - p$ ; en évaluation (`model.eval()`), le module ne fait rien.

$$\tilde h_i = \frac{m_i \cdot h_i}{1 - p}, \qquad m_i \sim \text{Bernoulli}(1 - p) \quad \text{(entraînement)} ; \qquad \tilde h_i = h_i \quad \text{(évaluation).}$$

> ⚠️ **Piège classique — quand le masque change-t-il ?** — On lit souvent que le dropout retire des neurones « avant chaque epoch », ou « après chaque batch ». Ni l'un ni l'autre : un **nouveau masque est tiré à chaque passe avant**, indépendamment pour chaque exemple du mini-batch et pour chaque valeur. Un même neurone peut être éteint pour un exemple et actif pour son voisin dans le même mini-batch. Et un neurone éteint n'est pas « retiré du réseau » : sa sortie vaut zéro pour cet exemple, et aucun gradient ne passe par lui pour cet exemple.

> ⚠️ **Piège classique — le learning rate du dropout avec Adam** — Les auteurs du dropout (Srivastava et coll., 2014) conseillent un learning rate 10 à 100 fois plus grand qu'à l'ordinaire, mais pour **SGD avec momentum**. Appliqué à Adam, dont le pas a déjà la taille du learning rate (ch. 19), ce conseil est désastreux : à 0,1, l'accuracy d'entraînement s'effondre vers 18 % ; à 0,01, elle reste sous celle de 0,001.

<details>
<summary>📚 Pour aller plus loin — la max-norm, pour lire les articles de 2014 (≈ 3 min)</summary>

La **max-norm** limite la norme du vecteur des poids qui arrivent sur chaque neurone : après chaque mise à jour, si cette norme dépasse une constante $c$, on ramène le vecteur sur la sphère de rayon $c$, sans changer sa direction.

$$\mathbf{w} \leftarrow \mathbf{w} \cdot \min\left(1, \frac{c}{\lVert \mathbf{w} \rVert_2}\right)$$

![Trois vecteurs de poids dans le plan et le cercle de rayon c : le vecteur à l'intérieur ne bouge pas, les deux vecteurs à l'extérieur sont ramenés sur le cercle le long de leur direction](figures/max_norm.png)

*À regarder : seuls les vecteurs qui sortent du cercle bougent, et ils glissent le long de leur propre direction.*

Keras l'offre comme une contrainte de couche ; PyTorch n'a pas d'argument équivalent : on l'applique soi-même après `optimizer.step()`, sans gradient. Le poids d'un `nn.Linear` a la forme `(out_features, in_features)` : les poids qui arrivent sur le neurone $j$ forment la **ligne** $j$, et `torch.renorm` sur la dimension 0 ramène chaque ligne à une norme d'au plus $c$.

```python
optimizer.step()
with torch.no_grad():                                   # a projection, not a learning step
    for layer in model.modules():
        if isinstance(layer, nn.Linear) and layer.out_features != n_classes:
            layer.weight.copy_(torch.renorm(layer.weight, p=2, dim=0, maxnorm=3.0))
```

Srivastava et coll. raisonnent en probabilité de **garder** une valeur (de 0,5 à 0,8 pour les couches cachées, 0,8 pour les entrées) et conseillent la max-norm avec $c$ entre 3 et 4. Aujourd'hui, on l'emploie rarement : le weight decay (AdamW, ch. 19) et la batchnorm tiennent les poids en respect plus simplement ; Keras 3 la garde (`keras.constraints.MaxNorm`), PyTorch la code en deux lignes ou par une paramétrisation (`torch.nn.utils.parametrize`, qui recalcule le poids à chaque utilisation au lieu de le projeter après le pas). La 2ᵉ partie du ∂ 24.6 démontre que cette formule est la projection sur la boule de rayon $c$, et le 📦 24.13 (facultatif) l'ajoute au MLP de 32 + 32 neurones. *Sources :* [Srivastava et coll., JMLR 2014](https://jmlr.org/papers/v15/srivastava14a.html), [documentation de `torch.renorm`](https://docs.pytorch.org/docs/2.11/generated/torch.renorm.html).

</details>

Le ∂ 24.6 te fait démontrer que le dropout inversé ne change pas l'espérance des activations.

### 24.2.7 · Observations ⏩

Le bilan : une très grande couche cachée surapprend presque tout de suite ; une couche beaucoup plus petite surapprend moins mais perd de l'accuracy ; deux petites couches avec dropout ramènent l'accuracy sans overfitting. Régler soi-même un petit modèle forge l'intuition, qui servira quand chaque essai coûtera des heures.

> 💼 **En entreprise** — Le journal d'expériences : après dix essais, plus personne ne sait quel run a donné quel chiffre. L'habitude : **un run, une ligne** (JSON lines), écrite automatiquement en fin d'entraînement, avec la date, le commit git, tous les hyperparamètres, la graine, les métriques et la durée. MLflow ou Weights & Biases font de même avec des graphiques. C'est le 🛠️ 24.15 ; le B7 y revient.

## 24.3 · Utiliser scikit-learn ⏩

Scikit-learn sait faire la validation croisée et la recherche d'hyperparamètres (ch. 15). Pour un réseau, chaque fold est un entraînement complet : on cherche d'abord sur un **petit sous-ensemble représentatif** (6 000 images en mode rapide), puis on resserre sur des sous-ensembles plus grands.

### 24.3.1 · Habiller un réseau en estimateur ⏩

Pour scikit-learn, un modèle est un **estimateur** : un objet qui respecte quelques conventions (ch. 15). Il suffit donc d'habiller un réseau pour que `cross_val_score` ou `GridSearchCV` s'en servent sans savoir ce qu'il y a dedans. Une recherche doit construire un modèle **neuf** pour chaque combinaison et chaque fold : l'estimateur range la recette (les réglages), pas un réseau déjà entraîné. Des bibliothèques le font pour toi (skorch pour PyTorch, les adaptateurs de Keras : voir `annexes/keras_vers_pytorch.md`) ; tu écris le tien, pour voir ce qu'elles font.

Le contrat d'un estimateur, rappelé du ch. 15 :
- `__init__` **range** ses arguments dans des attributs de même nom, sans rien calculer ni vérifier : `clone` (que la validation croisée et la recherche appellent avant chaque entraînement) recrée l'objet à partir de `get_params()`, qui lit ces attributs ;
- `BaseEstimator` fournit `get_params()` et `set_params()` d'après la signature de `__init__` : pas de `*args` ni de `**kwargs` dans cette signature ;
- `fit(X, y)` construit un réseau **neuf**, l'entraîne, range ce qu'il a appris dans des attributs finis par `_` (`model_`, `classes_`, `history_`) et rend `self` ;
- `predict(X)` rend des labels de la même nature que `y` ; `predict_proba(X)` des probabilités dont les colonnes suivent `classes_` ;
- `ClassifierMixin`, placé **avant** `BaseEstimator` dans la liste des classes mères, apporte `score(X, y)` (l'accuracy) et le statut de classifieur, qui fait choisir à `cross_val_score` des folds stratifiés.

<details>
<summary>Le squelette de l'estimateur, en code</summary>

```python
from sklearn.base import BaseEstimator, ClassifierMixin

class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    """A small PyTorch MLP dressed as a scikit-learn classifier."""

    def __init__(self, hidden=(32, 32), p_drop=0.2, lr=1e-3, epochs=5, batch_size=256, seed=0):
        self.hidden = hidden          # store, nothing else: clone() rebuilds from get_params()
        self.p_drop = p_drop
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X, y): ...          # a fresh network for every call, learned attributes end with "_"
    def predict(self, X): ...
```

</details>

Le 📦 24.16 te fait écrire `fit` et `predict` (avec ta boucle du ch. 23), et vérifier que `clone` et `set_params` marchent.

### 24.3.2 · La validation croisée ⏩

Pourquoi valider par folds quand on a un grand jeu de validation ? Deux cas. Le jeu de validation peut **ne pas représenter** les données : un fichier trié par classe dont on garderait les 10 % de la fin pour valider ne contiendrait que des bottines. Et le dataset peut être **trop petit** pour qu'on en sacrifie une part (ch. 8).

Côté scikit-learn, rien ne change pour un réseau, à un détail près : un estimateur reçoit un tableau 2D, une ligne par exemple, et des labels **entiers** (pas one-hot). Les images `(N, 28, 28)` s'aplatissent donc d'abord en lignes de 784 pixels :

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

X_train = X_train.reshape(len(X_train), -1).astype(np.float32) / 255   # (N, 784): one row per example
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(TorchMLPClassifier(epochs=3), X_train, y_train, cv=cv)   # one fresh network per fold
print(scores.mean(), scores.std())
```

### 24.3.3 · La validation croisée avec normalisation ⏩

Si l'on normalise tout le train avant de découper, chaque fold de validation a influencé les statistiques qui le transforment : c'est une fuite de données (ch. 8 et 12). La règle : tout ce qui **apprend** sur les données (min et max, moyenne et écart-type, vocabulaire…) va dans un `Pipeline`, que scikit-learn réajuste sur la partie d'entraînement de chaque fold, puis applique tel quel à la partie de validation.

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler

pipe_named = Pipeline([("scale", MinMaxScaler()), ("net", TorchMLPClassifier())])    # named steps
pipe = make_pipeline(MinMaxScaler(), TorchMLPClassifier())                      # names: lower-case class names
scores = cross_val_score(pipe, X_train, y_train, cv=cv)
```

`make_pipeline` nomme les étapes d'après leur classe, en minuscules (`"minmaxscaler"`, `"torchmlpclassifier"`) ; ces noms servent dès qu'une recherche règle un hyperparamètre d'une étape. Sur des pixels déjà divisés par 255, la normalisation ne change presque rien, mais c'est un réflexe à garder.

<details>
<summary>Pourquoi `MinMaxScaler` est un mauvais choix pour des images</summary>

Il met chaque **pixel** à l'échelle séparément. Un pixel du bord, presque toujours noir dans le train, voit son maximum minuscule agrandi jusqu'à 1, et le moindre gris sur une image de validation y devient une valeur bien supérieure à 1. Pour des images, on préfère une mise à l'échelle **globale** (diviser par 255, ou une moyenne et un écart-type communs à tous les pixels).

</details>

### 24.3.4 · La recherche d'hyperparamètres ⏩

Chaque combinaison de réglages est un point d'un **espace de recherche**, qui a autant de dimensions que d'hyperparamètres ; chaque point a une valeur, le score de validation croisée. Chercher, c'est se promener dans cet espace à la recherche des régions où le score est haut.

> ✋ **Arrête-toi — le prix d'une grille** — Trois hyperparamètres à 3 valeurs chacun, une validation croisée à 5 folds : combien d'entraînements fait `GridSearchCV` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $5 \times (3 \times 3 \times 3) = 135$, plus un dernier sur tout le train avec les meilleurs réglages (`refit=True`, le défaut) : 136.
>
> </details>

`GridSearchCV` essaie **toutes** les combinaisons d'une grille. Pour régler une étape d'un pipeline, chaque clé s'écrit `étape__paramètre`, avec **deux** tirets bas (ch. 15) :

```python
from sklearn.model_selection import GridSearchCV

param_grid = {"net__hidden": [(32,), (32, 32), (64, 64)],
              "net__lr": [1e-3, 3e-3]}
search = GridSearchCV(pipe_named, param_grid, cv=3)          # pipe_named: steps "scale" and "net"
search.fit(X_train, y_train)
print(search.best_params_, search.best_score_)               # cv_results_ holds every candidate
```

Le coût se compte à l'avance : $K$ folds fois le produit des nombres de valeurs, ici $3 \times (3 \times 2) = 18$ entraînements, plus le dernier. `cv_results_` range, pour chaque candidat, ses réglages (`"params"`), sa moyenne (`"mean_test_score"`), son écart-type sur les folds (`"std_test_score"`) et son rang (`"rank_test_score"`). La grille parcourt ses clés dans l'ordre alphabétique (`ParameterGrid` les trie) : la première varie le plus lentement.

Lis le graphique des scores, pas seulement le meilleur point : il dit dans quelle direction resserrer (moins de couches, plus de neurones…), jusqu'à ce que les écarts entre candidats deviennent minuscules. C'est la **recherche multirésolution** (*coarse-to-fine search*) : une grille large et grossière, puis des grilles plus fines autour des meilleures régions, comme on zoome sur une carte.

`RandomizedSearchCV` tire au hasard `n_iter` combinaisons : dans des listes, ou dans des **distributions**, ce qui permet de chercher un learning rate sur une échelle logarithmique (`scipy.stats.loguniform(1e-4, 1e-1)`). Bergstra et Bengio (2012) ont montré pourquoi c'est souvent mieux qu'une grille : en général, seuls quelques hyperparamètres comptent vraiment. Une grille de $3 \times 3$ n'essaie que 3 valeurs de chacun ; 9 tirages en essaient 9 de chacun, pour le même coût (figure). Et le hasard donne une garantie simple : si une fraction $q$ des réglages possibles est « assez bonne », la probabilité qu'au moins un de $n$ tirages indépendants y tombe vaut $1 - (1 - q)^n$. Pour viser les 10 % meilleurs réglages, 10 tirages réussissent avec la probabilité $1 - 0{,}9^{10} \approx 0{,}65$, quel que soit le nombre d'hyperparamètres (✏️ 24.1).

![À gauche, une grille de 3 × 3 réglages sur deux hyperparamètres, dont un seul compte ; à droite, 9 réglages tirés au hasard : la grille n'essaie que 3 valeurs de l'hyperparamètre important, le tirage en essaie 9 et trouve un meilleur score](figures/recherche.png)

*À regarder : les projections sur l'axe du bas. La grille empile ses points sur trois colonnes ; le hasard en pose neuf, et l'un d'eux tombe près du pic.*

<details>
<summary>🕰️ Mise à jour (2026) — la recherche d'hyperparamètres (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — la recherche d'hyperparamètres** — **En 2018 :** `GridSearchCV` à 3 folds par défaut, `RandomizedSearchCV`, et Spearmint pour la recherche bayésienne. · **Aujourd'hui :** le `cv` par défaut est passé à 5 folds (scikit-learn 0.22) ; `HalvingGridSearchCV` élimine les mauvais candidats sur un petit budget ; [Optuna](https://optuna.org/) ou Ray Tune font les recherches bayésiennes et par élimination ; Spearmint n'est plus maintenu. · **Faut-il quand même l'apprendre ?** Oui : la grille, le hasard et le zoom restent la base. · *Sources :* [guide de scikit-learn](https://scikit-learn.org/1.6/modules/grid_search.html#successive-halving-user-guide), [Bergstra et Bengio, JMLR 2012](https://jmlr.org/papers/v13/bergstra12a.html).

</details>

Le 📦 24.17 te fait valider ton estimateur par folds stratifiés avec la normalisation dans un pipeline, et le 📦 24.18 enchaîner une grille, une recherche au hasard et un zoom.

## 24.4 · Réseaux convolutifs ⏩

Rappel du ch. 21 : chaque filtre d'une convolution balaie toute l'entrée et produit un canal de sortie. On part souvent d'un réseau déjà entraîné (ch. 23), mais savoir construire un CNN reste ce qui permet de le modifier et de le diagnostiquer.

### 24.4.1 · Les couches utilitaires ⏩

Les opérations utilitaires d'un réseau d'images sont des modules (et des fonctions de `torch.nn.functional`) : `nn.Flatten()`, `nn.MaxPool2d(2)`, `nn.AdaptiveAvgPool2d(1)` (le pooling moyen global), `nn.BatchNorm2d(C)`, `nn.Dropout2d(p)` (qui éteint des canaux entiers) ; recadrer est une tranche (`x[..., 2:-2, 2:-2]`). Leurs noms Keras sont dans `annexes/keras_vers_pytorch.md`.

> ⚠️ **Piège classique — la batchnorm n'est pas d'abord une régularisation** — On la présente parfois comme une régularisation qui ramène chaque batch à une moyenne nulle et un écart-type de 1, et empêcherait les **poids** de grandir. Elle normalise les **activations** de chaque canal sur le mini-batch, puis leur applique un facteur $\gamma$ et un décalage $\beta$ appris : la sortie n'a donc pas forcément une moyenne nulle ni un écart-type de 1. Ioffe et Szegedy (2015) l'ont conçue pour accélérer et stabiliser l'entraînement ; l'effet régularisant (le bruit des statistiques d'un mini-batch) est secondaire. En évaluation, elle utilise ses statistiques glissantes (ch. 20, 💼 24.E5).

### 24.4.2 · Préparer les données pour un CNN ⏩

Un MLP voit chaque image comme une ligne de 784 nombres, et perd la notion de voisinage vertical entre pixels. Un CNN garde l'image en volume. En PyTorch, un mini-batch a la forme $(N, C, H, W)$ : 1 canal pour Fashion-MNIST, 3 pour une image en couleur, une dizaine pour une image satellite. Les 50 000 images de CIFAR-10 forment un tenseur $(50\ 000, 3, 32, 32)$. Pour passer d'un tableau NHWC (le format de `wb.datasets.load_cifar10` et des images PIL) à NCHW, c'est `permute(0, 3, 1, 2)`, jamais un `reshape` : revois l'animation `reshape` contre `permute` du ch. 23 (§23.5.1, [`anim_reshape_permute.gif`](../ch23_pytorch_1/figures/anim_reshape_permute.gif)), c'est le piège du 🐛 24.19.

On **standardise par canal**, avec la moyenne et l'écart-type de chaque canal calculés sur le train (CIFAR-10 : environ 0,49, 0,48 et 0,45 pour R, V et B, après division par 255). Avec `torchvision.transforms.v2`, la préparation d'une image est une suite de transformations, appliquée par le `Dataset` à chaque image :

```python
import torch
from torchvision.transforms import v2

MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)       # CIFAR-10 train, per channel, after /255
to_input = v2.Compose([
    v2.ToImage(),                                # HWC uint8 array -> CHW tensor
    v2.ToDtype(torch.float32, scale=True),       # uint8 0..255 -> float32 0..1
    v2.Normalize(MEAN, STD),                     # per-channel standardisation
])
```

<details>
<summary>🕰️ Mise à jour (2026) — mettre les images à l'échelle (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — mettre les images à l'échelle** — **En 2018 :** des entrées dans $[-1, 1]$, $x' = x / 127{,}5 - 1$. · **Aujourd'hui :** on standardise par canal (`v2.Normalize(mean, std)`), avec les statistiques du train, ou celles d'ImageNet pour un réseau pré-entraîné ; avec la batchnorm, le réseau est de toute façon peu sensible à ce choix. · **Faut-il quand même l'apprendre ?** Oui : centrer et réduire les entrées reste indispensable ; seule la recette a changé. · *Sources :* [documentation de `v2.Normalize`](https://docs.pytorch.org/vision/0.26/generated/torchvision.transforms.v2.Normalize.html), [notes de CS231n](https://cs231n.github.io/neural-networks-2/).

</details>

### 24.4.3 · Les couches de convolution ⏩

`nn.Conv2d` demande les deux nombres de canaux, d'entrée et de sortie (`nn.LazyConv2d` devine le premier à la première passe, comme `nn.LazyLinear` au ch. 23) :

```python
nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=1, padding="same")
```

> ✋ **Arrête-toi — les paramètres d'une convolution** — Combien de paramètres a `nn.Conv2d(16, 32, 3)` ? Rappelle-toi : chaque filtre a autant de canaux que l'entrée, et un biais.
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Chaque filtre : $16 \times 3 \times 3 = 144$ poids, plus un biais, soit 145 ; 32 filtres : $32 \times 145 = 4\ 640$ paramètres.
>
> </details>

Chaque filtre a autant de canaux que l'entrée, et le nombre de canaux de sortie est le nombre de filtres. D'où le nombre de paramètres d'une convolution et le nombre de multiplications-additions (MAC) qu'elle fait pour une image :

$$P_{\text{conv}} = C_{out} \cdot (C_{in} \cdot k_h \cdot k_w + 1), \qquad \text{MAC}_ {\text{conv}} = H_{out} \cdot W_{out} \cdot C_{out} \cdot C_{in} \cdot k_h \cdot k_w .$$

Exemple : `nn.Conv2d(3, 8, 3, padding=1)` sur une image $32 \times 32$ a $8 \times (27 + 1) = 224$ paramètres et fait $32 \times 32 \times 8 \times 27 = 221\ 184$ MAC par image. Une convolution est économe en paramètres (le filtre est partagé par toutes les positions) mais pas en calculs (il est appliqué à chaque position).

Trois points demandent de l'attention :
- **Le padding.** `padding=0` (« valid ») ne pose le filtre que là où il tient entier ; `padding="same"` complète de zéros pour garder la taille, mais PyTorch ne l'accepte qu'avec un stride de 1 ; pour un noyau impair $k$ avec un stride de 2, on écrit `padding=k // 2`, ce qui donne $\lceil H/s \rceil$ (🔁 R2). La taille de sortie suit la formule du ch. 21 : $H_{out} = \lfloor (H + 2p - k)/s \rfloor + 1$.
- **L'activation.** `nn.Conv2d` n'en a pas : on ajoute un `nn.ReLU()` après, sinon deux convolutions de suite n'en font qu'une, linéaire.
- **La forme de l'entrée.** PyTorch ne la demande pas : les formes se lisent à l'appel (`model(torch.zeros(1, 3, 32, 32)).shape` les vérifie).

### 24.4.4 · Des CNN pour classer des images ⏩

Une série classique de CNN sur MNIST (2017, CPU) résume ce qu'on gagne et ce qu'on paie : deux convolutions suivies chacune d'un max pooling montent à 99,4 % ; remplacer chaque pooling par un **stride de 2** donne 99,1 % en **un quart du temps** (36 s par epoch au lieu de 147). Trois leçons : un réseau plus profond, avec du dropout, surapprend moins ; réduire la taille de l'image au fil du réseau (pooling ou stride) aide chaque couche à voir de plus grandes zones ; et le stride fait presque aussi bien que le pooling pour bien moins de calculs, puisque chaque convolution n'est calculée qu'à une position sur quatre (revois la figure [`stride_pooling.png`](../ch21_cnn/figures/stride_pooling.png) du ch. 21, §21.4.2). Le ✏️ 24.3 compare ce gain de calcul aux durées mesurées, et le ✏️ 24.2 refait le compte des valeurs qui arrivent aux couches denses.

La batchnorm se place **entre la convolution et l'activation** ; la convolution s'écrit donc sans activation, et sans biais :

```python
def conv_bn_relu(c_in, c_out, k, stride=1):
    """Conv (no bias: the batchnorm beta replaces it), then BatchNorm2d, then ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
    )
```

Le biais est inutile avant une batchnorm : elle soustrait la moyenne de chaque canal, biais compris, et son $\beta$ joue ce rôle (`bias=False`, comme dans les ResNet de torchvision). Le 🔬 24.21 compare dropout, batchnorm et les deux sur CIFAR-10, en regardant l'accuracy et l'écart entre train et validation.

Le workbook passe à **CIFAR-10** (ch. 21) : des photos $32 \times 32$ en couleur de dix classes (avions, voitures, oiseaux, chats…), bien plus difficiles que MNIST, où un CNN simple plafonne vers 60 à 70 % et où l'augmentation et la profondeur font une vraie différence. Le 🐛 24.19 te fait réparer un CNN traduit trop littéralement du Keras, et le 📦 24.20 passer d'un CNN simple à un CNN profond.

### 24.4.5 · Des motifs d'architecture

Beaucoup de CNN classiques (VGG, ch. 20) répètent un **bloc** : quelques convolutions, puis un pooling $2 \times 2$ qui divise la taille par deux, en **doublant le nombre de canaux** : le calcul par couche reste du même ordre (surface divisée par 4, $C_{in} C_{out}$ multiplié par 4).

Les architectures modernes ont gardé le bloc répété, avec trois changements : le stride remplace souvent le pooling (Springenberg et coll., 2015) ; la tête finit par un **pooling moyen global** (`nn.AdaptiveAvgPool2d(1)`) au lieu de grosses couches denses, ce qui économise l'essentiel des paramètres ; et les blocs sont **résiduels** (§24.6.2).

### 24.4.6 · L'augmentation de données ⏩

Le meilleur moyen d'améliorer un modèle est souvent de lui donner plus de données d'entraînement. Avec des images, on en fabrique en transformant celles qu'on a : décaler, agrandir un peu, tourner, retourner en miroir, changer la luminosité. C'est l'**augmentation de données** (*data augmentation*) : chaque image transformée garde le label de l'original.

> ✋ **Arrête-toi — une transformation plausible ?** — Pour des chiffres manuscrits, laquelle de ces transformations est implausible : un décalage de 2 pixels, une rotation de 10°, un miroir gauche-droite, un léger zoom ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> Le miroir : un « 2 » ou un « 7 » retourné n'est plus un chiffre qu'on écrit (et un « 6 » tourné de 180° deviendrait un « 9 »). Les trois autres produisent des chiffres qu'on pourrait rencontrer.
>
> </details>

La règle d'or : une transformation doit produire une image **plausible**, que le modèle pourrait rencontrer. Une transformation implausible gaspille la capacité du réseau, et peut même lui apprendre à confondre des classes. Le choix dépend donc des données : la symétrie gauche-droite convient aux photos d'animaux et de véhicules, pas aux chiffres ni aux lettres ; le haut et le bas d'une photo ne s'échangent presque jamais.

![Une photo de CIFAR-10 et sept versions transformées : miroir, recadrage décalé avec marge, petite rotation, luminosité et contraste, recadrage et miroir, léger agrandissement ; en dernier, un retournement haut-bas, barré : une transformation implausible](figures/augmentation.png)

*À regarder : le cheval reste un cheval dans les six premières versions ; la dernière, la tête en bas, n'arrive jamais dans CIFAR-10.*

En PyTorch, l'augmentation est une transformation aléatoire appliquée par le `Dataset` chaque fois qu'il rend une image : à chaque epoch, chaque image du train est transformée **différemment**, sans rien stocker, et `DataLoader(num_workers=...)` prépare les batches suivants en parallèle dans des **workers** (*processus de chargement*).

```python
train_tf = v2.Compose([
    v2.ToImage(),
    v2.RandomCrop(32, padding=4),                # shift by up to 4 pixels (zero padding, then crop)
    v2.RandomHorizontalFlip(p=0.5),              # mirror image: plausible for animals and vehicles
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])
test_tf = to_input                               # validation and test: never augmented
```

Trois règles :
- l'augmentation ne s'applique **qu'au train** ; la validation et le test voient les images telles quelles (sinon on mesure autre chose que ce que verra le modèle) ;
- elle se règle comme un hyperparamètre : trop faible, elle ne sert à rien ; trop forte, le modèle n'apprend plus assez vite (on entraîne alors plus longtemps) ;
- une transformation aléatoire se reproduit avec une graine : celle de `torch.manual_seed` et, avec plusieurs workers, celle de chaque worker.

> ⚠️ **Piège classique — les workers sous Windows et macOS** — Sur Colab (Linux), les workers naissent par copie du processus et `num_workers=2` marche directement. Sous Windows et macOS, ils repartent d'un interpréteur neuf et ne voient pas une classe définie dans une cellule de notebook (`Can't get attribute ... on <module '__main__'>`) : mets cette classe dans un fichier `.py` que le notebook importe, ou garde `num_workers=0`.

<details>
<summary>🕰️ Mise à jour (2026) — l'augmentation de données (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — l'augmentation de données** — **En 2018 :** un générateur Keras qui fabriquait des batches transformés, et le nombre d'exemples par epoch à lui dire. · **Aujourd'hui :** `torchvision.transforms.v2` dans le `Dataset` (ou les couches `RandomFlip`, `RandomRotation` de Keras 3) ; des politiques toutes faites (AutoAugment, RandAugment : deux réglages seulement, TrivialAugment) et des mélanges d'images (mixup, CutMix) qui mélangent aussi les labels. · **Faut-il quand même l'apprendre ?** Oui : c'est le premier régularisateur des modèles d'images, et la règle de plausibilité vaut pour toutes ces politiques. · *Sources :* [documentation de `transforms.v2`](https://docs.pytorch.org/vision/0.26/transforms.html), [Cubuk et coll., arXiv:1909.13719](https://arxiv.org/abs/1909.13719).

</details>

Le 🔮 24.22 te fait prédire l'effet de plusieurs transformations sur un modèle entraîné sans augmentation ; la manipulation qui le suit te laisse cocher des transformations et en tirer huit versions ; le 📦 24.23 entraîne un CNN avec et sans augmentation.

### 24.4.7 · Des données synthétiques

Pour expérimenter dans un cadre où l'on contrôle tout, rien ne vaut des **données synthétiques** (*synthetic data*), fabriquées par un programme (le ch. 15 a utilisé les lunes de scikit-learn) : par exemple cinq formes (un Z, un plus, trois barres, un U, un cercle) dessinées à la volée dans des images $64 \times 64$, en bougeant un peu leurs points à chaque dessin. Comme les exemples ne se répètent jamais, un modèle ne peut pas apprendre le train par cœur. En PyTorch, c'est le rôle d'un `IterableDataset`, dont la méthode `__iter__` est un générateur qui fabrique un exemple neuf à chaque `next` (📦 24.24, facultatif).

<details>
<summary>📚 Pour aller plus loin — un flux d'images en PyTorch (≈ 2 min)</summary>

```python
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

class ShapeStream(IterableDataset):
    """A stream of freshly drawn (image, label) pairs; one epoch = n_per_epoch samples."""

    def __init__(self, draw, n_per_epoch):
        self.draw, self.n_per_epoch = draw, n_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(torch.randint(2**31, ()).item())   # new draws every epoch and in every worker
        info = get_worker_info()                                        # None in the main process
        n = self.n_per_epoch if info is None else self.n_per_epoch // info.num_workers
        for _ in range(n):
            image, label = self.draw(rng)                               # a new random shape every time
            yield torch.from_numpy(image).unsqueeze(0), label

loader = DataLoader(ShapeStream(draw_shape, n_per_epoch=10_000), batch_size=64)
```

Il n'a pas de longueur : c'est toi qui décides combien d'exemples font une epoch. Deux pièges : un générateur qui repartirait de la même graine à chaque epoch redonnerait les mêmes images, et, avec `num_workers > 1`, chaque worker exécute `__iter__` de son côté (d'où le partage du travail par `get_worker_info`). La graine tirée de `torch` rend le flux reproductible avec `torch.manual_seed`, et différent d'une epoch et d'un worker à l'autre.

</details>

### 24.4.8 · Chercher les hyperparamètres d'un convnet ⏩

Un CNN profond sur un grand dataset peut demander des heures par entraînement : une grille complète avec validation croisée devient hors de portée. Les pratiques d'aujourd'hui pour un petit budget : chercher sur un sous-ensemble des données et peu d'epochs ; remplacer la validation croisée par un seul jeu de validation ; tirer au hasard plutôt qu'en grille, sur des échelles logarithmiques pour les learning rates ; éliminer tôt les candidats mauvais (successive halving, ou Hyperband) ; noter chaque essai dans le journal. Le 🧮 24.7 te fait chiffrer le budget d'une recherche, et le 💼 24.E1 l'organiser.

## 24.5 · Les RNN

Les données séquentielles ont un ordre : la consommation électrique heure par heure, les mots d'une phrase, les notes d'une mélodie. Les RNN (ch. 22) s'en servent pour prédire la suite. On commence par une série que l'on fabrique soi-même, pour pouvoir la tracer et la comprendre.

### 24.5.1 · Générer des séries

Une série d'exercice commode est une **somme de sinus** : chaque onde a une fréquence $f_k$, une amplitude $a_k$ et une phase $\varphi_k$, et le $n$-ième point, espacé du précédent d'un angle $\Delta\theta$, vaut

$$s(n) = \sum_k a_k \sin\big(f_k \cdot (\varphi_k + n \cdot \Delta\theta)\big).$$

Deux ondes donnent une série « calme », quatre une série « agitée » ; le test est un autre morceau de la même courbe, pris plus loin.

<details>
<summary>La somme de sinus en une ligne de NumPy</summary>

```python
def sum_of_sines(n_steps, d_theta, start, freqs, amps, phases):
    """s(n) = sum_k amps[k] * sin(freqs[k] * (phases[k] + n * d_theta)), for n = start .. start + n_steps - 1."""
    n = np.arange(start, start + n_steps)
    f, a, ph = (np.asarray(v, dtype=float) for v in (freqs, amps, phases))
    return (a * np.sin(f * (ph + (n * d_theta)[:, None]))).sum(axis=1)     # (n_steps, K), then sum over k
```

</details>

![Une somme de deux sinus : le train (200 points) puis, plus loin, le test ; en encart, une fenêtre de 5 points et la valeur qui la suit, la cible](figures/sinus.png)

*À regarder : l'encart. Une fenêtre de 5 points est un exemple, la valeur qui la suit est sa cible ; le test commence plus loin, sur la même courbe.*

### 24.5.2 · Préparer les données d'un RNN

Trois étapes, dans cet ordre :
1. **Mettre à l'échelle.** `MinMaxScaler` (ch. 12) attend une colonne par feature : une série `(T,)` devient une colonne `(T, 1)` par `reshape(-1, 1)`. Le scaler apprend le minimum et le maximum **sur le train seul**, puis transforme le train et le test (un test hors de l'intervalle du train sort de $[0, 1]$, et c'est normal).
2. **Découper en fenêtres.** Chaque fenêtre de $w$ valeurs consécutives est un exemple, et la valeur qui la suit est sa cible. Une série de $T$ points en donne $T - w$, ce que rend `make_windows` de ta librairie (ch. 22). Vérifie la forme de ce que tu obtiens : une boucle mal indentée qui rend une seule fenêtre ne se voit qu'ainsi.
3. **Donner la bonne forme.** Un `nn.LSTM(batch_first=True)` attend un tenseur $(N, T, D)$ : $N$ fenêtres, $T = w$ pas, $D = 1$ feature. `make_windows` rend déjà `X` de forme `(N, w, 1)` et `y` de forme `(N,)`.

<details>
<summary>Les trois étapes en code</summary>

```python
from mylearn.preprocessing import MinMaxScaler           # or sklearn.preprocessing.MinMaxScaler
from mylearn.sequences import make_windows

scaler = MinMaxScaler().fit(train_series.reshape(-1, 1))           # min and max of the train only
train_scaled = scaler.transform(train_series.reshape(-1, 1)).ravel()
test_scaled = scaler.transform(test_series.reshape(-1, 1)).ravel()
X_train, y_train = make_windows(train_scaled, window=w)            # (N, w, 1) and (N,)
X_test, y_test = make_windows(test_scaled, window=w)
```

</details>

### 24.5.3 · Construire, entraîner et analyser un RNN

Un prévisionniste minuscule suffit à tout voir : une couche LSTM à 3 valeurs d'état, puis une couche dense d'un neurone **sans activation** (une valeur ne doit pas être écrasée dans un intervalle), Adam sur l'erreur quadratique moyenne. La couche dense lit la sortie du dernier pas :

<details>
<summary>`TinyForecaster`, en code</summary>

```python
class TinyForecaster(nn.Module):
    """LSTM(1 -> hidden), then a linear read-out of the last time step: (N, w, 1) -> (N,)."""

    def __init__(self, hidden=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)             # no activation: a value, not a class

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)            # output: (N, w, hidden)
        return self.head(output[:, -1]).squeeze(-1)  # last step only
```

</details>

Des batches de 16 ou 32 et un learning rate un peu plus grand donnent un résultat comparable à des batches d'un exemple, bien plus vite. Pour juger, on revient aux unités d'origine par `scaler.inverse_transform`, sur les prédictions **et** sur les cibles (passe au scaler des colonnes `reshape(-1, 1)`, ramène tout de suite le résultat à `(N,)` par `.ravel()`), puis on calcule la RMSE (ch. 9) dans les unités de la série :

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat y_i)^2}.$$

Ce qu'on observe sur ces séries : une fenêtre de 3 points suit bien la courbe calme, en ratant un peu les sommets et les creux ; une fenêtre d'un seul point apprend surtout « la valeur suivante ressemble à celle-ci », et le test se dégrade ; 5 points ne font pas mieux que 3. Quand la série devient « toujours montante » (chaque descente retournée, d'où des sauts brusques), le réseau de 3 valeurs d'état rate les pics et les creux : il ne suffit plus. Retiens la démarche : comparer les **RMSE de test** de plusieurs fenêtres, pas l'allure des courbes, et toujours contre la **persistance** du ch. 22 (prédire la dernière valeur connue), pour savoir si le réseau apprend vraiment quelque chose. Le 📦 24.25 refait ce parcours avec ta boucle du ch. 23 (c'est la même `fit()`, avec une MSE à la place de la cross-entropy).

### 24.5.6 · Les RNN profonds ⏩

On rend un RNN **profond** en empilant des couches récurrentes : chaque couche reçoit la **suite des sorties** de la précédente, une par pas de temps (ch. 22). En PyTorch, deux écritures :

<details>
<summary>Les deux écritures en code (`num_layers`, ou une liste de couches)</summary>

```python
deep_same = nn.LSTM(input_size=1, hidden_size=16, num_layers=2, batch_first=True)   # same size per layer

class Stacked(nn.Module):                              # different sizes per layer, e.g. 9, 6, 3
    def __init__(self, sizes=(9, 6, 3)):
        super().__init__()
        ins = (1,) + tuple(sizes[:-1])
        self.layers = nn.ModuleList(nn.LSTM(i, h, batch_first=True) for i, h in zip(ins, sizes))
        self.head = nn.Linear(sizes[-1], 1)

    def forward(self, x):
        for lstm in self.layers:
            x, _ = lstm(x)                             # the whole sequence goes to the next layer
        return self.head(x[:, -1]).squeeze(-1)
```

</details>

Sur la série toujours montante, deux ou trois couches minuscules (3, puis 9, 6 et 3 valeurs d'état) n'apportent rien sans réglage : la loss reste au même niveau, et la prédiction du test n'est pas meilleure.

### 24.5.7 · La valeur de plus de données

Plutôt que de compliquer le réseau, donne-lui **plus de données**, ce que permet une série synthétique : 2 000 points au lieu de 200 (avec une fenêtre de 13), puis 20 000. La loss est divisée par 6, puis encore par 3, et les prédictions du test deviennent bonnes. Le prix est le temps : la durée d'une epoch est à peu près proportionnelle au nombre d'exemples ; mais ce coût est celui de l'entraînement, le modèle ne change pas de taille et prédit aussi vite. Le 🔬 24.26 démêle les trois leviers (fenêtre, profondeur, quantité de données) en mesurant la RMSE de test de chaque combinaison.

### 24.5.8 · Les séquences retournées ⏩

À chaque pas de temps, une couche récurrente reçoit les features de ce pas et produit une **sortie**, son état visible $h_t$, de $H$ valeurs. Pour prédire la valeur qui suit une fenêtre, seule la sortie du dernier pas compte ; pour nourrir une autre couche récurrente, il faut au contraire **toute la suite** des sorties. `nn.LSTM` rend toujours les deux, et l'état de mémoire en plus :

```python
lstm = nn.LSTM(input_size=D, hidden_size=H, num_layers=L, batch_first=True)
output, (h_n, c_n) = lstm(x)          # x: (N, T, D)
# output: (N, T, H)   the h_t of the LAST layer, at every time step
# h_n:    (L, N, H)   the h_T of EVERY layer, at the last time step only
# c_n:    (L, N, H)   the memory cell c_T of every layer
```

> ✋ **Arrête-toi — la forme de `h_n`** — `nn.LSTM(input_size=4, hidden_size=8, num_layers=3, batch_first=True)` reçoit `x` de forme `(16, 10, 4)`. Quelles formes ont `output` et `h_n` ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> `output` : `(16, 10, 8)` (la dernière couche, à chacun des 10 pas) ; `h_n` : `(3, 16, 8)` (le dernier pas de chacune des 3 couches ; `batch_first` ne change pas `h_n`).
>
> </details>

![Un LSTM de 2 couches déroulé sur 5 pas : à chaque pas, la sortie de la couche du haut entre dans output ; au dernier pas, h_n et c_n sortent, une ligne par couche ; puis, en bidirectionnel, un second sens lit de droite à gauche, chaque case d'output double de largeur et h_n a quatre lignes](figures/anim_sorties_lstm.gif)

*Suis la bande du haut : `output` se remplit d'une case par pas, toujours depuis la couche du haut ; `h_n` ne reçoit qu'à la fin, une ligne par couche ; en bidirectionnel, tout double. — [version fixe](figures/anim_sorties_lstm.png) · [pas à pas](figures/anim_sorties_lstm_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

Trois détails à connaître :
- pour une couche à un seul sens, `output[:, -1]` est égal à `h_n[-1]` : deux façons de lire la sortie du dernier pas de la dernière couche ;
- `batch_first=True` change la forme de l'entrée et d'`output`, **pas** celle de `h_n` et `c_n`, dont l'axe des exemples reste au milieu ;
- avec `bidirectional=True`, la dernière dimension d'`output` double ($2H$ : les deux sens, côte à côte) et `h_n` a $2L$ lignes (les deux sens de chaque couche).

<details>
<summary>La même chose en figure fixe, avec les noms des tenseurs</summary>

![Un LSTM de 2 couches déroulé sur T pas de temps : output rassemble les sorties de la couche du haut à chaque pas, h_n et c_n rassemblent les états du dernier pas de chaque couche](figures/sorties_lstm.png)

*À regarder : la colonne de droite. `output[:, −1]` et `h_n[−1]` désignent la même case.*

</details>

Le ✏️ 24.4 te fait lire ces formes sur un exemple chiffré, et le 📦 24.27 les vérifier sur les taches solaires.

### 24.5.9 · Les RNN « stateful »

Une couche récurrente repart d'un état nul pour chaque exemple. Avec l'**état porté** (*stateful*), l'état final de la ligne $i$ d'un mini-batch sert d'état initial à la ligne $i$ du mini-batch **suivant** : une très longue série, rangée en $B$ flux parallèles (un par ligne du batch, sans mélange), garde sa mémoire d'un morceau au suivant. En PyTorch, on garde le couple `(h, c)` rendu par un mini-batch et on le passe au suivant, en le **détachant** du graphe :

<details>
<summary>La boucle à état porté, en code</summary>

```python
state = None                                       # zero state at the start of each epoch
for xb, yb in stream_loader:                       # no shuffle: batch k+1 continues batch k, row by row
    if state is not None:
        state = tuple(s.detach() for s in state)   # keep the values, cut the graph (truncated BPTT)
    output, state = lstm(xb, state)
    loss = loss_fn(head(output), yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

</details>

Sans `detach()`, le deuxième `backward()` voudrait traverser le graphe du premier, déjà libéré : « Trying to backward through the graph a second time ». Détacher, c'est la **rétropropagation tronquée dans le temps** (*truncated BPTT*) : les valeurs de l'état passent d'un batch à l'autre, les gradients non. L'intérêt de l'état porté n'est pas la vitesse, mais une mémoire plus longue que la fenêtre.

### 24.5.10 · Une couche appliquée à chaque pas de temps ⏩

Pour prédire une valeur à **chaque** pas, et non une seule à la fin, on applique la **même** couche dense à la sortie de chaque pas. Aplatir la séquence mélangerait tous les pas dans une seule couche dense, qui aurait $T$ fois plus de poids et dépendrait de la position. En PyTorch, il n'y a rien à faire : `nn.Linear` agit sur la **dernière** dimension de son entrée, quelle que soit la forme du reste.

```python
per_step = nn.Linear(H, 5)
y = per_step(output)               # (N, T, H) -> (N, T, 5): one shared Linear at every time step
```

Ces trois idées (la séquence ou le dernier pas, l'état porté, une couche partagée par tous les pas) se retrouvent dans tous les modèles de séquences, Transformers compris ; leurs noms Keras (`return_sequences`, `stateful`, `TimeDistributed`) sont dans `annexes/keras_vers_pytorch.md`.

### 24.5.11 · Générer du texte

Le générateur de texte du ch. 22 (Sherlock Holmes) se reconstruit en PyTorch, au niveau du **caractère** (des fragments codés en one-hot, deux LSTM, une softmax sur le caractère suivant) ou du **mot** (les 8 000 mots les plus fréquents, les autres remplacés par un même mot inconnu).

Deux améliorations, que le 📦 24.30 met en œuvre :
- **Entraîner sur toutes les positions.** Plutôt qu'un seul caractère prédit par fragment (*many-to-one*), on prédit le suivant **à chaque pas** (*many-to-many*) : l'entrée est `ids[i : i+T]` et la cible la même séquence décalée d'un cran, `ids[i+1 : i+T+1]` (`make_sequence_pairs` de ta librairie) ; une passe donne $T$ termes de loss au lieu d'un.
- **Remplacer le one-hot par un embedding.** Avec 8 000 mots, un one-hot de 8 000 valeurs par mot gaspille mémoire et calcul ; `nn.Embedding` range un vecteur appris par mot, et le lit directement (encadré).

> 🧮 **Rappel maths — un embedding est une lecture de table** — Soit $V$ mots et une matrice $\mathbf{E}$ de forme $(V, d)$. Le vecteur one-hot $\mathbf o_j$ du mot numéro $j$ a un 1 en position $j$ et des 0 ailleurs ; le produit $\mathbf o_j^\top \mathbf{E}$ vaut $\sum_i o_{j,i} \cdot \mathbf E_{i,:} = \mathbf E_{j,:}$ : c'est la **ligne** $j$ de $\mathbf{E}$. `nn.Embedding(V, d)` fait exactement cela, sans construire le one-hot : il reçoit des indices entiers $(N, T)$ et rend des vecteurs $(N, T, d)$. Exemple : avec $V = 4$ et $d = 2$, si la ligne 2 de $\mathbf{E}$ vaut $(0{,}5 ;\ -1)$, l'indice 2 donne $(0{,}5 ;\ -1)$ ; le gradient ne touche que les lignes des mots présents dans le batch.

<details>
<summary>`WordLM` : embedding, LSTM, une `nn.Linear` à chaque pas</summary>

```python
class WordLM(nn.Module):
    """ids (N, T) -> logits (N, T, V): embedding, LSTM, one shared Linear at every step."""

    def __init__(self, vocab_size, emb_dim=64, hidden=256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, ids, state=None):
        output, state = self.lstm(self.emb(ids), state)
        return self.head(output), state              # cross-entropy on logits.reshape(-1, V)
```

</details>

Une loss moyenne de $L$ nats par token correspond à une **perplexité** $e^{L}$ (ch. 6) : le modèle hésite comme s'il choisissait au hasard parmi $e^{L}$ tokens. On ne compare des perplexités qu'à vocabulaire égal. La génération tire chaque token suivant dans la softmax des logits divisés par une **température** (🔁 R3), avec `sample_from_logits` de ta librairie.

<details>
<summary>🕰️ Mise à jour (2026) — le mot inconnu (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — le mot inconnu** — **En 2018 :** un vocabulaire des 8 000 mots les plus fréquents, et un même mot pour tous les autres. · **Aujourd'hui :** les modèles de langage découpent le texte en **sous-mots** (BPE, Sennrich et coll., 2016 ; WordPiece) : un mot rare devient une suite de morceaux connus, et il n'y a plus de mot inconnu ; le B2 y est consacré. · **Faut-il quand même l'apprendre ?** Oui : le compromis entre la taille du vocabulaire et la longueur des séquences est au cœur de toute tokenisation. · *Sources :* [Sennrich et coll., ACL 2016](https://aclanthology.org/P16-1162/), [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/index).

</details>

## 24.6 · L'API fonctionnelle ⏩

`nn.Sequential` empile des couches dont chacune reçoit la sortie de la précédente. Certains modèles ne sont pas des piles : le VAE du ch. 25 se sépare en deux branches qui lisent la même couche, puis les recombine. Keras a pour cela une seconde façon d'écrire un modèle, l'« API fonctionnelle » ; en PyTorch, il n'y a pas deux API : `nn.Module` est déjà « fonctionnel ». Les couches sont créées dans `__init__`, et `forward()` dit, en Python ordinaire, comment les données circulent :
- une couche appelée **deux fois** partage ses poids (ainsi, on **pré-entraîne** une partie seule avant de l'intégrer) ;
- une branche est une variable, une fusion une opération sur des tenseurs : `a + b` (l'addition), `torch.cat([a, b], dim=1)` (la concaténation des canaux) ;
- un modèle rangé comme attribut d'un autre s'utilise comme une couche ;
- **geler** une partie, c'est `module.requires_grad_(False)` : l'entraînement ne la modifie plus.

La correspondance ligne à ligne avec l'API fonctionnelle de Keras est dans `annexes/keras_vers_pytorch.md`.

> ⚠️ **Piège classique — geler une batchnorm** — `requires_grad_(False)` arrête les gradients, donc la mise à jour de $\gamma$ et $\beta$, mais pas celle des **statistiques glissantes**, qui changent à chaque passe avant en mode entraînement. Pour figer vraiment une partie qui contient de la batchnorm, il faut aussi la mettre en mode évaluation (`module.eval()`), et la remettre en évaluation après chaque `model.train()`. Et l'on ne passe à l'optimiseur que les paramètres qui apprennent : `[p for p in model.parameters() if p.requires_grad]`.

### 24.6.1 · Les couches d'entrée ⏩

Keras décrit l'entrée par une couche `Input(shape=...)`, qui ne calcule rien. En PyTorch, pas de couche d'entrée : le premier module reçoit le tenseur, et un appel sur un tenseur factice (`model(torch.zeros(1, 3, 32, 32)).shape`) vérifie les formes de bout en bout. Une couche branchée sur une forme qui ne lui convient pas (une convolution 2D sur un vecteur de 1 000 valeurs, par exemple) lève une erreur dès ce premier appel : il faut d'abord remodeler, et recalculer la taille d'entrée des couches qui suivent.

### 24.6.2 · Construire un modèle fonctionnel ⏩

Le **bloc résiduel** de He et coll. (2016) est l'architecture à branches la plus importante : deux convolutions calculent une correction $F(\mathbf{x})$, et l'on ajoute l'entrée telle quelle par un **raccourci**, un pont qui contourne les deux couches.

> ✋ **Arrête-toi — la dérivée du pont** — Dans un bloc $y = F(x) + x$, imagine des couches si mal réglées que $dF/dx \approx 0$. Que vaut $dy/dx$ ? Et pour un bloc ordinaire $y = F(x)$ ?
> Écris ta réponse avant de lire la suite.
>
> <details><summary>Réponse</summary>
>
> $dy/dx = dF/dx + 1 \approx 1$ : le gradient traverse le bloc intact par le pont. Pour un bloc ordinaire, $dy/dx = dF/dx \approx 0$ : le gradient s'arrête là.
>
> </details>

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x}, \qquad \frac{\partial \mathbf{y}}{\partial \mathbf{x}} = \frac{\partial F}{\partial \mathbf{x}} + \mathbf{I}.$$

Dans un réseau de vingt blocs, le gradient qui remonte de la sortie vers l'entrée est un produit de vingt facteurs. Sans raccourci, chaque facteur est souvent plus petit que 1 et le produit fond (le gradient qui s'évanouit du ch. 22) ; avec raccourcis, chaque facteur vaut $1 + \partial F / \partial x$ ; quand $\partial F / \partial x$ est petit, positif ou négatif (ici entre −0,1 et +0,08), le facteur reste proche de 1, un peu au-dessus ou un peu au-dessous, et le produit des vingt (0,76 dans l'animation) ne fond pas : le gradient arrive encore à l'entrée. C'est le même « chemin additif » que la mémoire $c_t$ du LSTM (ch. 22).

![Deux réseaux de vingt blocs ; le gradient remonte de la sortie vers l'entrée, une barre par bloc : sans raccourcis, il est multiplié à chaque bloc par un facteur plus petit que 1 et vaut 1,4 millième à l'entrée ; avec raccourcis, chaque facteur est proche de 1 et il vaut encore 0,76 à l'entrée](figures/anim_residuel.gif)

*Regarde la barre orange qui remonte vers l'entrée : en haut, elle fond bloc après bloc ; en bas, chaque pont ajoute 1 à la dérivée et elle reste visible jusqu'au bout. — [version fixe](figures/anim_residuel.png) · [pas à pas](figures/anim_residuel_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

```python
class ResidualBlock(nn.Module):
    """y = relu(F(x) + shortcut(x)); the shortcut is the identity, or a 1x1 conv when the shape changes."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:              # match the shapes before adding
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        return torch.relu(self.f(x) + self.shortcut(x))   # the branch and the shortcut are summed
```

![À gauche, un bloc ordinaire : deux convolutions l'une après l'autre ; à droite, un bloc résiduel : les mêmes convolutions calculent F(x), et un raccourci ajoute x à leur sortie avant la ReLU](figures/bloc_residuel.png)

*À regarder : le raccourci orange ne traverse aucune couche ; quand la forme change (stride 2, plus de canaux), il devient une convolution* $1 \times 1$ *pour que l'addition reste possible.*

Le raccourci permet d'entraîner des réseaux de dizaines, voire de centaines de couches. Le 📄 24.10 te fait lire ce que He et coll. ont observé sans raccourcis, le 📦 24.28 écrire des branches, une couche partagée, un bloc résiduel et un gel, et le défi 🏆 24.31 les assembler en un petit réseau frugal.

<details>
<summary>🕰️ Mise à jour (2026) — l'API fonctionnelle (≈ 1 min)</summary>

> 🕰️ **Mise à jour (2026) — l'API fonctionnelle** — **En 2018 :** `Input`, des couches appelées comme des fonctions, `Model(inputs, outputs)`, des couches de fusion. · **Aujourd'hui :** l'API fonctionnelle reste au cœur de Keras 3, à côté des sous-classes de `keras.Model` dont la méthode `call` ressemble au `forward()` de PyTorch. La structure à branches la plus utilisée est devenue la connexion résiduelle (He et coll., 2016), présente dans presque tous les réseaux profonds, Transformers compris. · **Faut-il quand même l'apprendre ?** Oui : écrire un graphe de couches qui n'est pas une pile est indispensable dès le ch. 25. · *Sources :* [guide de l'API fonctionnelle de Keras](https://keras.io/guides/functional_api/), [He et coll., arXiv:1512.03385](https://arxiv.org/abs/1512.03385).

</details>

## 24.7 · Précision mixte et compilation

Deux outils de PyTorch 2 accélèrent un entraînement sans changer le modèle. Ils ne font gagner que sur certains matériels : on les **mesure** avant de les adopter.

**La précision mixte** (*mixed precision*). Les calculs se font en 16 bits (`float16` ou `bfloat16`) là où c'est sans danger (les produits de matrices et les convolutions), et en 32 bits là où la précision compte (les sommes de la loss, les normalisations, les poids eux-mêmes). Sur un GPU récent, les *tensor cores* calculent en 16 bits plusieurs fois plus vite, et la mémoire des activations est divisée par deux. Le `float16` ne représente pas les nombres plus petits qu'environ $6 \times 10^{-8}$ : de petits gradients s'arrondissent à zéro, d'où une **mise à l'échelle de la loss** (multiplier la loss avant `backward()`, diviser les gradients avant le pas) que fait `torch.amp.GradScaler`. Le `bfloat16` a l'exposant du `float32` et n'en a pas besoin ; c'est celui qu'on utilise sur CPU.

<details>
<summary>La boucle en précision mixte, en code</summary>

```python
device_type = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device_type == "cuda" else torch.bfloat16
scaler = torch.amp.GradScaler(device_type, enabled=(dtype == torch.float16))
for xb, yb in loader:
    with torch.autocast(device_type=device_type, dtype=dtype):   # matmuls and convs in 16 bits
        loss = loss_fn(model(xb), yb)
    optimizer.zero_grad()
    scaler.scale(loss).backward()                                # loss scaling (identity if disabled)
    scaler.step(optimizer)
    scaler.update()
```

</details>

**La compilation.** `model = torch.compile(model)` fusionne les opérations successives la première fois que le modèle est appelé : cette première passe est **lente**, les suivantes plus rapides. Sur CPU, il faut un compilateur C++ (MSVC sous Windows).

**Mesurer honnêtement.** Chauffer d'abord (quelques pas non comptés, compilation comprise), mesurer plusieurs pas et garder la médiane, synchroniser le GPU avant de lire l'horloge (`torch.cuda.synchronize()`), et vérifier que la loss et l'accuracy ne se dégradent pas. Sur un petit CNN et un CPU, il n'est pas rare que la précision mixte ne gagne rien, voire ralentisse : c'est l'objet du 📦 24.29 (facultatif, à refaire sur un GPU).

<details>
<summary>📚 Pour aller plus loin — versions et sources de la précision mixte (≈ 1 min)</summary>

`torch.autocast` en `float16` sur GPU avec `torch.amp.GradScaler` (présent depuis PyTorch 2.3 ; l'ancien `torch.cuda.amp.GradScaler` est déprécié depuis la 2.4), en `bfloat16` sur CPU et sur les GPU récents ; `torch.compile` depuis PyTorch 2.0 (2023). Keras 3 a l'équivalent (`keras.mixed_precision`, `jit_compile`). C'est souvent un facteur 2 sur GPU pour deux lignes de code, et une source classique de résultats faux quand on oublie le `GradScaler` en `float16`. *Sources :* [documentation de `torch.amp`](https://docs.pytorch.org/docs/2.11/amp.html), [tutoriel de `torch.compile`](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html), [Micikevicius et coll., arXiv:1710.03740](https://arxiv.org/abs/1710.03740).

</details>

## Les pièges classiques ⚠️ (récapitulatif)

<details>
<summary>Le tableau des vingt et un pièges (≈ 4 min)</summary>

| Piège | Exemple | Ce qu'il faut faire |
|---|---|---|
| Changer deux choses à la fois | réduire le batch de 256 à 32 sans toucher au learning rate, puis conclure sur « la taille de batch » | un seul changement par run, ou un plan qui sépare les effets ; le noter dans le journal |
| Conclure sur une seule graine | 0,912 contre 0,907 avec une graine chacun | plusieurs graines, la moyenne et l'écart-type |
| Le dropout tiré « une fois par epoch » | un masque gardé pour tout un batch ou toute une epoch | `nn.Dropout` : un masque neuf à chaque passe avant ; `model.eval()` pour l'évaluation |
| Un estimateur qui calcule dans `__init__` | `self.model = make_mlp(hidden)` dans `__init__` | `__init__` range ses arguments ; `fit` construit un réseau neuf |
| Normaliser avant la validation croisée | `MinMaxScaler().fit(X)` sur tout le train, puis `cross_val_score` | le scaler dans un `Pipeline` |
| Une grille mal nommée | `"model__lr"` pour une étape nommée `"net"` | `étape__paramètre` avec le vrai nom (`pipe.get_params().keys()`) |
| Une grille qui explose | 5 hyperparamètres × 5 valeurs × 5 folds | compter avant de lancer ; hasard, sous-ensemble, zoom |
| `padding="same"` avec un stride de 2 | `nn.Conv2d(3, 16, 3, stride=2, padding="same")` lève une erreur | `padding=k // 2` |
| Oublier l'activation d'une convolution | `nn.Sequential(nn.Conv2d(...), nn.Conv2d(...))` : deux convolutions linéaires | un `nn.ReLU()` après chaque convolution (ou batchnorm puis ReLU) |
| `reshape` au lieu de `permute` pour des images NHWC | `x.reshape(N, 3, 32, 32)` sur des images `(N, 32, 32, 3)` | `x.permute(0, 3, 1, 2)` ; afficher une image pour vérifier |
| Augmenter la validation ou le test | la même `train_tf` pour tous les `Dataset` | une transformation aléatoire pour le train, une fixe pour le reste |
| Une augmentation implausible | un miroir sur des chiffres, une rotation de 180° sur des photos | des transformations qui gardent le label et le réalisme |
| Scaler appris sur toute la série | `MinMaxScaler().fit(series)` avant le découpage | `fit` sur le train seul, `transform` sur le reste |
| Comparer des RMSE dans l'échelle du scaler | une RMSE de 0,03 « excellente » sur des valeurs entre 0 et 1 | `inverse_transform`, puis RMSE dans les unités de la série ; comparer à la persistance |
| Lire `h_n` dans le mauvais sens | `h_n[0]` pour la sortie finale d'un LSTM à 2 couches | `h_n[-1]` (la dernière couche), ou `output[:, -1]` |
| Croire que `batch_first` change `h_n` | `h_n` lu comme `(N, L, H)` | `h_n` est toujours `(L, N, H)` (fois 2 en bidirectionnel) |
| Porter l'état sans `detach()` | « Trying to backward through the graph a second time » au 2ᵉ batch | `state = tuple(s.detach() for s in state)` |
| Geler une batchnorm avec `requires_grad_(False)` seulement | ses statistiques glissantes changent encore | `module.eval()` en plus, après chaque `model.train()` |
| Additionner deux branches de formes différentes | un raccourci $(N, 16, 32, 32)$ + une branche $(N, 32, 16, 16)$ | une convolution $1 \times 1$ de stride 2 sur le raccourci |
| Mesurer la première passe d'un `torch.compile` | « le modèle compilé est 50 fois plus lent » | chauffer, puis la médiane de plusieurs mesures |
| `float16` sans `GradScaler` | des gradients nuls, une loss qui ne baisse plus | `torch.amp.GradScaler`, ou `bfloat16` |

</details>

## Liens avec les autres chapitres 🔗

- **Ch. 2, 8, 9, 12, 15** : la variance d'une moyenne, la validation croisée et la fuite, la RMSE, `MinMaxScaler`, `Pipeline` et `GridSearchCV`.
- **Ch. 19 à 23** : Adam, dropout et batchnorm, la convolution et le stride (§21.4.2), le LSTM et le gradient qui s'évanouit, ta `fit()` et `reshape` contre `permute`.
- **Ch. 25, B2, B7** : les autoencodeurs à branches, la tokenisation en sous-mots, le suivi d'expériences.

## Guide de lecture et de travail

**Lecture.** Toute la fiche est lue par tous les parcours ; les sections marquées ⏩ sont celles qu'exercent les exercices du **parcours rapide** (il laisse de côté §24.1, §24.4.5, §24.4.7, §24.5 à §24.5.3, §24.5.7, §24.5.9 et §24.5.11). Réponds à chaque ✋ avant de déplier sa réponse, et recopie les extraits de code dans une cellule pour les essayer.

**Travail.** ✏️ 24.1 avant la partie B, ✏️ 24.2 et 24.3 avant la partie C, ✏️ 24.4 avant le 📦 24.27. Les questions « dans tes notes » vont dans ta copie `06_mes_reponses.md`.

## Pour aller plus loin

<details>
<summary>📚 Pour aller plus loin — lectures (≈ 1 min)</summary>

- La documentation de torchvision sur les transformations v2, avec ses exemples d'augmentation (y compris mixup et CutMix) : [docs.pytorch.org/vision/0.26/transforms.html](https://docs.pytorch.org/vision/0.26/transforms.html).
- J. Bergstra et Y. Bengio, « Random Search for Hyper-Parameter Optimization », *JMLR* 13, 2012, [jmlr.org/papers/v13/bergstra12a.html](https://jmlr.org/papers/v13/bergstra12a.html).
- K. He, X. Zhang, S. Ren et J. Sun, « Deep Residual Learning for Image Recognition », CVPR 2016, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385).
- Le « Deep Learning Tuning Playbook » de Google : régler les hyperparamètres d'un réseau, un objectif à la fois, [github.com/google-research/tuning_playbook](https://github.com/google-research/tuning_playbook).
- A. Karpathy, « A Recipe for Training Neural Networks », 2019, [karpathy.github.io/2019/04/25/recipe](https://karpathy.github.io/2019/04/25/recipe/).

</details>

<details>
<summary>📚 Pour aller plus loin — les adaptateurs scikit-learn et le reste de l'outillage (≈ 1 min)</summary>

**Les adaptateurs scikit-learn.** L'adaptateur de Keras 2 (`KerasClassifier(build_fn=...)`) a été déprécié en 2021 et retiré en 2023 ; la relève a été SciKeras, puis, depuis Keras 3.8 (2025), `keras.wrappers.SKLearnClassifier` (avec `model=`). Pour PyTorch, [skorch](https://skorch.readthedocs.io/) (`NeuralNetClassifier(module=...)`) fait d'un `nn.Module` un estimateur complet. Le workbook n'installe ni l'un ni l'autre. *Sources :* [adaptateurs de Keras](https://keras.io/api/utils/sklearn_wrappers/), [documentation de skorch](https://skorch.readthedocs.io/en/stable/).

**`return_sequences`, `stateful`, `TimeDistributed` aujourd'hui.** Ils existent toujours dans Keras 3, sauf `Model.reset_states()` (on appelle `reset_state()` sur chaque couche récurrente) ; `TimeDistributed(Dense)` reste inutile, et sert surtout à appliquer une convolution à chaque image d'une vidéo. *Sources :* [documentation de `torch.nn.LSTM`](https://docs.pytorch.org/docs/2.11/generated/torch.nn.LSTM.html), [couche LSTM de Keras](https://keras.io/api/layers/recurrent_layers/lstm/).

</details>

<details>
<summary>📖 Si tu lis Glassner — chapitre 24 (vol. 2, p. 1209-1379)</summary>

**Correspondance.** Les sections 24.1 à 24.6 de la fiche portent les numéros du livre, le plus long de l'ouvrage (171 pages, 83 listings Keras 2 de 2017, expériences sur MNIST) ; la fiche fait les expériences sur Fashion-MNIST et CIFAR-10, en PyTorch. Les §24.5.3 à §24.5.5 du livre (construire, analyser, la série « toujours montante ») sont réunis dans le §24.5.3 de la fiche ; la max-norm (§24.2.6) et le flux d'images synthétiques (§24.4.7) sont repliés ; la section 24.7 (précision mixte et compilation), les animations et le récapitulatif des pièges n'existent que dans la fiche. Repères : les 27 hyperparamètres (p. 1213), les tailles de batch (fig. 24.1 à 24.5, p. 1216), les quatre MLP (fig. 24.6 à 24.11), dropout et max-norm (fig. 24.12 à 24.15, listing 24.3), le coût de la validation croisée (p. 1231-1232), `KerasClassifier` (p. 1236), les grilles (fig. 24.16 à 24.19, listing 24.21), les cinq CNN pour MNIST (fig. 24.27 à 24.35), VGG simplifié (fig. 24.37), l'augmentation (fig. 24.42, listing 24.49), les formes synthétiques (fig. 24.43 à 24.45), les sommes de sinus (listings 24.50 à 24.66, fig. 24.58 à 24.70), les RNN profonds et plus de données (fig. 24.71 à 24.80, p. 1342), l'état porté (p. 1349-1350), `TimeDistributed` (fig. 24.88 et 24.89), Holmes au caractère et au mot, l'API fonctionnelle (fig. 24.93 à 24.99). Tout ce qui ne concerne que Keras 2 est dans `annexes/keras_vers_pytorch.md`.

**Ce que le livre fait autrement.** Ses résultats chiffrés, que la fiche résume sans les attribuer : un MLP de 784 neurones à ≈ 98 % sur MNIST ; des batches de 2 048 à 8 (les petits surapprennent davantage à learning rate fixe : d'où son choix des grands batches, et l'encadré 🕰️ du §24.2.2) ; 64 neurones, puis 32 + 32 (97,5 % puis 97 %) ; dropout et max-norm (≈ 95 % en validation, au-dessus du train) ; une validation croisée à 10 folds (0,955) ; la meilleure grille autour de 2 couches de 280 neurones ; cinq CNN (0,9862, 0,9879, 0,9939 avec pooling en 147 s par epoch, 0,9912 avec stride en 36 s, 0,9911 avec batchnorm en 45 s) ; VGG simplifié (99,0 % en 339 s par epoch, 98,7 % en 186 s avec stride) ; un LSTM de 3 valeurs d'état, batches d'un exemple, fenêtres de 1, 3 et 5 ; loss de 0,025 à 0,004 puis 0,0015 avec 2 000 et 20 000 points ; Holmes au caractère (loss de 2,6 à 1,1 en 100 epochs, plus de 20 minutes par epoch) et au mot (de 6,8 à 5,3 en 10 epochs, mot inconnu « GLORP »).

**Le livre, corrigé.** Les encadrés de la fiche d'origine, résumés ; le texte complet est dans `annexes/errata_livre.md#ch24`.

> ⚠️ **Le livre, corrigé — quand le masque change-t-il ?** — p. 1224-1225 : ni « avant chaque epoch », ni « après chaque batch » : un masque neuf à chaque passe avant (piège du §24.2.6).

> ⚠️ **Le livre, corrigé — ce que recommandent les auteurs du dropout** — p. 1225 : Srivastava et coll. conseillent de **garder** 0,5 à 0,8 des valeurs ; leur learning rate 10 à 100 fois plus grand vaut pour SGD avec momentum, pas pour Adam (fig. 24.14 et 24.15 ; piège du §24.2.6).

> ⚠️ **Le livre, corrigé — l'ordre d'une grille et le nom des étapes** — p. 1252 : `ParameterGrid` trie les clés (d'où l'ordre de la liste 24.21) ; les listings mélangent `model__`, `model_step__` et `kerasclassifier__` ; Keras ne « repose » pas sur scikit-learn (p. 1232).

> ⚠️ **Le livre, corrigé — ce que fait la batchnorm** — p. 1262 : elle normalise les activations, pas les poids, puis applique $\gamma$ et $\beta$ ; elle accélère avant de régulariser (piège du §24.4.1).

> ⚠️ **Le livre, corrigé — `channels_last` ou `channels_first` ?** — p. 1264-1266 et 1276 : le code est en `channels_last`, les légendes décrivent `channels_first` ; PyTorch attend $(N, C, H, W)$ (§24.4.2).

> ⚠️ **Le livre, corrigé — combien de valeurs arrivent aux couches denses ?** — p. 1282 : pas $7 \times 7 = 49$ (✏️ 24.2).

> ⚠️ **Le livre, corrigé — un `return` dans la boucle** — p. 1311 : tel qu'imprimé, le listing 24.55 rend une seule fenêtre, et sa légende annonce $w - 1$ valeurs par fenêtre au lieu de $w$ (§24.5.2).

> ⚠️ **Le livre, corrigé — la durée annoncée** — p. 1342 : 5 secondes par epoch et « un peu plus de 28 heures » pour 100 epochs ne collent pas (✏️ 24.5).

> ⚠️ **Le livre, corrigé — ce qu'est l'état porté** — p. 1349-1350 : un RNN sans état ne transmet rien d'un exemple à l'autre ; l'état porté relie la ligne $i$ d'un batch à la ligne $i$ du suivant, et sert la mémoire, pas la vitesse (§24.5.9).

> ⚠️ **Le livre, corrigé — une convolution après une couche dense** — listing 24.83 : une `Conv2D` branchée sur un vecteur de 1 000 valeurs ne se construit pas (§24.6.1).

Les autres remarques de la fiche d'origine : `samples_per_epoch` (nom de Keras 1) et `seed=42` passé à `fit_generator` dans le listing 24.49 ; la documentation de `Dense` de 2017 annonçait un aplatissement que Keras ne faisait pas, si bien que `TimeDistributed(Dense)` ne changeait rien ; l'argument `shape` d'`Input`, que le livre aurait voulu nommer `input_shape`.

**Coquilles et renvois.** Voir `annexes/errata_livre.md#ch24`.

</details>
