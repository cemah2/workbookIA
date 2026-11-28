# De Keras 2 à PyTorch (et à Keras 3)

*Une table de correspondance pour qui lit du code Keras 2 (2017-2019) : dans les livres et tutoriels de ces années-là, dans de vieux dépôts, dans un projet à reprendre. Les fiches des ch. 23 et 24 enseignent la notion et sa version PyTorch ; tout ce qui n'existe que parce que Keras 2 l'écrivait ainsi est ici.*

**Mode d'emploi.** Cherche l'appel Keras 2 dans la première colonne (Ctrl + F) ; la deuxième donne l'équivalent PyTorch du workbook, la troisième ce qu'il est devenu dans Keras 3 (multi-backend : JAX, TensorFlow ou PyTorch, depuis novembre 2023), la dernière la section de fiche qui enseigne la notion. Les versions citées sont celles du workbook (PyTorch 2.11, torchvision 0.26, BIBLE §21).

**Ce qui ne change pas.** La démarche : regarder les données, tout préparer au même endroit, valider sur une partie du train, lire l'historique, sauvegarder le prétraitement avec le modèle. **Ce qui change de fond en comble.** En Keras, `fit()` fait tout ; en PyTorch, tu écris la boucle (§23.7), et chaque « callback » devient trois lignes à la fin de l'epoch (§23.10).

## 1. La bibliothèque et ses réglages

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `~/.keras/keras.json`, `"backend"` : Theano, TensorFlow ou CNTK | rien à choisir : PyTorch calcule lui-même | `keras.json` ou la variable `KERAS_BACKEND` : `"jax"`, `"tensorflow"` ou `"torch"` | §23.3.3 |
| `"floatx": "float32"` | `float32` par défaut ; `torch.set_default_dtype` existe mais sert rarement | même réglage | §23.3.2 |
| `"epsilon": 1e-07` | un argument de chaque fonction qui en a besoin (`eps` d'Adam, de la batchnorm) | même réglage | §23.3.3 |
| `"image_data_format": "channels_last"` | toujours `channels_first`, $(N, C, H, W)$ ; `permute` pour convertir | même réglage, `channels_last` par défaut | §23.3.4, §23.5.1 |
| `import keras` (Keras 2 autonome) ou `tf.keras` | `import torch`, `torch.nn`, `torch.optim`, `torch.utils.data` | `import keras` (Keras 3) ; `tf.keras` désigne Keras 3 depuis TensorFlow 2.16 | §23.3.1 |

## 2. Les données

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `keras.datasets.mnist.load_data()` (deux paires de tableaux) | `torchvision.datasets.MNIST` / `FashionMNIST` (un `Dataset`), ou `wb.datasets.load_fashion_mnist` | `keras.datasets` | §23.5.2 |
| `keras.datasets` pour Iris : n'a jamais existé | `sklearn.datasets.load_iris` | idem | §23.4.1 |
| `X.astype(K.floatx())` | `X.astype(np.float32)`, `x.float()` | `keras.ops.cast` | §23.5.5 |
| `keras.utils.to_categorical(y, num_classes)` | inutile pour entraîner : `nn.CrossEntropyLoss` prend des indices ; `F.one_hot(y, num_classes=10)` sinon | `keras.utils.to_categorical` | §23.5.7 |
| `ImageDataGenerator(...)` et `fit_generator(gen, samples_per_epoch=…)` (Keras 1 : `samples_per_epoch` ; Keras 2 : `steps_per_epoch`) | `torchvision.transforms.v2` dans un `Dataset`, un `DataLoader` ; une epoch = `len(loader)` mini-batches | couches de prétraitement (`keras.layers.RandomFlip`, `RandomRotation`…), `keras.utils.image_dataset_from_directory` ; `fit` accepte générateurs et datasets | ch. 24, §24.4.6 |
| `train_test_split` sans validation, et `validation_data=(X_test, y_test)` | une validation prise dans le train, stratifiée ; le test une seule fois | `validation_split=` ou `validation_data=` (même règle : pas le test) | §23.5.4, §23.8.1 |

## 3. Le modèle

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `Sequential()` puis `model.add(...)` | `nn.Sequential(...)`, ou une classe `nn.Module` | `keras.Sequential([...])` | §23.6.2 |
| `Dense(784, input_shape=[784])` (seule la première couche donne sa taille d'entrée) | `nn.Linear(784, 784)` (chaque couche donne sa taille d'entrée), ou `nn.LazyLinear(784)` | `keras.Input(shape=(784,))`, puis `keras.layers.Dense(784)` | §23.6.2 |
| `Dense(10, activation="softmax")` | `nn.Linear(n, 10)` qui rend des **logits** ; l'activation est une couche (`nn.ReLU()`) | `Dense(10)` et une loss `from_logits=True` | §23.6.3 |
| `Flatten()` ou `reshape` des données dans le prétraitement | `nn.Flatten()` en tête du modèle (une vue) | `keras.layers.Flatten()` | §23.6.1 |
| `model.summary()` (formes de sortie, `None` pour la taille du mini-batch, paramètres) | `print(model)` et `sum(p.numel() for p in model.parameters())` ; `torchinfo.summary` pour le tableau | `model.summary()` | §23.6.2 |
| `LSTM(..., return_sequences=True)` | `nn.LSTM` rend toujours `output` (tous les pas) **et** `h_n` (le dernier) : on prend celui qu'il faut | même argument | ch. 24, §24.5.8 |
| `LSTM(..., stateful=True)` (l'état passe d'un mini-batch au suivant) | rendre `h_n` à l'appel suivant soi-même, après `h_n.detach()` | même argument | ch. 24, §24.5.9 |
| `TimeDistributed(Dense(...))` | inutile : `nn.Linear` s'applique au dernier axe d'un tenseur `(N, T, D)` | existe encore ; `Dense` s'applique aussi au dernier axe | ch. 24, §24.5.10 |
| `keras.applications.VGG16(weights="imagenet")` | `torchvision.models.vgg16(weights=VGG16_Weights.DEFAULT)` et `weights.transforms()` | `keras.applications` | §23.9.4 |

## 4. Compiler, entraîner, prédire

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `model.compile(loss=..., optimizer=..., metrics=["accuracy"])` | deux objets : `loss_fn = nn.CrossEntropyLoss()`, `optimizer = torch.optim.Adam(model.parameters())` ; l'accuracy dans la boucle | `model.compile(...)` | §23.6.3 |
| `loss="categorical_crossentropy"` (probabilités contre one-hot) | `nn.CrossEntropyLoss()` (logits contre indices de classe) | `SparseCategoricalCrossentropy(from_logits=True)` | §23.6.3 |
| des losses sans réglage ; `fit(class_weight=...)` | `nn.CrossEntropyLoss(weight=..., label_smoothing=...)` | losses réglables, `class_weight` | §23.6.3 |
| `Adam(lr=0.001)` | `torch.optim.Adam(params, lr=1e-3)` | `Adam(learning_rate=0.001)` (`lr` retiré) | §23.6.3 |
| `model.fit(X, y, batch_size=32, epochs=..., verbose=..., validation_data=...)` | ta boucle : `train_one_epoch` + `evaluate`, réunies dans ta `fit()` (📦 23.18) ; `DataLoader(batch_size=...)` | `model.fit(...)` ; `torch.compile` n'a rien à voir avec `compile()` | §23.7 |
| l'objet `History` (`history.history["val_loss"]`) | le dictionnaire de listes que rend ta `fit()` | `History` | §23.7, §23.8.3 |
| `model.predict_classes(x)`, `model.predict_proba(x)` (retirés en TensorFlow 2.6, 2021) | `model.eval()`, `torch.inference_mode()`, `logits.softmax(dim=1)`, `argmax(dim=1)` | `np.argmax(model.predict(x), axis=-1)` | §23.8.2 |
| `keras.wrappers.scikit_learn.KerasClassifier` (un réseau habillé en estimateur scikit-learn) | ta propre classe `fit` / `predict` / `score`, ou le paquet skorch | le paquet SciKeras (`scikeras.wrappers.KerasClassifier`) | ch. 24, §24.3.1 |

## 5. Sauvegarder

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `model.save("m.h5")` (architecture, poids, optimiseur, en HDF5) | un checkpoint : dictionnaire de `state_dict`, epoch et générateurs, `torch.save(checkpoint, "checkpoint.pt")` | `model.save("m.keras")` (le `.h5` est lu, plus conseillé) | §23.9.1 |
| `model.save_weights("w.h5")` | `torch.save(model.state_dict(), "w.pt")`, rechargé par `torch.load(..., weights_only=True)` | `model.save_weights("w.weights.h5")` | §23.9.2 |
| `model.to_json()`, `model.to_yaml()` (l'architecture seule) | l'architecture est du code : on sauve les arguments de `make_mlp` en JSON | `to_json()` ; `to_yaml()` retiré (TensorFlow 2.6 : il pouvait exécuter du code) | §23.9.3 |
| aucun moyen standard de sauver le prétraitement | un JSON à côté des poids, un module de normalisation dans le modèle, une fiche modèle | couches de prétraitement dans le modèle | §23.9.5 |

## 6. Les callbacks

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `ModelCheckpoint("weights-{epoch:02d}-{val_loss:.3f}.h5", period=…, save_best_only=True, monitor="val_loss")` | trois lignes en fin d'epoch : si `val_loss` < meilleure, `torch.save(model.state_dict(), ...)` | `ModelCheckpoint(..., save_freq=…)` (`period` renommé) | §23.10.1 |
| `LearningRateScheduler(schedule)` : `schedule(epoch)` rend le learning rate, appelé au **début** de chaque epoch (comptée à partir de 0) | `LambdaLR(optimizer, lambda e: ...)` : la fonction rend un **facteur** du learning rate de départ ; `scheduler.step()` après chaque epoch | `LearningRateScheduler(schedule)` ; `schedule(epoch, lr)` | §23.10.2 |
| `ReduceLROnPlateau` | `torch.optim.lr_scheduler.ReduceLROnPlateau`, dont `step` reçoit la mesure | idem | §23.10.2 |
| `EarlyStopping(monitor="val_loss", patience=…, min_delta=…)`, qui garde les poids de la **dernière** epoch (en 2.0, une epoch de trop) | ton `mylearn.nn.regularization.EarlyStopping` + le meilleur checkpoint rechargé à la fin | `EarlyStopping(..., restore_best_weights=True, start_from_epoch=…)` | §23.10.3 |
| les callbacks tout faits de `fit()` | quelques lignes dans ta boucle, ou les callbacks de Lightning | `keras.callbacks` | §23.10 |

## 7. Les couches d'images et l'API fonctionnelle (ch. 24)

| Keras 2 | PyTorch | Keras 3 | Fiche |
|---|---|---|---|
| `Conv2D(16, (5, 5), activation="relu", input_shape=(28, 28, 1))` (le nombre de canaux d'entrée est deviné, une activation en option) | `nn.Conv2d(1, 16, 5)` puis `nn.ReLU()` : les deux nombres de canaux, pas d'activation ; `nn.LazyConv2d(16, 5)` devine le premier | `keras.layers.Conv2D(16, 5, activation="relu")` | §24.4.3 |
| `padding="same"` avec `strides=2` | `padding="same"` refusé avec un stride de 2 : `padding=k // 2` | même argument | §24.4.3 |
| `Flatten()` | `nn.Flatten()` (garde l'axe 0 des exemples) | `Flatten()` | §24.4.1 |
| `MaxPooling2D(2)`, `AveragePooling2D(2)` | `nn.MaxPool2d(2)`, `nn.AvgPool2d(2)` ; `nn.AdaptiveAvgPool2d(1)` pour la moyenne sur toute l'image | mêmes couches ; `GlobalAveragePooling2D` | §24.4.1 |
| `Cropping2D(cropping=1)` | une tranche, `x[..., 1:-1, 1:-1]`, ou `v2.CenterCrop` sur les données | même couche | §24.4.1 |
| `UpSampling2D(size=2)` | `nn.Upsample(scale_factor=2, mode="nearest")` | même couche | §24.4.1 |
| `ZeroPadding2D(padding=1)` | `nn.ZeroPad2d(1)`, ou l'argument `padding` de `nn.Conv2d` | même couche | §24.4.1 |
| `BatchNormalization()` | `nn.BatchNorm2d(C)` (le nombre de canaux) | même couche | §24.4.1 |
| `GaussianNoise(0.1)` (à l'entraînement seulement) | pas de module : `x + 0.1 * torch.randn_like(x)` si `self.training` | même couche | §24.4.1 |
| `Dropout(0.2)` ; `SpatialDropout2D` | `nn.Dropout(0.2)` ; `nn.Dropout2d(p)` éteint des canaux entiers | mêmes couches | §24.2.6, §24.4.1 |
| `kernel_constraint=maxnorm(3)` | après `optimizer.step()`, sous `torch.no_grad()` : `torch.renorm(w, p=2, dim=0, maxnorm=3)` | `keras.constraints.MaxNorm` | §24.2.6 (replié) |
| `Input(shape=(784,))` (API fonctionnelle) | rien : la forme se lit à l'appel ; `model(torch.zeros(1, 784))` vérifie les formes | `keras.Input(shape=(784,))` | §24.6.1 |
| `h = dense_1(inp)` ; deux couches lisent la même sortie | `h = self.dense_1(x)` dans `forward()` ; deux variables calculées à partir du même tenseur | idem | §24.6 |
| `Add()([a, b])`, `Concatenate()([a, b])` | `a + b`, `torch.cat([a, b], dim=1)` | mêmes couches | §24.6 |
| `Model(inp, out)` ; un modèle utilisé comme une couche | la classe `nn.Module` elle-même ; un module rangé comme attribut d'un autre | `keras.Model(inputs, outputs)`, ou une sous-classe avec `call` | §24.6 |
| `layer.trainable = False` | `layer.requires_grad_(False)`, et `layer.eval()` s'il contient une batchnorm ou du dropout | `layer.trainable = False` | §24.6 |

## Pour aller plus loin

- [Le guide de migration vers Keras 3](https://keras.io/guides/migrating_to_keras_3/) et [l'API des callbacks de Keras](https://keras.io/api/callbacks/).
- [Les tutoriels « Learn the Basics » de PyTorch](https://pytorch.org/tutorials/beginner/basics/intro.html) : les mêmes étapes que le ch. 23, côté PyTorch.
- Les fiches : `chapitres/ch23_pytorch_1/01_fiche.md` (préparer, entraîner, sauvegarder, surveiller) et `chapitres/ch24_pytorch_2/01_fiche.md` (CNN, RNN, augmentation, recherche d'hyperparamètres).
