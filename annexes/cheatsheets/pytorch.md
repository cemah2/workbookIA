# Cheatsheet PyTorch

> Aide-mémoire rempli au fil des chapitres (5 et 10 à 29). Une ligne = une commande utile + ce qu'elle fait.

## Tenseurs et device

| Code | Effet |
|---|---|
| `x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])` | un tenseur ; les réels sont en `torch.float32` par défaut (NumPy : `float64`) ; `torch.tensor([1, 2])` est en `int64` (ch. 20) |
| `x.shape`, `x.ndim`, `x.numel()`, `x.dtype`, `x.device` | forme (`torch.Size`), nombre de dimensions, nombre d'éléments, type, appareil (ch. 20) |
| `torch.zeros(2, 3)`, `torch.ones_like(x)`, `torch.randn(64, 20)`, `torch.arange(10)` | les créations courantes, comme en NumPy (ch. 20) |
| `t = torch.from_numpy(a)` ; `t.numpy()` | conversion **sans copie** : les deux partagent la mémoire, et le `float64` de NumPy est gardé ; `.numpy()` seulement sur CPU et sans gradient (ch. 20) |
| `x.float()`, `x.double()`, `x.long()`, `x.to(torch.float32)` | changer de dtype ; les labels de `CrossEntropyLoss` sont en `int64` (`long`) (ch. 20) |
| `device = "cuda" if torch.cuda.is_available() else "cpu"` ; `x.to(device)`, `model.to(device)` | choisir l'appareil et y envoyer données et modèle ; tous les tenseurs d'un calcul doivent être sur le même (ch. 20) |
| `x.sum(dim=0)`, `x.mean(dim=1, keepdim=True)` | réductions : les paramètres s'appellent `dim` et `keepdim` (PyTorch accepte aussi `axis` et `keepdims`, les noms de NumPy, mais écris `dim` et `keepdim`, comme la documentation) (ch. 20) |
| `x.reshape(32, -1)`, `x.view(32, -1)`, `x.flatten(start_dim=1)` | remodeler ; `view` ne copie jamais (et échoue si la mémoire ne s'y prête pas), `reshape` copie si besoin (ch. 20) |
| `x.unsqueeze(0)`, `x.squeeze()`, `x.permute(0, 2, 3, 1)` | ajouter ou retirer une dimension de taille 1, réordonner les axes (NCHW → NHWC) (ch. 20) |
| `torch.var(x, dim=0)` contre `torch.var(x, dim=0, correction=0)` | variance non biaisée par défaut ($n - 1$), biaisée avec `correction=0` (`np.var` : biaisée par défaut) (ch. 20) |
| `torch.manual_seed(42)` ; `torch.Generator().manual_seed(0)` | fixer le générateur global, ou créer un générateur à part (pour un `DataLoader`) (ch. 20) |

## Autograd

| Code | Effet |
|---|---|
| `p = torch.tensor([0.5, -1.0], dtype=torch.float64, requires_grad=True)` | un tenseur dont PyTorch enregistre les opérations (en `float64` pour comparer à un gradient numérique) (ch. 5) |
| `loss = f(p)` puis `loss.backward()` | applique la règle de la chaîne de `loss` vers `p` ; `loss` doit être un scalaire (ch. 5) |
| `p.grad`, `p.grad.numpy()` | le gradient de `loss` par rapport à `p`, en tenseur ou en tableau NumPy (ch. 5) |
| `(g,) = torch.autograd.grad(loss, p)` | le même gradient, renvoyé sans toucher à `p.grad` (ch. 5) |
| `torch.autograd.gradcheck(f, (p,))` | compare le gradient automatique à des différences finies (entrées en `float64`) (ch. 5) |
| `torch.relu(x)`, `torch.clamp(x, min=0)`, `torch.maximum(x, y)` | même fonction pour ReLU, mais pente en 0 différente : 0, 1 et 0,5 (ch. 5) |
| `torch.optim.SGD([p], lr=0.1, maximize=False)` | descente de gradient : `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()` (ch. 5, détails au ch. 19) |
| `p.grad.zero_()` ou `optimizer.zero_grad()` | remettre les gradients à zéro : sans cela, deux `backward()` successifs **ajoutent** leurs gradients (ch. 18) |
| `z.backward(dout)` | rétropropager un gradient amont `dout` (de la forme de `z`) à partir d'un résultat non scalaire, comme `mlp_backward(dout, ...)` (ch. 18) |
| `torch.nn.functional.cross_entropy(logits, labels)`, `binary_cross_entropy_with_logits(z, y)` | les losses calculées sur les logits, moyennées (`reduction="mean"`) ; `labels` en `torch.long` ou des probabilités (ch. 18) |
| `torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-5, rtol=1e-3)` | vérifier une opération maison ; ses tolérances par défaut sont faites pour le `float64` (ch. 18) |

## Définir un modèle (nn.Module)

| Code | Effet |
|---|---|
| `layer = torch.nn.Linear(n_in, n_out)` | une couche dense : `layer.weight` de forme `(n_out, n_in)`, une ligne par neurone, `layer.bias` de forme `(n_out,)` ; `layer(x)` calcule `x @ weight.T + bias` (ch. 10) |
| `with torch.no_grad(): layer.weight.copy_(torch.tensor(W.T))` | charger des poids rangés à la façon de mylearn (`W` de forme `(n_in, n_out)`) : transposer ; une matrice carrée non transposée passe sans erreur (10.15) |
| `torch.nn.functional.linear(x, w[None, :], b)` | la somme pondérée d'un seul neurone pour un batch : `x @ w + b` (ch. 10) |
| `torch.nn.ReLU()`, `nn.GELU()`, `nn.SiLU()`, `nn.Sigmoid()`, `nn.Tanh()` | les fonctions d'activation courantes ; `nn.Threshold(t, v)` n'est **pas** le seuil du perceptron : il garde $x$ si $x > t$, et met `v` ailleurs (ch. 10, détails au ch. 17) |
| `torch.nn.Sequential(nn.Linear(784, 128), nn.Tanh(), nn.Linear(128, 10)).double()` | un MLP ; `model[::2]` donne ses couches `Linear` ; `.double()` passe en `float64` pour comparer à NumPy (ch. 16) |
| `sum(p.numel() for p in model.parameters())` | le nombre de paramètres d'un modèle (ch. 16) |
| `torch.nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")`, `xavier_uniform_(layer.weight)`, `zeros_(layer.bias)` | les initialisations de He et de Glorot ; le défaut de `nn.Linear` est $\mathcal{U}(\pm 1/\sqrt{n_{in}})$, pas He (ch. 16) |
| `torch.cuda.synchronize()` | attendre la fin des calculs GPU (lancés de façon asynchrone) avant de lire l'heure (ch. 16) |
| `torch.nn.functional.relu`, `leaky_relu(x, negative_slope=0.01)`, `elu(x, alpha=1.0)`, `silu`, `gelu(x, approximate="none")` | les activations de mylearn, mêmes paramètres par défaut ; `approximate="tanh"` pour la variante rapide de GELU (ch. 17) |
| `torch.nn.functional.softplus(x, beta=1.0, threshold=20.0)` | softplus, linéaire dès que `beta * x > threshold` (ch. 17) |
| `torch.softmax(z, dim=-1)`, `torch.log_softmax(z, dim=-1)` | softmax et log-softmax stables ; `nn.CrossEntropyLoss` attend les **logits**, pas les probabilités (ch. 17) |
| `torch.func.jacrev(lambda t: torch.softmax(t, dim=-1))(z)`, `torch.autograd.functional.jacobian(f, z)` | une Jacobienne calculée par autograd, pour vérifier `softmax_derivative` (ch. 17) |

## Couches et modes (ch. 20)

| Code | Effet |
|---|---|
| `nn.Dropout(p=0.5)` | dropout inversé : un nouveau masque à chaque passe avant, facteur $1/(1-p)$ ; l'identité après `model.eval()` |
| `nn.BatchNorm1d(64)`, `nn.BatchNorm2d(C)` | batchnorm par feature (ou par canal) ; $\gamma$, $\beta$ appris ; `running_mean`, `running_var` en buffers ; `momentum=0.1` (convention inverse de Keras), `eps=1e-5` |
| `nn.LayerNorm(D)`, `nn.RMSNorm(D)` | normalisation sur les features de chaque exemple : même calcul en entraînement et en évaluation |
| `nn.Flatten()` | met à plat tout sauf la dimension des exemples (`start_dim=1`) ; `torch.flatten(x)` met **tout** à plat |
| `nn.Conv2d(C_in, C_out, kernel_size=3, padding=1)`, `nn.MaxPool2d(2)`, `nn.AvgPool2d(2)` | convolution ($(k^2 C_{in} + 1) \cdot C_{out}$ paramètres) et pooling (aucun) ; détails au ch. 21 |
| `nn.ZeroPad2d(1)`, `nn.Upsample(scale_factor=2)`, `nn.Unflatten(1, (C, H, W))` | couches utilitaires sans paramètres ; `Upsample` répète les valeurs par défaut (`mode="nearest"`) |
| `x + sigma * torch.randn_like(x) if self.training else x` | une couche de bruit à écrire soi-même dans `forward` (aucune couche toute faite) |
| `model.train()`, `model.eval()`, `model.training` | changer de mode (dropout, batchnorm) ; `eval()` ne coupe pas l'autograd |
| `with torch.no_grad():` ; `torch.inference_mode()` | ne pas enregistrer le graphe : pour mesurer ou prédire |
| `print(model)` ; `model.named_parameters()`, `model.buffers()` | afficher les couches ; parcourir paramètres (avec leur nom) et buffers (statistiques glissantes) |

## Convolutions (ch. 21)

| Code | Effet |
|---|---|
| `nn.Conv2d(C_in, C_out, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True)` | corrélation croisée sur `(N, C, H, W)` ; poids `(C_out, C_in/groups, k, k)` ; `padding="same"` seulement avec `stride=1` ; sortie $\lfloor (H + 2p - d(k-1) - 1)/s \rfloor + 1$ |
| `nn.Conv2d(C, C, 3, padding=1, groups=C)` puis `nn.Conv2d(C, C_out, 1)` | convolution séparable : par canal, puis 1 × 1 (MobileNet) |
| `nn.Conv1d(C_in, C_out, k)` | convolution 1D sur `(N, C, L)` (séquences, signaux) |
| `nn.MaxPool2d(2)`, `nn.AvgPool2d(3, stride=2, padding=1)` | `stride` vaut `kernel_size` par défaut ; padding au plus `kernel_size // 2` ; aucun paramètre |
| `nn.AdaptiveAvgPool2d(1)` | pooling moyen global : `(N, C, H, W)` → `(N, C, 1, 1)`, quelle que soit la taille de l'image |
| `nn.ConvTranspose2d(C_in, C_out, kernel_size=4, stride=2, padding=1)` | convolution transposée, poids `(C_in, C_out, k, k)` ; sortie $(H - 1)s - 2p + k$ (ici, le côté doublé) ; `output_padding` pour lever l'ambiguïté |
| `F.conv2d(x, w, b, stride, padding)`, `F.unfold(x, kernel_size)` | la version fonctionnelle (des filtres faits main) ; `unfold` est l'im2col de PyTorch, de forme `(N, C·k·k, L)` |
| `torchvision.models.resnet18(weights="DEFAULT")` ; `weights.transforms()` | un CNN pré-entraîné sur ImageNet, et le prétraitement qui va avec |
| `x.requires_grad_()` ; `loss.backward()` ; `x.grad.sign()` | gradient par rapport à l'**entrée** : visualisation de filtres, FGSM |
| `model.layer1.register_forward_hook(f)` | lire les cartes d'activation d'une couche pendant la passe avant |

## Réseaux récurrents (ch. 22)

| Code | Effet |
|---|---|
| `nn.LSTM(input_size, hidden_size, num_layers=1, batch_first=False, dropout=0.0, bidirectional=False)` | entrée `(T, N, D)`, ou `(N, T, D)` avec `batch_first=True` ; rend `output, (h_n, c_n)` ; `nn.RNN` et `nn.GRU` rendent `output, h_n` |
| `output` ; `h_n`, `c_n` | `output` : tous les pas de la dernière couche, `(N, T, n_dir·H)` avec `n_dir = 2` si bidirectionnel (1 sinon) ; `h_n` : le dernier pas de chaque couche et de chaque sens, toujours `(couches·n_dir, N, H)`, indice `couche·n_dir + sens` ($D$ reste le nombre de features par pas) |
| `out, (h, c) = lstm(x)` puis `out, (h, c) = lstm(x_next, (h, c))` | passer l'état d'un morceau de séquence au suivant ; `(h.detach(), c.detach())` pour ne pas rétropropager au-delà (truncated BPTT) |
| `lstm.weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0` ; `_reverse`, `_l1` | poids `(4H, D)` et `(4H, H)`, blocs de lignes dans l'ordre `i, f, g, o` (GRU : `r, z, n`) ; sens arrière, deuxième couche |
| `with torch.no_grad(): lstm.bias_ih_l0[H:2 * H].fill_(1.0); lstm.bias_hh_l0[H:2 * H].zero_()` | biais total de la porte d'oubli à 1 : la porte voit `bias_ih + bias_hh` (PyTorch ne le fait pas ; à répéter pour `_l1`, `_l2`…) |
| `x.permute(1, 0, 2)` | passer de `(N, T, D)` à `(T, N, D)` ; jamais `reshape` |
| `nn.Embedding(V, E)` | table de vecteurs indexée par des ids entiers : `(N, T)` → `(N, T, E)` ; initialisation $\mathcal{N}(0, 1)$ |
| `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)` | entre `loss.backward()` et `optimizer.step()` ; rend la norme **avant** clipping |
| `logits[:, -1] / T` ; `torch.multinomial(torch.softmax(z, -1), 1)` | échantillonner le token suivant avec une température ; `torch.topk(z, k)` pour un top-k |
| `nn.CrossEntropyLoss()(logits.reshape(-1, V), y.reshape(-1))` | loss many-to-many : aplatir `(N, T, V)` et `(N, T)` (ou `logits.transpose(1, 2)`, `(N, V, T)`) |

## Du dataset au modèle sauvegardé (ch. 23)

| Code | Effet |
|---|---|
| `"cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"` | choisir le device : GPU NVIDIA (ou AMD), GPU Apple, sinon CPU |
| `t.reshape(4, -1)` ; `t.view(4, 3)` ; `x.permute(0, 3, 1, 2)` ; `.contiguous()` | regrouper autrement (même ordre) ; idem sans copie, refusé si la mémoire ne s'y prête pas (aplatir après `permute`) ; NHWC → NCHW (change l'ordre) ; recopier dans le nouvel ordre |
| `train_test_split(X, y, test_size=0.1, stratify=y, random_state=0)` | une validation stratifiée prise dans le train |
| `torch.from_numpy(((X / 255.0 - mu) / sigma).astype(np.float32)).unsqueeze(1)` | des images `uint8` `(N, 28, 28)` en `float32` `(N, 1, 28, 28)`, normalisées avec $\mu$ et $\sigma$ du train |
| `F.one_hot(y, num_classes=10)` ; `p.argmax(dim=1)` | un one-hot (toujours avec `num_classes`) ; revenir à l'indice de classe |
| `nn.Sequential(nn.Flatten(), nn.Linear(784, 784), nn.ReLU(), nn.Linear(784, 10))` ; `nn.LazyLinear(784)` | le MLP du livre, qui sort des logits ; une couche dense qui découvre sa taille d'entrée au premier passage |
| `model.eval()` ; `with torch.inference_mode(): probs = model(x).softmax(dim=1)` | prédire : mode évaluation, pas de graphe, puis des probabilités |
| `LambdaLR(opt, lambda e: max(0.1, 1 - 0.01 * e))` | un planning écrit à la main : la fonction rend un **facteur** du learning rate de départ |
| `for p in backbone.parameters(): p.requires_grad_(False)` ; `backbone.fc = nn.Linear(backbone.fc.in_features, 10)` | geler un modèle pré-entraîné et lui donner une nouvelle tête, seule entraînée |
| `safetensors.torch.save_file(model.state_dict(), "m.safetensors")` ; `load_file(path)` | sauver et charger des poids sans pickle (des tenseurs contigus seulement) |
| `json.dump({"mean": mu, "std": sigma, "classes": CLASSES, "n_hidden": 784}, f)` | sauver à côté des poids le prétraitement et les arguments de l'architecture |
| `breakpoint()` | arrêter l'exécution et ouvrir le débogueur `pdb` (`p x.shape`, `c` pour continuer) |

## Améliorer, chercher, CNN et RNN (ch. 24)

| Code | Effet |
|---|---|
| `nn.Dropout(0.2)` après l'activation ; `nn.Dropout2d(p)` | mettre à zéro 20 % des valeurs (un masque neuf à chaque passe avant) ; éteindre des canaux entiers |
| `with torch.no_grad(): W.copy_(torch.renorm(W, 2, 0, 3.0))` après `optimizer.step()` | max-norm : chaque ligne de `W` (un neurone) ramenée à une norme d'au plus 3 |
| `class Net(ClassifierMixin, BaseEstimator)` : `__init__` range ses arguments, `fit` rend `self` | un réseau PyTorch utilisable par `cross_val_score` et `GridSearchCV` (`clone`, `get_params`) |
| `Pipeline([("scale", MinMaxScaler()), ("net", Net())])` ; `{"net__lr": [1e-3, 3e-3]}` | le prétraitement réappris dans chaque fold ; une grille sur un paramètre d'étape (`étape__paramètre`) |
| `RandomizedSearchCV(pipe, {"net__lr": loguniform(1e-4, 1e-1)}, n_iter=20)` | une recherche au hasard, learning rate sur une échelle logarithmique (`scipy.stats.loguniform`) |
| `nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False)`, `nn.BatchNorm2d(16)`, `nn.ReLU()` | une convolution de stride 2 (taille divisée par 2), sans biais avant la batchnorm, puis l'activation |
| `nn.AdaptiveAvgPool2d(1)`, `nn.Flatten()`, `nn.Linear(C, 10)` | la tête d'un CNN moderne : une valeur par canal, puis une couche linéaire |
| `v2.Compose([v2.ToImage(), v2.RandomCrop(32, padding=4), v2.RandomHorizontalFlip(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])` | l'augmentation d'un `Dataset` de train CIFAR-10 (la validation garde ToImage, ToDtype, Normalize) |
| `class Stream(IterableDataset): def __iter__(self): ... yield x, y` | un flux d'exemples fabriqués à la volée ; c'est le code qui fixe la longueur d'une epoch |
| `scaler = MinMaxScaler().fit(train.reshape(-1, 1))` ; `scaler.inverse_transform(pred.reshape(-1, 1)).ravel()` | mettre une série à l'échelle (train seul) ; revenir aux unités d'origine avant la RMSE |
| `output, (h_n, c_n) = lstm(x)` ; `output[:, -1]` ; `h_n[-1]` | toute la séquence de la dernière couche ; son dernier pas ; l'état final de la dernière couche (le même, à un seul sens) |
| `state = tuple(s.detach() for s in state)` ; `output, state = lstm(xb, state)` | porter l'état d'un batch au suivant sans les gradients (BPTT tronquée) |
| `nn.Linear(H, k)(output)` | la même couche dense à chaque pas : `(N, T, H)` → `(N, T, k)` (le `TimeDistributed` de Keras) |
| `nn.Embedding(V, d)(ids)` | des indices `(N, T)` → des vecteurs `(N, T, d)` : une lecture de table |
| `torch.relu(self.f(x) + self.shortcut(x))` | un bloc résiduel dans `forward()` (raccourci `nn.Identity()` ou convolution 1 × 1) |
| `layer.requires_grad_(False)` ; `layer.eval()` | geler des poids ; figer aussi les statistiques d'une batchnorm |
| `with torch.autocast(device_type="cpu", dtype=torch.bfloat16):` ; `torch.amp.GradScaler("cuda")` | précision mixte (bfloat16 sur CPU ; float16 avec mise à l'échelle de la loss sur GPU) |
| `model = torch.compile(model)` | compiler le modèle à son premier appel (lent la première fois ; compilateur C++ requis sur CPU) |

## Autoencodeurs et VAE (ch. 25)

| Code | Effet |
|---|---|
| `self.encoder = nn.Sequential(...)` ; `self.decoder = nn.Sequential(...)` ; `forward: return self.decoder(self.encoder(x))` | un autoencodeur dont on peut appeler chaque moitié seule |
| `loss = F.binary_cross_entropy_with_logits(model(x), x)` | la cible est l'entrée ; des logits en sortie, `torch.sigmoid(model(x))` pour voir l'image |
| `noisy = (x + sigma * torch.randn_like(x)).clamp(0, 1)` ; `loss_fn(model(noisy), x)` | un débruiteur : bruit neuf à chaque mini-batch, cible propre |
| `nn.Upsample(scale_factor=2)` ; `nn.ConvTranspose2d(C, C2, 3, stride=2, padding=1, output_padding=1)` | doubler la hauteur et la largeur, sans ou avec paramètres |
| `mu, log_var = self.to_mu(h), self.to_log_var(h)` ; `z = mu + torch.exp(0.5 * log_var) * torch.randn_like(mu)` | l'encodeur d'un VAE et la reparamétrisation |
| `kl = 0.5 * (mu**2 + log_var.exp() - 1 - log_var).sum() / len(x)` | la KL vers $\mathcal{N}(\mathbf{0}, \mathbf{I})$ par exemple, à ajouter à une reconstruction sommée sur les pixels |
| `with torch.no_grad(): images = torch.sigmoid(model.decoder(torch.randn(64, d)))` | générer : des codes tirés du prior, le décodeur seul |
| `torch.save(model.decoder.state_dict(), "decoder.pt")` | exporter le décodeur comme générateur autonome |
| `10 * torch.log10(1 / F.mse_loss(out, clean))` | le PSNR d'un débruitage (pixels dans $[0, 1]$) |

## GAN (ch. 27)

| Code | Effet |
|---|---|
| `opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))` ; idem pour `G` | deux optimiseurs, les réglages de Radford |
| `fake = G(z)` ; `loss_d = bce(D(real), ones) + bce(D(fake.detach()), zeros)` ; `opt_d.zero_grad(); loss_d.backward(); opt_d.step()` | l'étape du discriminateur : les faux détachés de $G$ |
| `loss_g = bce(D(fake), ones)` ; `opt_g.zero_grad(); loss_g.backward(); opt_g.step()` | l'étape du générateur : label 1 (loss non saturante), seul `opt_g` avance |
| `D.requires_grad_(False)` … `D.requires_grad_(True)` | geler $D$ explicitement pendant l'étape de $G$ (le `trainable = False` de Keras) |
| `bce = nn.BCEWithLogitsLoss()` et un `nn.Linear(..., 1)` en sortie de $D$ | des logits, pas de sigmoïde : stable numériquement |
| `nn.ConvTranspose2d(c, c2, 4, stride=2, padding=1)` ; `nn.Conv2d(c, c2, 4, stride=2, padding=1)` | doubler ou diviser par deux la taille (DCGAN) |
| `G.apply(init)` avec `nn.init.normal_(m.weight, 0.0, 0.02)` | l'initialisation de Radford |
| `G.eval()` ; `with torch.no_grad(): images = G(torch.randn(64, nz))` | générer, sans dépendre des autres $\mathbf{z}$ du mini-batch |
| `torch.autograd.grad(loss, list(G.parameters()))` | des gradients sans remplir les `.grad` (mesurer une norme) |
| `torch.save({"G": G.state_dict(), "D": ..., "opt_g": ..., "opt_d": ..., "gen": gen.get_state()}, path)` ; `torch.load(path, weights_only=True)` | le checkpoint complet d'un GAN |

## Optimiser une image, hooks et transfert de style (ch. 28)

| Code | Effet |
|---|---|
| `net, mean, std = wb.datasets.load_pretrained("squeezenet1_1")` ; ou `torchvision.models.vgg16(weights="DEFAULT").features.eval()` puis `p.requires_grad_(False)` | un réseau pré-entraîné gelé, en mode `eval()` |
| `h = net[i].register_forward_hook(lambda m, inp, out, name=name: acts.__setitem__(name, out))` ; … ; `h.remove()` | lire l'activation d'une couche pendant la passe (retirer le hook dans un `finally`) |
| `x = img.clone().requires_grad_(True)` ; `opt = torch.optim.Adam([x], lr=0.05)` | l'image devient le seul paramètre |
| `loss = -(net[:i + 1]((x - mean) / std)[:, c] ** 2).mean()` | monter l'activation du filtre `c` : on minimise l'opposé, sur une image normalisée |
| `with torch.no_grad(): x.clamp_(0, 1)` | garder les pixels dans la plage valide après chaque pas |
| `(g,) = torch.autograd.grad(loss, x)` ; `x += lr * g / (g.abs().mean() + 1e-8)` | un pas de deep dream à gradient normalisé |
| `flat = A.reshape(*A.shape[:-2], -1)` ; `G = flat @ flat.transpose(-1, -2) / (C * H * W)` | la matrice de Gram normalisée, avec ou sans axe de batch |
| `((x[..., 1:, :] - x[..., :-1, :]) ** 2).sum() + ((x[..., 1:] - x[..., :-1]) ** 2).sum()` | la variation totale |
| `torch.roll(x, shifts=(dy, dx), dims=(2, 3))` ; `F.interpolate(x, size=s, mode="bilinear", align_corners=False)` | décalages aléatoires et octaves d'une visualisation |

## Environnements de RL (ch. 26)

| Code | Effet |
|---|---|
| `env = gym.make("FrozenLake-v1")` ; `env.observation_space.n`, `env.action_space.n` | un environnement de Gymnasium et ses nombres d'états et d'actions (espaces discrets) |
| `state, info = env.reset(seed=int(rng.integers(2**31)))` | commencer un épisode ; la graine doit être un `int` Python (un `np.int64` est refusé) |
| `state, reward, terminated, truncated, info = env.step(action)` | jouer une action ; `terminated` : état terminal (pas d'amorçage), `truncated` : épisode coupé (on amorce quand même) |
| `env.unwrapped.P[s][a]` | le modèle de FrozenLake : une liste de `(probabilité, état suivant, récompense, terminated)` |
| `np.flatnonzero(info["action_mask"])` | les actions légales du morpion de `wb.envs` |

## Données publiques (ch. 29)

| Code | Effet |
|---|---|
| `datasets.load_dataset(nom, split="test", revision=sha)` | un dataset du Hub de Hugging Face, à une révision figée |
| `ds.with_format("numpy")[:]["image"]` | les colonnes en tableaux NumPy |
| `torchvision.datasets.FashionMNIST(root, train=True, download=True)` | un dataset de torchvision, téléchargé une fois dans `root` |
| `h = hashlib.sha256()` ; `for bloc in iter(lambda: f.read(1 << 20), b""): h.update(bloc)` ; `h.hexdigest()` | la somme SHA-256 d'un fichier lu par morceaux, à noter dans la data card |

## Transfer learning et modèles pré-entraînés (bonus B1)

| Code | Effet |
|---|---|
| `weights = ResNet18_Weights.IMAGENET1K_V1` ; `resnet18(weights=weights).eval()` ; `weights.transforms()` | un backbone de torchvision en mode évaluation (il se crée en mode `train()`), avec **son** prétraitement |
| `AutoModel.from_pretrained(nom, revision=sha).eval()` ; `AutoImageProcessor.from_pretrained(nom, revision=sha)` | un modèle du Hugging Face Hub et son processeur d'images, au même commit figé ; `out.pooler_output` : l'embedding (le token CLS de DINOv2) |
| `model.fc = nn.Identity()` ; `create_feature_extractor(model, return_nodes={"layer3": "l3"})` | la sortie du pooling comme embedding ; les cartes d'un bloc intermédiaire, en une passe (`torchvision.models.feature_extraction`) |
| `torch.optim.AdamW([{"params": model.fc.parameters(), "lr": 1e-3}, {"params": model.layer4.parameters(), "lr": 1e-4, "weight_decay": 0.0}])` | des groupes de paramètres : un learning rate (et un weight decay) par groupe ; `opt.param_groups[k]["lr"]` les lit |
| `model.train()` puis `for m in model.modules(): if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()` | geler les batchnorms sur leurs statistiques d'ImageNet, **après** chaque `train()` (qui remet tout en mode entraînement) |
| `LambdaLR(opt, lambda t: warmup_cosine(t, t_warmup, t_total))` ; `sched.step()` après **chaque** `opt.step()` | un warmup puis un cosinus, compté en pas, qui multiplie le learning rate de chaque groupe |
| `CLIPModel.from_pretrained(nom, revision=sha)` ; `CLIPProcessor.from_pretrained(nom, revision=sha)` | CLIP : un encodeur d'image et un encodeur de texte, et le processeur qui prépare les deux |
| `model.get_text_features(**processor(text=phrases, return_tensors="pt", padding=True)).pooler_output` | les vecteurs de texte de CLIP (transformers 5 rend un objet : l'embedding projeté est `.pooler_output`) ; `get_image_features(pixel_values=x)` pour les images |
| `v = v / v.norm(dim=-1, keepdim=True)` ; `probs = (model.logit_scale.exp() * u @ v.T).softmax(dim=-1)` | le zéro-shot : des vecteurs normalisés, l'échelle **apprise** $s$ (100 pour CLIP B/32), une softmax sur les classes |
| `save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, "model.safetensors", metadata={"num_classes": "10"})` | publier des poids en safetensors : tenseurs contigus sur le CPU, métadonnées en **chaînes** seulement |
| `with safe_open("model.safetensors", framework="pt") as f: f.metadata(), f.keys()` ; `model.load_state_dict(load_file(path))` | relire les métadonnées et les noms des tenseurs sans tout charger ; recharger sans pickle |
| `start = time.perf_counter()` ; `model(x)` ; `1000 * (time.perf_counter() - start)` ; `np.median(times)` ; `torch.get_num_threads()` | mesurer une latence en ms après quelques passes de chauffe ; la médiane de plusieurs mesures ; le nombre de cœurs utilisés |

## Tokenisation et embeddings (bonus B2)

| Code | Effet |
|---|---|
| `s.encode("utf-8")` ; `b.decode("utf-8", errors="replace")` ; `unicodedata.normalize("NFC", s)` | un texte en octets, et retour (« � » pour des octets coupés) ; une seule normalisation, à l'entraînement et à l'usage |
| `tok = AutoTokenizer.from_pretrained(nom, revision=sha)` ; `tok.encode(t)` ; `tok.convert_ids_to_tokens(ids)` ; `tok.decode(ids)` | le tokenizer d'un modèle (sans ses poids), ses identifiants et ses tokens lisibles ; décoder la liste **entière** |
| `batch = tok(textes, padding=True, truncation=True, max_length=256, return_tensors="pt")` | des tenseurs `input_ids` et `attention_mask` (1 sur les vrais tokens, 0 sur le padding) |
| `Tokenizer(models.BPE(unk_token="[UNK]"))` ; `tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)` ; `tok.train_from_iterator(textes, trainers.BpeTrainer(vocab_size=V, min_frequency=2, special_tokens=[...]))` | entraîner un BPE avec la bibliothèque `tokenizers` (les tokens spéciaux reçoivent les premiers identifiants) ; `tok.save("tokenizer.json")`, `Tokenizer.from_file(...)` |
| `emb = nn.Embedding(V, d, padding_idx=0)` ; `emb(ids)` | une table de forme `(V, d)`, des ids `(N, T)` → `(N, T, d)` ; la ligne `padding_idx` vaut 0 et ne reçoit jamais de gradient |
| `F.one_hot(ids, num_classes=V).float() @ emb.weight` | la même lecture de table, écrite comme un produit one-hot × matrice (à éviter pour un grand $V$) |
| `nn.Embedding(V, d, sparse=True)` avec `torch.optim.SparseAdam` | un gradient creux, limité aux lignes lues, pour une très grande table |
| `self.head = nn.Linear(d, V, bias=False)` ; `self.head.weight = self.emb.weight` | des poids liés : une seule matrice `(V, d)`, que `parameters()` ne compte qu'une fois |
| `model.resize_token_embeddings(len(tok))` | agrandir la table après `tok.add_tokens([...])` (les nouvelles lignes restent à apprendre) |
| `loss = -F.logsigmoid(u_c @ v) - F.logsigmoid(-(u_neg @ v)).sum()` | la loss du skip-gram à échantillonnage négatif, sans débordement |
| `m = batch["attention_mask"].unsqueeze(-1).float()` ; `s = (h * m).sum(1) / m.sum(1)` ; `F.normalize(s, dim=1)` | mean pooling avec masque, puis norme 1 : le cosinus devient un produit scalaire (`q @ D.T`) |
| `neg = torch.multinomial(p, B * K, replacement=True).view(B, K)` ; `torch.bmm(emb_ctx(neg), v.unsqueeze(-1)).squeeze(-1)` | tirer $K$ négatifs par paire selon une loi `p` (la fréquence à la puissance 3/4), puis leurs $K$ scores d'un coup, `(B, K)` (B2.25) |
| `nn.init.uniform_(emb.weight, -0.5 / d, 0.5 / d)` ; `nn.init.zeros_(ctx.weight)` | l'initialisation de word2vec : de petits vecteurs de mots, des vecteurs de contexte nuls (B2.25) |
| `tok(phrase, return_offsets_mapping=True)` ; `batch.pop("offset_mapping")` | les positions `(début, fin)` de chaque token dans la phrase, `(0, 0)` pour un token spécial ; à retirer avant d'appeler le modèle (B2.29) |
| `model.get_input_embeddings().weight[ids]` ; `model(**batch).last_hidden_state` | le vecteur **statique** d'un token (la table d'entrée) et ses vecteurs **contextuels** (la sortie du dernier bloc) (B2.29) |
| `pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)` ; `BpeTrainer(initial_alphabet=pre_tokenizers.ByteLevel.alphabet())` | un BPE octet sans pré-tokenisation par mots : des tokens qui franchissent les espaces (B2.31) |

## Attention et Transformers (bonus B3)

| Code | Effet |
|---|---|
| `F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None)` | l'attention sur `(..., L, d_k)`, `(..., S, d_k)`, `(..., S, d_v)` → `(..., L, d_v)` ; `scale=None` divise par $\sqrt{d_k}$ ; `dropout_p` s'applique même en `eval()` |
| `attn_mask` booléen : `True` = la paire **participe** ; masque flottant : **ajouté** aux scores | la convention de ta librairie ; ne jamais passer `attn_mask` **et** `is_causal=True` |
| `torch.tril(torch.ones(L, S, dtype=torch.bool), diagonal=S - L)` ; `torch.nn.attention.bias.causal_lower_right(L, S)` | le masque causal aligné en bas à droite (KV cache) ; `is_causal=True` l'aligne en haut à gauche quand $L \ne S$ |
| `pad = torch.arange(S) < lengths[:, None]` ; `pad[:, None, None, :]` ; `causal & pad[:, None, None, :]` | le masque de padding `(N, S)` → `(N, 1, 1, S)`, diffusé sur les têtes et les requêtes, combiné au masque causal |
| `nn.MultiheadAttention(d, H, batch_first=True)` ; `mha(q, k, v, attn_mask=~mask, key_padding_mask=~pad, average_attn_weights=False)` | convention **inverse** : `True` = masqué ; `batch_first=False` par défaut ; poids par tête avec `average_attn_weights=False` |
| `mha.in_proj_weight` `(3d, d)`, `mha.in_proj_bias` `(3d,)`, `mha.out_proj` | $\mathbf W_Q$, $\mathbf W_K$, $\mathbf W_V$ empilées, chacune transposée par rapport à `mylearn` (`nn.Linear` calcule $\mathbf{x}\mathbf{W}^\top$) |
| `q.view(N, T, H, d_h).transpose(1, 2)` ; `y.transpose(1, 2).reshape(N, T, d)` | découper en têtes `(N, H, T, d_h)` et recoller ; `view` après `transpose` échoue : `reshape` ou `.contiguous()` |
| `F.scaled_dot_product_attention(q, k, v, enable_gqa=True)` ; `k.repeat_interleave(H // H_kv, dim=1)` | GQA : chaque tête de clés sert un groupe de têtes de requêtes voisines (pas `repeat`) |
| `with torch.nn.attention.sdpa_kernel(SDPBackend.MATH):` ; `torch._fused_sdp_choice(q, k, v)` | imposer le noyau de référence ; lire le noyau que la fonction choisirait (une fonction interne, qui peut changer d'une version à l'autre) |
| `nn.TransformerEncoderLayer(d, H, F, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)` | un bloc pré-LN (`norm_first=False`, le défaut : post-LN) ; avec un masque causal, un bloc de GPT ; `model.eval()` pour le comparer |
| `nn.GELU()` ; `nn.GELU(approximate="tanh")` | la GELU exacte ; l'approximation par tanh de GPT-2 (`gelu_new`), à moins de $10^{-3}$ de la première |
| `F.cross_entropy(logits.reshape(-1, V), y.reshape(-1), ignore_index=-100)` | la loss d'un modèle de langue, logits `(N, T, V)` aplatis ; les cibles à `-100` (padding) sont ignorées |
| `x, y = data[i:i + T], data[i + 1:i + 1 + T]` | une fenêtre et ses cibles décalées d'un token (teacher forcing) |
| `K_cache = torch.cat([K_cache, k_new], dim=2)` ; `F.scaled_dot_product_attention(q_new, K_cache, V_cache)` | un pas de génération avec KV cache : une requête face à toutes les clés gardées, sans masque |
| `nn.Conv2d(C, d, kernel_size=P, stride=P)(img).flatten(2).transpose(1, 2)` | les patchs d'un ViT : une image `(N, C, h, w)` → `(N, hw/P², d)`, un token par patch ($h \times w$ pixels) |
| `self.cls_token = nn.Parameter(torch.zeros(1, 1, d))` ; `torch.cat([self.cls_token.expand(N, -1, -1), tokens], dim=1)` | le token `[CLS]` appris, répété pour le batch sans copie et placé en tête de la séquence (B3.28) |
| `h = module.register_forward_hook(lambda m, inp, out: saved.append(out))` ; `h.remove()` | lire la sortie (ou l'entrée, `inp[0]`) d'un sous-module à chaque passe avant, puis retirer le hook (B3.23, B3.24) |
| `with torch.profiler.profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:` ; `prof.key_averages()` | la mémoire allouée par chaque opérateur (`cpu_memory_usage`) ; `tracemalloc` ne voit pas les tenseurs de PyTorch (B3.27) |

## LLM avec transformers et peft (bonus B4)

| Code | Effet |
|---|---|
| `tok = AutoTokenizer.from_pretrained(nom, revision=rev)` ; `model = AutoModelForCausalLM.from_pretrained(nom, revision=rev, dtype=torch.float32)` | charger tokenizer et modèle à un commit figé ; sans `dtype`, celui de `config.json` (`torch_dtype=` est déprécié) ; le modèle est déjà en `eval()` |
| `model.num_parameters()` ; `model.get_memory_footprint()` | les paramètres du modèle **chargé** (poids liés une fois) ; les octets des paramètres et des buffers |
| `with torch.device("meta"): m = AutoModelForCausalLM.from_config(cfg)` | un modèle sans mémoire ni téléchargement des poids, pour compter ses paramètres ou lire ses noms de couches |
| `enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)` | le prompt d'un modèle de chat, `input_ids` et `attention_mask` ; `tokenize=False` rend la chaîne, à afficher |
| `out = model.generate(**enc, max_new_tokens=64, do_sample=False)` ; `tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)` | générer de façon gloutonne, puis décoder la seule réponse ; `model.generation_config` donne les réglages par défaut |
| `generate(..., stop_strings=["\nQ:"], tokenizer=tok)` ; `streamer=TextStreamer(tok, skip_prompt=True)` | s'arrêter sur une chaîne (qui reste dans la sortie) ; afficher les tokens au fil de l'eau |
| `pipeline("text-generation", model=model, tokenizer=tok)(msgs, max_new_tokens=40)` | tout en une ligne, pour essayer ; `out[0]["generated_text"][-1]` est le message de l'assistant |
| `LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0, task_type="CAUSAL_LM")` ; `model = get_peft_model(model, config)` | ajouter des branches LoRA aux couches nommées (`"all-linear"` : toutes les couches denses sauf la tête) ; `fan_in_fan_out=True` pour les `Conv1D` de GPT-2 |
| `model.print_trainable_parameters()` ; `[p for p in model.parameters() if p.requires_grad]` | vérifier ce qui s'entraîne ; les seuls paramètres à donner à l'optimiseur |
| `model.save_pretrained(dossier)` ; `merged = model.merge_and_unload()` | sauver l'adaptateur seul (quelques Mo) ; fusionner $\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ dans $\mathbf{W}$ et rendre un modèle ordinaire |
| `self.A = nn.Parameter(torch.empty(r, d_in)); nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))` ; `self.B = nn.Parameter(torch.zeros(d_out, r))` ; `base(x) + s * (x @ self.A.T) @ self.B.T` | une couche LoRA à la main (📦 B4.25) : $\mathbf B_0 = 0$, la branche calculée de droite à gauche, jamais la matrice $d \times k$ |
| `setattr(model.get_submodule(parent), enfant, nouvelle_couche)` | remplacer une couche nommée (`"attn.q"` → `parent="attn"`, `enfant="q"`), aussi dans un `nn.ModuleDict` |
| `AutoModelForSequenceClassification.from_pretrained(nom, revision=rev, num_labels=4)` ; `LoraConfig(..., target_modules=["query", "value"], modules_to_save=["classifier"], task_type="SEQ_CLS")` | un encodeur avec une tête de classification (« MISSING » : elle est tirée au hasard), LoRA sur l'attention et la tête entraînée en entier (📦 B4.28) |
| `logits = model(input_ids=ids).logits[0, -1]` ; `logits[ids_des_classes].argmax()` | un LLM en zéro-shot sans génération : comparer les logits des noms de classes (un token chacun) après le prompt |

## Diffusion (bonus B5)

| Code | Effet |
|---|---|
| `t = torch.randint(0, T, (N,))` ; `ab = alpha_bars[t].view(-1, 1, 1, 1)` ; `x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps` | bruiter un batch, un pas tiré au hasard par image : le coefficient remis en forme `(N, 1, 1, 1)` (`q_sample`) |
| `loss = F.mse_loss(model(x_t, t), eps)` | la loss simplifiée : le réseau prédit le bruit |
| `h = torch.cat([h, skip], dim=1)` ; `nn.Conv2d(c_dec + c_enc, c_out, 3, padding=1)` | une connexion de saut du U-Net : concaténer sur l'axe des canaux, et la convolution suivante attend leur somme |
| `nn.GroupNorm(8, c)` | normaliser les canaux en 8 groupes de `c // 8` canaux, image par image (indépendant du batch) |
| `h = h + self.time(temb)[:, :, None, None]` | l'encodage du pas, passé par une couche dense, ajouté comme un biais par canal |
| `ema = copy.deepcopy(model).requires_grad_(False)` ; `with torch.no_grad(): for pe, p in zip(ema.parameters(), model.parameters()): pe.lerp_(p, 1 - rho)` | la copie EMA des poids, mise à jour après chaque pas d'optimisation ($\theta_{\text{EMA}} \leftarrow \rho \cdot \theta_{\text{EMA}} + (1 - \rho) \cdot \theta$) ; c'est elle qui génère |
| `eps = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([c, null]))` ; `e_c, e_u = eps.chunk(2)` ; `e = e_c + w * (e_c - e_u)` | la guidance sans classifieur en un seul batch (deux prédictions par pas) |
| `DDPMScheduler(beta_schedule="linear", clip_sample=False)` ; `DDIMScheduler(..., timestep_spacing="trailing")` ; `sched.set_timesteps(50)` | les échantillonneurs de diffusers 0.40 : écrêtage de $\hat{\mathbf{x}}_ 0$ activé par défaut, espacement `"leading"` par défaut |
| `h = nn.modules.module.register_module_forward_pre_hook(f)` … `h.remove()` | un crochet appelé avant **chaque** passe de **tout** module : compter les passes d'un échantillonneur, quel que soit le réseau (défi B5.31) |
| `payload = torch.load(path, map_location="cpu", weights_only=True)` | relire un checkpoint (dictionnaire de tenseurs et de types simples) sans exécuter de code, sur CPU (🛠️ B5.30) |

## Explicabilité : gradients et hooks (bonus B6)

| Code | Effet |
|---|---|
| `p = torch.tensor(points, dtype=torch.float64, requires_grad=True)` ; `f(p).sum().backward()` ; `p.grad` | le gradient de $f$ en chaque point d'un batch en une passe : chaque sortie ne dépend que de sa ligne (gradients intégrés, B6.18) |
| `images.requires_grad_()` ; `scores.gather(1, target[:, None]).sum().backward()` ; `images.grad` | la carte de saillance du score de la classe `target` de chaque image |
| `def save(m, inp, out): store["A"] = out.detach(); out.register_hook(lambda g: store.__setitem__("G", g))` | un hook de passe avant qui garde la sortie d'une couche et pose un hook sur son gradient ; il ne **renvoie** rien (sinon la sortie est remplacée) |
| `h = model.layer4.register_forward_hook(save)` ; … ; `h.remove()` | accrocher le hook à la couche choisie, puis le retirer (dans un `finally`) |
| `w = store["G"].mean(dim=(2, 3))` ; `cam = F.relu(torch.einsum("nc,nchw->nhw", w, store["A"]))` | Grad-CAM : poids = moyenne spatiale des gradients, somme pondérée des canaux, ReLU |
| `F.interpolate(cam[:, None], size=images.shape[-2:], mode="bilinear", align_corners=False)[:, 0]` | agrandir la carte à la taille de l'image, avec la même convention `align_corners` que pour l'image |

## Production : déterminisme, inférence et export (bonus B7)

| Code | Effet |
|---|---|
| `random.seed(s)` ; `np.random.seed(s)` ; `torch.manual_seed(s)` ; `g = torch.Generator().manual_seed(s)` ; `DataLoader(..., generator=g)` | fixer les trois générateurs et l'ordre des mini-batches (`seed_everything`, fiche B7, §207.4) |
| `torch.use_deterministic_algorithms(True)` (`warn_only=True` : un avertissement) ; `torch.backends.cudnn.benchmark = False` | exiger des opérations déterministes ; sur GPU, empêcher cuDNN de choisir son algorithme en chronométrant |
| `with torch.inference_mode(): logits = model.eval()(x)` | prédire sans construire le graphe des gradients ; plus strict que `no_grad` (les tenseurs créés ne peuvent pas servir à un entraînement) |
| `t0 = time.perf_counter()` … `time.perf_counter() - t0` après quelques appels à blanc ; `np.percentile(t, [50, 95])` | mesurer une latence et la résumer par ses percentiles |
| `torch.set_num_threads(k)` | le nombre de threads de calcul sur CPU ; viser threads × processus ≈ nombre de cœurs |
| `save_file(model.state_dict(), "model.safetensors", metadata={"version": "1.0.0"})` ; `model.load_state_dict(load_file(path))` | l'artefact en safetensors (`from safetensors.torch import save_file, load_file`) ; des métadonnées en chaînes seulement |
| `ep = torch.export.export(model.eval(), (x,), dynamic_shapes={"input": {0: torch.export.Dim("batch", min=1, max=1024)}})` | figer le graphe et les poids, avec une taille de batch variable (`"input"` : le nom de l'argument de `forward`, ici celui de `nn.Sequential`) |
| `torch.export.save(ep, "model.pt2")` ; `exported = torch.export.load("model.pt2").module()` | enregistrer et recharger un modèle exporté, sans le code de sa classe |
| `(model(x) - exported(x)).abs().max().item()` | l'équivalence numérique d'un export, sur des données neuves et plusieurs tailles de batch |
| `model.to(torch.bfloat16)` (et l'entrée aussi) ; `with torch.autocast("cpu", dtype=torch.bfloat16):` | l'inférence en bfloat16 sur CPU, tout le modèle ou les seules opérations qui le supportent ; vérifier que l'argmax ne change pas |
| `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)` | quantification dynamique des seules couches denses (dépréciée au profit de torchao, mais encore là dans 2.11) |
| `low = copy.deepcopy(model).to(torch.bfloat16)` ; `quantize_dynamic(copy.deepcopy(model), ...)` | une version réduite est une **copie** : le modèle servi ne change pas (B7.20) |
| `torch.export.export(model.eval(), (torch.zeros(2, 3, 32, 32),), dynamic_shapes=...)` | un exemple de **2** images : une dimension de taille 1 serait figée par l'export (B7.21) |
| `with torch.device("meta"): model = build_model()` ; `sd = torch.load(path, mmap=True, weights_only=True)` ; `model.load_state_dict(sd, assign=True)` | charger un modèle avec une seule copie des poids en mémoire |

## Deep RL : DQN, gradient de politique, PPO, préférences (bonus B8)

| Code | Effet |
|---|---|
| `q = q_net(states)` (forme `(B, n_actions)`) ; `q_sa = q.gather(1, actions[:, None]).squeeze(1)` | la valeur de l'action **jouée**, ligne par ligne : la loss ne porte que sur elle |
| `with torch.no_grad(): y = r + gamma * (1 - term.float()) * target_net(s2).max(dim=1).values` | la cible DQN, sans gradient (semi-gradient), avec `terminated` seul (pas `truncated`) |
| `a2 = q_net(s2).argmax(dim=1, keepdim=True)` ; `target_net(s2).gather(1, a2).squeeze(1)` | la cible Double DQN : le réseau en ligne choisit, le réseau cible note |
| `target_net.load_state_dict(q_net.state_dict())` ; `with torch.no_grad(): for pt, p in zip(target_net.parameters(), q_net.parameters()): pt.lerp_(p, tau)` | copier le réseau cible, ou la mise à jour douce de Polyak |
| `F.huber_loss(q_sa, y, delta=1.0)` ; `F.smooth_l1_loss(q_sa, y, beta=b)` | la loss de Huber ; `smooth_l1_loss` vaut la loss de Huber de seuil `b` **divisée par** `b` |
| `dist = torch.distributions.Categorical(logits=logits)` ; `a = dist.sample()` ; `dist.log_prob(a)` ; `dist.entropy()` | la politique softmax : tirer une action, son log-probabilité, l'entropie (`validate_args=False` accélère la construction) |
| `action = int(policy_net(torch.as_tensor(obs)).argmax())` | une action entière pour `env.step` et `evaluate_policy` (un tenseur 0-D est refusé par gymnasium) |
| `loss = -(torch.stack(log_probs) * (returns - baseline)).mean()` | la loss de REINFORCE (on minimise l'opposé de l'objectif) |
| `with torch.no_grad(): logp_old = dist.log_prob(actions)` ; puis `ratio = (new_logp - logp_old).exp()` | les log-probabilités du rollout, gardées sans gradient avant les epochs, et le ratio de PPO |
| `pg_loss = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()` | l'objectif clippé de PPO, écrit comme une loss à minimiser |
| `approx_kl = ((ratio - 1) - ratio.log()).mean()` ; `clipfrac = ((ratio - 1).abs() > eps).float().mean()` | deux journaux de PPO, calculés sous `torch.no_grad()` |
| `adv = (adv - adv.mean()) / (adv.std() + 1e-8)` | la normalisation des avantages par mini-batch |
| `values = critic(obs).squeeze(-1)` | une valeur par observation, de forme `(B,)` : sans `squeeze`, `values - returns` diffuse en `(B, B)` |
| `torch.optim.Adam(params, lr=2.5e-4, eps=1e-5)` ; `nn.utils.clip_grad_norm_(params, 0.5)` | les réglages d'Adam et du clipping de PPO dans CleanRL |
| `-F.logsigmoid(r_chosen - r_rejected).mean()` | la loss de Bradley-Terry d'un modèle de récompense, stable pour de grands écarts |
| `margin = beta * ((pc - rc) - (pr - rr))` ; `-F.logsigmoid(margin).mean()` | la loss DPO, à partir des log-probabilités des réponses entières sous la politique et la référence figée |
| `envs = gym.make_vec("CartPole-v1", num_envs=4, vectorization_mode="sync")` ; `obs, _ = envs.reset(seed=42)` | quatre copies de CartPole, graines 42 à 45 ; autoreset next-step par défaut |

## Dataset et DataLoader

| Code | Effet |
|---|---|
| `ds = torch.utils.data.TensorDataset(X, y)` | un `Dataset` à partir de deux tenseurs de même première dimension ; `ds[i]` rend `(X[i], y[i])` (ch. 20) |
| `class MyData(Dataset): __len__(self)`, `__getitem__(self, i)` | écrire son propre `Dataset` : sa longueur et l'exemple numéro `i` (ch. 20) |
| `loader = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))` | des mini-batches mélangés à chaque epoch, dans un ordre reproductible (ch. 20) |
| `DataLoader(..., drop_last=True)` | jeter le dernier mini-batch incomplet (une `BatchNorm1d` refuse en entraînement un mini-batch d'un seul exemple) (ch. 20) |
| `for X, y in loader:` ; `X, y = next(iter(loader))` | parcourir les mini-batches ; en prendre un seul pour vérifier les formes (ch. 20) |
| `torch.utils.data.random_split(ds, [50_000, 10_000], generator=g)`, `Subset(ds, idx)` | découper un dataset en entraînement et validation, ou en garder une partie (ch. 20) |

## Boucle d'entraînement

| Code | Effet |
|---|---|
| `loss = torch.nn.functional.cross_entropy(logits, y)` | la loss des classifieurs : la moyenne de $-\ln \mathrm{softmax}(\text{logits})_ y$, en **nats** ; elle attend des logits, pas des probabilités (ch. 6, détails au ch. 20) |
| `torch.nn.CrossEntropyLoss(label_smoothing=0.1)` | la même loss avec une cible lissée (ch. 6) |
| `torch.exp(loss)` | la perplexité d'un modèle de langage, si `loss` est la cross-entropy moyenne par token (ch. 6) |
| `model.train()` ; `for X, y in loader:` `X, y = X.to(device), y.to(device)` ; `logits = model(X)` ; `loss = loss_fn(logits, y)` ; `opt.zero_grad()` ; `loss.backward()` ; `opt.step()` | un pas d'entraînement, dans cet ordre (ch. 20) |
| `model.eval()` ; `with torch.no_grad(): logits = model(X)` ; puis `model.train()` | mesurer la validation sans dropout ni mise à jour des statistiques de batchnorm (ch. 20) |
| `(logits.argmax(dim=1) == y).float().mean().item()` | l'accuracy d'un mini-batch ; `.item()` rend un nombre Python (ch. 20) |
| `nn.MSELoss()`, `nn.BCEWithLogitsLoss()`, `nn.CrossEntropyLoss()` | régression ; un logit par sortie binaire ou par label (labels réels 0 ou 1) ; $K$ logits et des labels entiers `(N,)` (ch. 20) |

## Optimiseurs et plannings (ch. 19)

| Code | Effet |
|---|---|
| `opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)` | l'optimiseur par défaut des projets récents ; créé **une fois**, avant la boucle (ses tampons portent la mémoire) |
| `torch.optim.SGD(params, lr=0.1, momentum=0.9, nesterov=True)` | SGD avec momentum de Nesterov ; `dampening` doit rester à 0 |
| `torch.optim.Adam(params, weight_decay=wd)` | weight decay **couplé** (ajouté au gradient) ; `decoupled_weight_decay=True` (depuis 2.7) le rend identique à AdamW |
| `torch.optim.Adadelta(params)` | `lr=1.0` par défaut : c'est un multiplicateur, ne pas le baisser à 0,01 |
| `sched = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=0.5)` ; `sched.step()` | un planning ; `sched.step()` après `opt.step()`, à chaque epoch (ou à chaque pas, selon le planning) |
| `ExponentialLR(opt, gamma)`, `CosineAnnealingLR(opt, T_max)`, `LinearLR`, `SequentialLR`, `OneCycleLR`, `ReduceLROnPlateau(opt)` | les plannings courants ; `ReduceLROnPlateau.step(val_loss)` prend la loss de validation |
| `transformers.get_cosine_schedule_with_warmup(opt, num_warmup_steps, num_training_steps)` | warmup linéaire puis cosinus, compté en pas (Hugging Face) |
| `OneCycleLR(opt, max_lr=3e-3, epochs=E, steps_per_epoch=len(loader))` ; `sched.step()` à chaque **mini-batch** | monter puis descendre le learning rate sur tout l'entraînement ; compté en pas, pas en epochs (ch. 20) |
| `opt.param_groups[0]["lr"]` | lire (ou changer à la main) le learning rate courant |
| `norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` | clipping par la norme globale, **entre** `loss.backward()` et `opt.step()` ; rend la norme d'avant |

## Sauvegarder et recharger

| Code | Effet |
|---|---|
| `torch.save(model.state_dict(), "model.pt")` | sauvegarder les paramètres **et** les buffers (statistiques glissantes) (ch. 20) |
| `model.load_state_dict(torch.load("model.pt"))` | recharger dans un modèle de même architecture ; `torch.load` ne lit que des tenseurs et des types simples par défaut (`weights_only=True`, depuis 2.6) (ch. 20) |
| `torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch}, "ckpt.pt")` | un checkpoint pour reprendre l'entraînement : sans l'état de l'optimiseur, Adam repart de moments nuls (ch. 20) |
| `copy.deepcopy(model.state_dict())` | garder en mémoire les meilleurs poids (early stopping) ; sans copie, le dictionnaire suit les poids qui changent (ch. 20) |
| `torch.load(path, map_location="cpu")` | recharger sur CPU un fichier sauvegardé depuis un GPU (ch. 20) |
| `torchvision.models.resnet18(weights="DEFAULT")`, `vgg16(weights=None)` | un modèle pré-entraîné (téléchargé une fois) ou la seule architecture, poids aléatoires (ch. 20) |
| `weights = MobileNet_V3_Small_Weights.DEFAULT` ; `mobilenet_v3_small(weights=weights)` ; `weights.transforms()` ; `weights.meta["categories"]` | un modèle pré-entraîné avec **son** prétraitement (redimensionnement, normalisation ImageNet) et les noms de ses 1 000 classes (ch. 20) |
| `with torch.device("meta"): model = vgg16(weights=None)` | construire une architecture sans allouer ses poids (compter les paramètres, lire les formes) (ch. 20) |
| `{"generator": g.get_state(), "torch_rng": torch.get_rng_state()}` ; `g.set_state(...)`, `torch.set_rng_state(...)` | sauvegarder aussi les générateurs aléatoires (mélange du `DataLoader`, dropout) pour une reprise identique au bit près (ch. 20) |
| `torch.use_deterministic_algorithms(True)` | exiger des opérations déterministes (ou une erreur), pour la reproductibilité sur GPU (ch. 20) |

