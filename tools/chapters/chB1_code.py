"""Code cells of the chapter B1 notebook (parts A to D), shared by build_chB1.py and history_chB1.py (used by Claude).

Each constant is the source of one cell: TOOLS (both notebooks), GIVEN_* (both), TODO_* (exercise notebook),
SOLUTION_* (solutions notebook), CHECK_* and EXPERIMENT_* (both, after the learner's cell), RECORD_* (solutions).
"""

TOOLS = r'''# Tools for the notebook exercises (parts A and B)
import copy
import math
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
from wb import widgets as wbw
from wb.nbtools import (StopCheck, challenge_report, checked, filled, fr, returned, run_pytest_group, same, untouched,
                        verdict)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:                       # a computer without PyTorch (Mac Intel): this chapter is done on Colab
    torch = None
    print("⏳ PyTorch absent sur cet ordinateur : ce chapitre se fait sur Colab (00_setup/INSTALL_LOCAL.md).")

warnings.filterwarnings("ignore", message=".*IProgress not found.*")    # tqdm without ipywidgets (transformers)
from wb import transfer
from wb.transfer import DINOV2_NAME, DINOV2_REVISION

DEVICE = cfg.device                       # "cuda" on a Colab GPU, else "cpu"
SIZE = 96 if FAST_MODE else 224           # the side of the images given to ResNet-18 (CIFAR-10 images are 32 x 32)
DINO_SIZE = 140 if FAST_MODE else 224     # the side of the images given to DINOv2 (a multiple of its 14-pixel patches)
PER_CLASS = 200 if FAST_MODE else 1000    # training images per class (nested, stratified subsets of CIFAR-10)
TEST_PER_CLASS = 200 if FAST_MODE else 1000   # test images per class (1 000 = the whole test split)
VAL_PER_CLASS = 50 if FAST_MODE else 100      # validation images per class, never in a training subset
CLASSES = wb.datasets.CIFAR10_CLASSES
X_TRAIN, Y_TRAIN = wb.datasets.load_cifar10_subset(PER_CLASS)          # uint8 (N, 32, 32, 3), int64 labels
X_TEST, Y_TEST = wb.datasets.load_cifar10_subset(TEST_PER_CLASS, "test")
X_VAL, Y_VAL = wb.datasets.load_cifar10_subset(VAL_PER_CLASS, "val")
# The frozen REFERENCE backbone of the checks and of the given experiments (wb.transfer), not the one you write:
# RESNET.model(x) gives the 512 values of the embedding, RESNET.full is the whole network (ImageNet head included)
RESNET = transfer.load_backbone("resnet18")


def pct(x, digits=1):
    """A share written the French way: 0.734 -> '73,4 %'."""
    return f"{100 * x:.{digits}f} %".replace(".", ",")


def nested(per_class, part="train"):
    """The positions, in X_TRAIN (part="train") or X_TEST ("test"), of the smaller nested subset of `per_class`
    images per class (the subsets are nested: the 30 per class are among the 200)."""
    big = wb.datasets.cifar10_subset_indices(PER_CLASS if part == "train" else TEST_PER_CLASS, part)
    return np.searchsorted(big, wb.datasets.cifar10_subset_indices(per_class, part))


def reference_embeddings(images, size, subset, block=None):
    """The embeddings of the reference ResNet-18, computed once and then read from the cache (data/downloads)."""
    return transfer.cached_embeddings(RESNET, images, size=size, block=block, subset=subset, verbose=False)


def reference_probe(E_train, y_train, E_test, y_test, C=1.0):
    """Test accuracy of the reference linear probe (StandardScaler, then LogisticRegression)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    return float(probe.fit(E_train, y_train).score(E_test, y_test))


def n_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def need(ex_id, *names):
    """Stop a check cell with ⏳ while a function of an earlier exercise is not written yet."""
    for name in names:
        fn = globals().get(name)
        if fn is None:
            print(f"⏳ Ex {ex_id} : définis d'abord {name}.")
            raise StopCheck


torch.manual_seed(0)
print(f"CIFAR-10 : {len(X_TRAIN)} images d'entraînement, {len(X_VAL)} de validation, {len(X_TEST)} de test ; "
      f"ResNet-18 à {SIZE} pixels, DINOv2 à {DINO_SIZE} pixels ; calcul sur {DEVICE}.")'''

# --- Part A -----------------------------------------------------------------------------------------------------------
TODO_11 = r'''def load_backbones_11():
    """The three pre-trained models of the chapter, each with its preprocessing, in eval() mode.

    Returns {"resnet18": (model, preprocess), "mobilenet_v3_small": (model, preprocess),
             "dinov2_small": (model, processor)}:
    - the two torchvision models with their IMAGENET1K_V1 weights (ImageNet head kept), preprocess = weights.transforms();
    - DINOv2-small from the Hugging Face Hub (DINOV2_NAME, revision DINOV2_REVISION): AutoModel and AutoImageProcessor."""
    raise NotImplementedError("load_backbones_11")


# What you read on the objects, in a cell of your own (the values, e.g. 42 or "AB")
mobilenet_in_11 = ...     # a) the size of the vector at the ENTRANCE of mobilenet.classifier
mobilenet_mid_11 = ...    # b) the size of the vector BETWEEN the two dense layers of mobilenet.classifier
dino_d_11 = ...           # c) hidden_size of DINOv2-small
pooler_is_cls_11 = ...    # d) True or False: pooler_output equals last_hidden_state[:, 0] (try two images)
resize_11 = ...           # e) resize_size of the preprocessing of ResNet-18 (a whole number)
bicubic_11 = ...          # f) the letters of the models whose preprocessing interpolates in BICUBIC:
                          #    (A) ResNet-18, (B) MobileNetV3-small, (C) DINOv2-small, e.g. "AB"'''

SOLUTION_11 = r'''from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights, mobilenet_v3_small, resnet18
from transformers import AutoImageProcessor, AutoModel


def load_backbones_11():
    """The three pre-trained models of the chapter, each with its preprocessing, in eval() mode.

    Returns {"resnet18": (model, preprocess), "mobilenet_v3_small": (model, preprocess),
             "dinov2_small": (model, processor)}:
    - the two torchvision models with their IMAGENET1K_V1 weights (ImageNet head kept), preprocess = weights.transforms();
    - DINOv2-small from the Hugging Face Hub (DINOV2_NAME, revision DINOV2_REVISION): AutoModel and AutoImageProcessor."""
    out = {}
    for name, builder, weights in (("resnet18", resnet18, ResNet18_Weights.IMAGENET1K_V1),
                                   ("mobilenet_v3_small", mobilenet_v3_small, MobileNet_V3_Small_Weights.IMAGENET1K_V1)):
        out[name] = (builder(weights=weights).eval(), weights.transforms())
    with transfer.quiet_hub():                                   # no progress bar in the notebook
        processor = AutoImageProcessor.from_pretrained(DINOV2_NAME, revision=DINOV2_REVISION)
        model = AutoModel.from_pretrained(DINOV2_NAME, revision=DINOV2_REVISION).eval()
    out["dinov2_small"] = (model, processor)
    return out


models_11 = load_backbones_11()
mobilenet_11, mobilenet_prep_11 = models_11["mobilenet_v3_small"]
print(mobilenet_11.classifier)                                   # Linear(576 -> 1024), Hardswish, Dropout, Linear(1024 -> 1000)
dino_11, processor_11 = models_11["dinov2_small"]
with torch.inference_mode():
    out_11 = dino_11(pixel_values=processor_11(images=list(X_TEST[:2]), return_tensors="pt")["pixel_values"])
print(models_11["resnet18"][1])
print(type(processor_11).__name__, processor_11.resample, processor_11.crop_size)

mobilenet_in_11 = mobilenet_11.classifier[0].in_features
mobilenet_mid_11 = mobilenet_11.classifier[3].in_features
dino_d_11 = dino_11.config.hidden_size
pooler_is_cls_11 = bool(torch.allclose(out_11.pooler_output, out_11.last_hidden_state[:, 0]))
resize_11 = models_11["resnet18"][1].resize_size[0]
bicubic_11 = "C"                                                 # BILINEAR for both CNNs, resample=3 (BICUBIC) for DINOv2'''

CHECK_11 = r'''# a) to f): the values you read (each one is checked on its own)
for id_11, value_11 in (("B1.11a", mobilenet_in_11), ("B1.11b", mobilenet_mid_11), ("B1.11c", dino_d_11),
                        ("B1.11d", pooler_is_cls_11), ("B1.11e", resize_11), ("B1.11f", bicubic_11)):
    with wb.attempt(id_11):
        wb.check(id_11, value_11)

# load_backbones_11: compared with the reference models of wb.transfer
with checked("B1.11"):
    from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights
    loaded_11 = load_backbones_11()
    if not returned("B1.11", "load_backbones_11", loaded_11):
        raise StopCheck
    keys_11 = {"resnet18", "mobilenet_v3_small", "dinov2_small"}
    if not isinstance(loaded_11, dict) or set(loaded_11) != keys_11:
        print(f"❌ Ex B1.11 : attendu un dictionnaire aux clés {sorted(keys_11)}, reçu {type(loaded_11).__name__} "
              f"{sorted(loaded_11) if isinstance(loaded_11, dict) else ''}.")
        raise StopCheck
    for name_11 in sorted(keys_11):
        if not (isinstance(loaded_11[name_11], (tuple, list)) and len(loaded_11[name_11]) == 2):
            print(f"❌ Ex B1.11 : loaded['{name_11}'] doit être un couple (modèle, prétraitement).")
            raise StopCheck
    for name_11, weights_11 in (("resnet18", ResNet18_Weights.IMAGENET1K_V1),
                                ("mobilenet_v3_small", MobileNet_V3_Small_Weights.IMAGENET1K_V1)):
        model_11, prep_11 = loaded_11[name_11]
        ref_11 = transfer.load_backbone(name_11).full.state_dict()
        mine_11 = model_11.state_dict()
        same_11 = set(mine_11) == set(ref_11) and all(torch.equal(mine_11[k], ref_11[k]) for k in ref_11)
        verdict("B1.11", same_11, f"{name_11} : les poids IMAGENET1K_V1, tête ImageNet comprise.",
                f"{name_11} : ce ne sont pas les poids IMAGENET1K_V1 avec leur tête ImageNet (autres poids, tête "
                "remplacée, ou poids modifiés ?).")
        verdict("B1.11", not model_11.training, f"{name_11} est en mode eval().",
                f"{name_11} est en mode train() : un modèle torchvision se crée en mode entraînement.")
        verdict("B1.11", str(prep_11) == str(weights_11.transforms()), f"{name_11} : le prétraitement de ses poids.",
                f"{name_11} : attendu le prétraitement de ses poids, reçu {str(prep_11)[:120]!r}.")
    dino_ref_11 = transfer.try_backbone("dinov2_small", "B1.11")
    if dino_ref_11 is not None:
        model_11, processor_11 = loaded_11["dinov2_small"]
        mine_11, ref_11 = model_11.state_dict(), dino_ref_11.full.state_dict()
        same_11 = set(mine_11) == set(ref_11) and all(torch.equal(mine_11[k], ref_11[k]) for k in ref_11)
        verdict("B1.11", same_11 and getattr(getattr(model_11, "config", None), "hidden_size", None) == 384,
                "dinov2_small : le backbone de facebook/dinov2-small, sans tête.",
                "dinov2_small : ce n'est pas le backbone de facebook/dinov2-small chargé par AutoModel.")
        verdict("B1.11", not model_11.training, "dinov2_small est en mode eval().", "dinov2_small est en mode train().")
        crop_11 = getattr(processor_11, "crop_size", None)
        verdict("B1.11", getattr(processor_11, "resample", None) == 3 and getattr(crop_11, "height", None) == 224
                and tuple(getattr(processor_11, "image_mean", ())) == wb.datasets.IMAGENET_MEAN,
                "dinov2_small : son processeur d'images (recadrage 224, interpolation bicubique, statistiques d'ImageNet).",
                f"dinov2_small : attendu le processeur d'images du dépôt (AutoImageProcessor), reçu {type(processor_11).__name__}.")'''

RECORD_11 = r'''wb.record("B1.11a", mobilenet_in_11, mistakes={
    "c'est la taille entre les deux couches denses : on demande l'entrée de classifier": 1024,
    "c'est le nombre de sorties de la tête ImageNet": 1000,
    "960, c'est MobileNetV3-large : relis le nom du modèle": 960})
wb.record("B1.11b", mobilenet_mid_11, mistakes={
    "c'est la taille à l'entrée de classifier : on demande celle entre ses deux couches denses": 576,
    "c'est le nombre de sorties de la tête ImageNet": 1000,
    "1 280, c'est MobileNetV3-large : relis le nom du modèle": 1280})
wb.record("B1.11c", dino_d_11, mistakes={
    "768, c'est DINOv2-base : relis le nom du dépôt": 768,
    "257 est un nombre de tokens, pas la taille de chacun": 257,
    "c'est la taille cachée du MLP de chaque bloc : lis hidden_size dans la configuration": 1536})
wb.record("B1.11d", pooler_is_cls_11, mistakes={
    "compare les deux tenseurs avec torch.allclose, sur une même passe avant de DINOv2": False})
wb.record("B1.11e", resize_11, mistakes={
    "224 est la taille du recadrage (crop_size)": 224,
    "232 est le redimensionnement d'autres poids (encadré 🧮 de la fiche) : lis ceux de ResNet-18": 232})
wb.record("B1.11f", bicubic_11, mistakes={
    "print(preprocess) affiche l'interpolation des deux CNN : relis-la": "ABC",
    "ResNet-18 a-t-il la même interpolation que DINOv2 ? relis print(preprocess)": "AC",
    "MobileNetV3-small a-t-il la même interpolation que DINOv2 ? relis print(preprocess)": "BC",
    "relis l'interpolation des deux CNN, puis le champ resample du processeur de DINOv2": "AB",
    "relis l'interpolation de ResNet-18, puis le champ resample du processeur de DINOv2": "A",
    "relis l'interpolation de MobileNetV3-small, puis le champ resample du processeur de DINOv2": "B"})'''

TODO_12 = r'''probe32_12 = ...   # a) the linear probe accuracy on the embeddings of the images at 32 x 32 (NOT resized):
                   #    "A" below 30 %, "B" from 30 to 70 %, "C" above 70 %
top5_12 = ...      # b) at 32 x 32, the share of the test images whose predicted ImageNet class is one of the 5 most
                   #    frequent predicted classes: "A" below 30 %, "B" from 30 to 70 %, "C" above 70 %'''

EXPERIMENT_12 = r'''with checked("B1.12"):
    rows_12 = []
    for size_12 in (32, SIZE):
        E_train_12 = reference_embeddings(X_TRAIN, size_12, "train")
        E_test_12 = reference_embeddings(X_TEST, size_12, "test")
        acc_12 = reference_probe(E_train_12, Y_TRAIN, E_test_12, Y_TEST)
        with torch.inference_mode():
            imagenet_12 = RESNET.full.fc(torch.from_numpy(E_test_12)).argmax(1).numpy()   # the ImageNet head
        names_12, counts_12 = np.unique(imagenet_12, return_counts=True)
        top_12 = np.argsort(-counts_12, kind="stable")[:5]
        share_12 = counts_12[top_12].sum() / len(imagenet_12)
        if size_12 == 32:
            acc32_12, share32_12 = acc_12, share_12          # what the predictions are about
        print(f"{size_12:>3} pixels : linear probe {pct(acc_12)} ; {len(names_12)} classes ImageNet différentes prédites "
              f"pour {len(imagenet_12)} images ; les 5 plus fréquentes ({', '.join(RESNET.categories[names_12[k]] for k in top_12)}) "
              f"couvrent {pct(share_12)} des images.")
    print(f"(le hasard : 10 % ; linear probe entraîné sur {len(X_TRAIN)} images, mesuré sur {len(X_TEST)})")
    wb.check("B1.12a", probe32_12)
    wb.check("B1.12b", top5_12)'''

TODO_13 = r'''def make_backbone_13():
    """Your ResNet-18 of B1.11 turned into a backbone: IMAGENET1K_V1 weights, fc replaced by nn.Identity(), eval()."""
    raise NotImplementedError("make_backbone_13")


def embed_13(backbone, images, size, batch_size=64):
    """Frozen embeddings of CIFAR-10 images: a float32 NumPy array (N, d).

    backbone: a network whose output is the embedding, in eval() mode; images: uint8 (N, 32, 32, 3), left unchanged;
    size: the side of the resized images. By mini-batches of batch_size, without gradient: pixels in [0, 1],
    channels first, resized to size x size (bilinear), normalised with the ImageNet statistics."""
    raise NotImplementedError("embed_13")


def probe_13(E_train, y_train, E_test, y_test, C=1.0):
    """Test accuracy (a float) of a linear probe: StandardScaler, then LogisticRegression(C=C, max_iter=2000)."""
    raise NotImplementedError("probe_13")


def knn_13(E_train, y_train, E_test, y_test, k=10):
    """Test accuracy (a float) of the k nearest neighbours for the cosine similarity."""
    raise NotImplementedError("knn_13")'''

SOLUTION_13 = r'''from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import ResNet18_Weights, resnet18

MEAN_13 = torch.tensor(wb.datasets.IMAGENET_MEAN).view(1, 3, 1, 1)
STD_13 = torch.tensor(wb.datasets.IMAGENET_STD).view(1, 3, 1, 1)


def make_backbone_13():
    """Your ResNet-18 of B1.11 turned into a backbone: IMAGENET1K_V1 weights, fc replaced by nn.Identity(), eval()."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()                                  # phi(x): the 512 values after the global average pooling
    return model.eval()


def embed_13(backbone, images, size, batch_size=64):
    """Frozen embeddings of CIFAR-10 images: a float32 NumPy array (N, d).

    backbone: a network whose output is the embedding, in eval() mode; images: uint8 (N, 32, 32, 3), left unchanged;
    size: the side of the resized images. By mini-batches of batch_size, without gradient: pixels in [0, 1],
    channels first, resized to size x size (bilinear), normalised with the ImageNet statistics."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            x = torch.from_numpy(images[i:i + batch_size]).permute(0, 3, 1, 2).float() / 255   # NHWC -> NCHW, [0, 1]
            if size != x.shape[-1]:
                x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            out.append(backbone((x - MEAN_13) / STD_13))
    return torch.cat(out).numpy()


def probe_13(E_train, y_train, E_test, y_test, C=1.0):
    """Test accuracy (a float) of a linear probe: StandardScaler, then LogisticRegression(C=C, max_iter=2000)."""
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    return float(probe.fit(E_train, y_train).score(E_test, y_test))


def knn_13(E_train, y_train, E_test, y_test, k=10):
    """Test accuracy (a float) of the k nearest neighbours for the cosine similarity."""
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
    return float(knn.fit(E_train, y_train).score(E_test, y_test))'''

CHECK_13 = r'''with checked("B1.13"):
    backbone_13 = make_backbone_13()
    if not returned("B1.13", "make_backbone_13", backbone_13):
        raise StopCheck
    verdict("B1.13", not backbone_13.training, "le backbone est en mode eval().",
            "le backbone est en mode train() : ses batchnorms normaliseraient avec les statistiques de chaque mini-batch.")
    if backbone_13.training:
        print("⏳ Ex B1.13 : les embeddings se vérifient sur un backbone en mode eval() : corrige d'abord make_backbone_13.")
        raise StopCheck
    images_13 = X_TEST[:16].copy()
    E_13 = embed_13(backbone_13, images_13, SIZE)
    if not returned("B1.13", "embed_13", E_13):
        raise StopCheck
    verdict("B1.13", np.array_equal(images_13, X_TEST[:16]), "embed_13 laisse les images intactes.",
            "embed_13 a modifié les images reçues : travaille sur une copie convertie.")
    if not isinstance(E_13, np.ndarray):
        print(f"❌ Ex B1.13 : embed_13 doit rendre un tableau NumPy, reçu {type(E_13).__name__}"
              + (" (convertis avec .numpy())." if torch.is_tensor(E_13) else "."))
        raise StopCheck
    want_13 = RESNET.embed(X_TEST[:16], SIZE)
    if E_13.shape != want_13.shape:
        print(f"❌ Ex B1.13 : embed_13(backbone, X_TEST[:16], SIZE) : attendu la forme {want_13.shape}, reçu {E_13.shape}.")
        raise StopCheck
    if not np.allclose(E_13, want_13, rtol=1e-3, atol=1e-3):
        variants_13 = {   # what a frequent slip gives, to say where to look
            "sans la normalisation d'ImageNet": transfer.to_input(X_TEST[:16], SIZE, (0, 0, 0), (1, 1, 1)),
            "avec une interpolation bicubique": transfer.to_input(X_TEST[:16], SIZE, resample="bicubic"),
            "sans agrandir les images": transfer.to_input(X_TEST[:16], None),
        }
        with torch.inference_mode():
            hit_13 = [k for k, x in variants_13.items() if np.allclose(E_13, RESNET.model(x).numpy(), atol=1e-3)]
        print("❌ Ex B1.13 : embed_13 ne rend pas les embeddings du contrat"
              + (f" : tes valeurs sont celles d'images préparées {hit_13[0]}." if hit_13 else
                 " : vérifie l'ordre des axes, la division par 255, l'agrandissement à size × size et la normalisation."))
        raise StopCheck
    verdict("B1.13", E_13.dtype == np.float32, "embed_13 rend les embeddings attendus, en float32.",
            f"embed_13 rend du {E_13.dtype} au lieu de float32.")
    E_small_13 = embed_13(backbone_13, X_TEST[:16].copy(), SIZE, batch_size=5)
    verdict("B1.13", isinstance(E_small_13, np.ndarray) and np.allclose(E_small_13, E_13, atol=1e-4),
            "l'embedding d'une image ne dépend pas des images de son mini-batch.",
            "avec batch_size=5, les embeddings changent : le backbone est-il en mode eval(), toutes les images "
            "sont-elles rendues ?")

with checked("B1.13"):
    # the probes on the cached embeddings of the reference backbone (the same as yours, computed once)
    E_train_13 = reference_embeddings(X_TRAIN, SIZE, "train")
    E_test_13 = reference_embeddings(X_TEST, SIZE, "test")
    for name_13, fn_13, kwargs_13, want_13 in (
            ("probe_13", probe_13, {}, reference_probe(E_train_13, Y_TRAIN, E_test_13, Y_TEST)),
            ("probe_13 avec C=0,01", probe_13, {"C": 0.01}, reference_probe(E_train_13, Y_TRAIN, E_test_13, Y_TEST, C=0.01)),
            ("knn_13", knn_13, {}, None), ("knn_13 avec k=1", knn_13, {"k": 1}, None)):
        if want_13 is None:
            from sklearn.neighbors import KNeighborsClassifier
            want_13 = float(KNeighborsClassifier(n_neighbors=kwargs_13.get("k", 10), metric="cosine")
                            .fit(E_train_13, Y_TRAIN).score(E_test_13, Y_TEST))
        got_13 = fn_13(E_train_13.copy(), Y_TRAIN.copy(), E_test_13.copy(), Y_TEST.copy(), **kwargs_13)
        if not returned("B1.13", name_13, got_13):
            continue
        if isinstance(got_13, bool) or not isinstance(got_13, (float, np.floating)) or not 0 <= got_13 <= 1:
            print(f"❌ Ex B1.13 : {name_13} doit rendre une accuracy (un float entre 0 et 1), reçu {got_13!r}.")
            continue
        verdict("B1.13", abs(got_13 - want_13) < 0.003, f"{name_13} : {pct(got_13)} sur les {len(Y_TEST)} images de test.",
                f"{name_13} : {pct(got_13)}, attendu {pct(want_13)} : relis le contrat (standardisation, C, "
                "similarité cosinus, k).")'''

EXPERIMENT_13 = r'''# Choose C and k on the VALIDATION images (never on the test), then measure the chosen pair once on the test
with checked("B1.13"):
    E_val_13 = reference_embeddings(X_VAL, SIZE, "val")
    E_train_13 = reference_embeddings(X_TRAIN, SIZE, "train")
    E_test_13 = reference_embeddings(X_TEST, SIZE, "test")
    val_probe_13 = {C: probe_13(E_train_13, Y_TRAIN, E_val_13, Y_VAL, C=C) for C in (0.01, 0.1, 1.0)}
    val_knn_13 = {k: knn_13(E_train_13, Y_TRAIN, E_val_13, Y_VAL, k=k) for k in (1, 5, 10, 25)}
    print("validation, linear probe :", " ; ".join(f"C = {fr(C, 2)} : {pct(a)}" for C, a in val_probe_13.items()))
    print("validation, k-NN cosinus :", " ; ".join(f"k = {k} : {pct(a)}" for k, a in val_knn_13.items()))
    best_C_13 = max(val_probe_13, key=val_probe_13.get)
    best_k_13 = max(val_knn_13, key=val_knn_13.get)
    print(f"test : linear probe (C = {fr(best_C_13, 2)}) {pct(probe_13(E_train_13, Y_TRAIN, E_test_13, Y_TEST, C=best_C_13))} ; "
          f"k-NN (k = {best_k_13}) {pct(knn_13(E_train_13, Y_TRAIN, E_test_13, Y_TEST, k=best_k_13))}")'''

TODO_14 = r'''def resolution_sweep_14(backbone, sizes, train, test, repeats=3):
    """For each size of `sizes`, in that order, a dict {"size": size, "accuracy": float, "ms_per_image": float}.

    train and test are pairs (images uint8 (N, 32, 32, 3), labels). accuracy: probe_13 on the embeddings of embed_13
    at that size; ms_per_image: the time of embed_13 on the first 64 test images, the SMALLEST of `repeats`
    measures, divided by 64, in milliseconds."""
    raise NotImplementedError("resolution_sweep_14")'''

SOLUTION_14 = r'''def resolution_sweep_14(backbone, sizes, train, test, repeats=3):
    """For each size of `sizes`, in that order, a dict {"size": size, "accuracy": float, "ms_per_image": float}.

    train and test are pairs (images uint8 (N, 32, 32, 3), labels). accuracy: probe_13 on the embeddings of embed_13
    at that size; ms_per_image: the time of embed_13 on the first 64 test images, the SMALLEST of `repeats`
    measures, divided by 64, in milliseconds."""
    (X_tr, y_tr), (X_te, y_te) = train, test
    rows = []
    for size in sizes:
        accuracy = probe_13(embed_13(backbone, X_tr, size), y_tr, embed_13(backbone, X_te, size), y_te)
        batch = X_te[:64]
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            embed_13(backbone, batch, size)
            times.append(time.perf_counter() - start)
        rows.append({"size": size, "accuracy": accuracy, "ms_per_image": 1000 * min(times) / len(batch)})
    return rows'''

CHECK_14 = r'''class SlowFirstCall_14(nn.Module):
    """A probe around a backbone: the first call at each image size waits 0.5 s more (a cold start); it also times
    its other calls, image by image."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.seen, self.fast_ms = inner, set(), {}

    def forward(self, x):
        if x.shape[-1] not in self.seen:
            self.seen.add(x.shape[-1])
            time.sleep(0.5)
            return self.inner(x)
        start = time.perf_counter()
        out = self.inner(x)
        ms = 1000 * (time.perf_counter() - start) / len(x)
        self.fast_ms[x.shape[-1]] = min(ms, self.fast_ms.get(x.shape[-1], ms))
        return out


with checked("B1.14"):
    small_tr_14 = (X_TRAIN[nested(10)], Y_TRAIN[nested(10)])
    small_te_14 = (X_TEST[nested(10, "test")], Y_TEST[nested(10, "test")])
    probe_net_14 = SlowFirstCall_14(RESNET.model)
    rows_14 = resolution_sweep_14(probe_net_14, [48, 32], small_tr_14, small_te_14, repeats=3)
    if not returned("B1.14", "resolution_sweep_14", rows_14):
        raise StopCheck
    ok_14 = (isinstance(rows_14, list) and len(rows_14) == 2 and all(isinstance(r, dict) for r in rows_14)
             and all({"size", "accuracy", "ms_per_image"} <= set(r) for r in rows_14))
    if not ok_14:
        print('❌ Ex B1.14 : attendu une liste de deux dictionnaires {"size", "accuracy", "ms_per_image"} pour deux '
              f"tailles, reçu {type(rows_14).__name__} {rows_14!r:.200}.")
        raise StopCheck
    verdict("B1.14", [r["size"] for r in rows_14] == [48, 32], "une ligne par taille, dans l'ordre reçu.",
            f"tailles rendues {[r['size'] for r in rows_14]}, attendu [48, 32] (l'ordre reçu).")
    for r_14 in rows_14:
        want_14 = reference_probe(RESNET.embed(small_tr_14[0], r_14["size"]), small_tr_14[1],
                                  RESNET.embed(small_te_14[0], r_14["size"]), small_te_14[1])
        acc_ok_14 = isinstance(r_14["accuracy"], (float, np.floating)) and abs(float(r_14["accuracy"]) - want_14) < 0.011
        got_text_14 = (pct(float(r_14["accuracy"])) if isinstance(r_14["accuracy"], (float, np.floating))
                       else f"{r_14['accuracy']!r:.40}")
        verdict("B1.14", acc_ok_14,
                f"{r_14['size']} pixels : accuracy {got_text_14}, comme le linear probe de référence.",
                f"{r_14['size']} pixels : accuracy {got_text_14}, attendu {pct(want_14)} (probe_13 sur les embeddings de "
                "embed_13 à cette taille ; si la vérification de B1.13 n'est pas toute en ✅, corrige d'abord embed_13).")
    for r_14 in rows_14:
        ms_14, fast_14 = float(r_14["ms_per_image"]), probe_net_14.fast_ms.get(r_14["size"])
        if fast_14 is None:
            print(f"❌ Ex B1.14 : {r_14['size']} pixels : le backbone n'a été appelé qu'une fois à cette taille : "
                  "mesure plusieurs fois.")
            continue
        verdict("B1.14", 0.5 * fast_14 <= ms_14 <= 1.5 * fast_14 + 1.0,
                f"{r_14['size']} pixels : {fr(ms_14, 2)} ms par image ; le démarrage lent du premier appel n'est pas compté.",
                f"{r_14['size']} pixels : {fr(ms_14, 4)} ms par image, alors qu'une passe chaude de ce backbone prend "
                f"{fr(fast_14, 2)} ms par image et que le premier appel à chaque taille dure ici 0,5 s de plus : garde "
                "la plus petite de plusieurs mesures, en millisecondes par image.")'''


EXPERIMENT_14 = r'''SWEEP_SIZES = (32, 64, 96, 128, 160, 224)
SWEEP_PER_CLASS = 30 if FAST_MODE else 200     # train and test images per class of the sweep
with checked("B1.14"):
    need("B1.14", "resolution_sweep_14", "make_backbone_13")
    tr_14, te_14 = nested(SWEEP_PER_CLASS), nested(SWEEP_PER_CLASS, "test")
    sweep_14 = resolution_sweep_14(make_backbone_13(), SWEEP_SIZES, (X_TRAIN[tr_14], Y_TRAIN[tr_14]),
                                   (X_TEST[te_14], Y_TEST[te_14]))
    print(f"{'pixels':>6} {'accuracy':>9} {'ms par image':>13}")
    for r_14 in sweep_14:
        print(f"{r_14['size']:>6} {pct(r_14['accuracy']):>9} {fr(r_14['ms_per_image'], 2):>13}")
    acc_14 = np.array([r["accuracy"] for r in sweep_14])
    ms_14 = np.array([r["ms_per_image"] for r in sweep_14])
    fig_14, axes_14 = plt.subplots(1, 2, figsize=(10, 3.6))
    axes_14[0].plot(SWEEP_SIZES, acc_14, "o-")
    axes_14[0].set(xlabel="côté des images (pixels)", ylabel="accuracy du linear probe", title="Accuracy selon la résolution")
    axes_14[1].plot(ms_14, acc_14, "o-")
    for s_14, m_14, a_14 in zip(SWEEP_SIZES, ms_14, acc_14):
        axes_14[1].annotate(str(s_14), (m_14, a_14), textcoords="offset points", xytext=(4, -10), fontsize=8)
    axes_14[1].set(xscale="log", xlabel="temps par image (ms, échelle log)", ylabel="accuracy du linear probe",
                   title="Accuracy contre coût")
    plt.tight_layout()
    plt.show()
    verdict("B1.14", acc_14[-1] - acc_14[0] > 0.1 and ms_14[-1] > ms_14[1],
            "l'accuracy et le temps montent avec la résolution.",
            "ni l'accuracy ni le temps ne montent avec la résolution : relis ton code avant de conclure.")'''

GIVEN_15 = r'''# Six projections of the same 600 test images (60 per class): PCA and UMAP of (A) the raw pixels, (B) the embeddings
# of ResNet-18 (SIZE pixels) and (C) those of DINOv2-small (DINO_SIZE pixels); one colour per class
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

wb.ensure("umap-learn")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")        # umap imports tqdm, which warns about Jupyter widgets
    import umap

DINO = transfer.try_backbone("dinov2_small", "B1.15")
idx_15 = nested(60, "test")
y_15 = Y_TEST[idx_15]
REPS_15 = {"(A) pixels bruts": X_TEST[idx_15].reshape(len(idx_15), -1) / 255.0,
           "(B) ResNet-18": reference_embeddings(X_TEST, SIZE, "test")[idx_15]}
if DINO is not None:   # the embeddings of the whole X_TEST, computed once (≈ 1 min) and reused by parts C and D
    DINO_TEST = transfer.cached_embeddings(DINO, X_TEST, size=DINO_SIZE, subset="test", verbose=False)
    REPS_15["(C) DINOv2-small"] = DINO_TEST[idx_15]
PROJ_15 = {}
for name_15, E_15 in REPS_15.items():
    Z_15 = StandardScaler().fit_transform(E_15)
    PROJ_15[name_15] = {"PCA": PCA(2, svd_solver="full").fit_transform(Z_15),
                        "UMAP": umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, n_jobs=1).fit_transform(Z_15)}
fig_15, axes_15 = plt.subplots(2, len(PROJ_15), figsize=(4.2 * len(PROJ_15), 8.2), squeeze=False)
colors_15 = plt.cm.tab10(np.arange(10))
for j_15, (name_15, proj_15) in enumerate(PROJ_15.items()):
    for i_15, method_15 in enumerate(("PCA", "UMAP")):
        ax_15 = axes_15[i_15, j_15]
        for c_15 in range(10):
            pts_15 = proj_15[method_15][y_15 == c_15]
            ax_15.scatter(pts_15[:, 0], pts_15[:, 1], s=7, color=colors_15[c_15], label=CLASSES[c_15])
        ax_15.set_title(f"{name_15} — {method_15}", fontsize=10)
        ax_15.set_xticks([])
        ax_15.set_yticks([])
axes_15[0, -1].legend(fontsize=7, markerscale=2, loc="upper left", bbox_to_anchor=(1.0, 1.0))
plt.tight_layout()
plt.show()'''

TODO_15 = r'''separated_15 = ...       # a) the letter of the representation whose UMAP shows the best-separated groups: "A", "B" or "C"
pixel_classes_15 = ...   # b) True or False: the groups seen in the UMAP of the raw pixels (A) are classes
vehicles_15 = ...        # c) True or False: in the UMAP of (B), the four vehicles (airplane, automobile, ship, truck)
                         #    form a region apart from the six animals
pca_says_15 = ...        # d) True or False: the PCA of (B) mixes the classes, so a linear classifier on these
                         #    embeddings cannot do much better than chance'''

CHECK_15 = r'''for id_15, value_15 in (("B1.15a", separated_15), ("B1.15b", pixel_classes_15), ("B1.15c", vehicles_15), ("B1.15d", pca_says_15)):
    with wb.attempt(id_15):
        wb.check(id_15, value_15)'''

MEASURES_15 = r'''if not filled(separated_15, pixel_classes_15, vehicles_15, pca_says_15):
    print("⏳ Ex B1.15 : les mesures s'affichent une fois tes quatre réponses écrites.")
else:
    # what the figure was showing, measured: the accuracy of the 10 nearest neighbours IN the plane of each projection
    # (5-fold cross-validation), and the share of images put in the right family (vehicles or animals)
    from sklearn.model_selection import cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    vehicle_15 = np.isin(y_15, [0, 1, 8, 9])
    for name_15, proj_15 in PROJ_15.items():
        line_15 = []
        for method_15 in ("PCA", "UMAP"):
            pred_15 = cross_val_predict(KNeighborsClassifier(10), proj_15[method_15], y_15, cv=5)
            family_15 = np.mean(np.isin(pred_15, [0, 1, 8, 9]) == vehicle_15)
            line_15.append(f"{method_15} : 10-NN dans le plan {pct(np.mean(pred_15 == y_15), 0)}, bonne famille {pct(family_15, 0)}")
        print(f"{name_15} — " + " ; ".join(line_15))
    print("(le hasard : 10 % pour la classe ; le linear probe de B1.13, sur les 512 dimensions de (B) : plus de 70 %)")'''

GIVEN_16 = r'''# Two datasets for the probes, block by block: CIFAR-10 (close to ImageNet) and Fashion-MNIST (far: grayscale clothes)
from wb.transfer import RESNET_BLOCKS, to_input   # to_input(images, size): what embed_13 does, grayscale accepted

BLOCK_PER_CLASS = 50 if FAST_MODE else 300          # train and test images per class
XC_TR_16, YC_TR_16 = X_TRAIN[nested(BLOCK_PER_CLASS)], Y_TRAIN[nested(BLOCK_PER_CLASS)]
XC_TE_16, YC_TE_16 = X_TEST[nested(BLOCK_PER_CLASS, "test")], Y_TEST[nested(BLOCK_PER_CLASS, "test")]
XF_TR_16, YF_TR_16 = wb.datasets.load_fashion_mnist_subset(BLOCK_PER_CLASS, "train")   # uint8 (N, 28, 28)
XF_TE_16, YF_TE_16 = wb.datasets.load_fashion_mnist_subset(BLOCK_PER_CLASS, "test")
print("blocs :", RESNET_BLOCKS, "; to_input(XF_TR_16[:2], SIZE).shape =", tuple(to_input(XF_TR_16[:2], SIZE).shape))'''

TODO_16 = r'''def block_embeddings_16(model, images, size, blocks=RESNET_BLOCKS, batch_size=64):
    """{block: float32 NumPy array (N, C)}: the global average pooling of the output of each block of `blocks`.

    model: a torchvision ResNet-18 in eval() mode (its head is not used); images: uint8, in colour (N, H, W, 3) or
    grayscale (N, H, W), each mini-batch prepared by to_input(batch, size); "stem" is the output of model.maxpool.
    ONE forward pass per mini-batch for all the blocks, without gradient."""
    raise NotImplementedError("block_embeddings_16")


def probe_by_block_16(model, train, test, size, blocks=RESNET_BLOCKS):
    """{block: test accuracy of probe_13 on the embeddings of that block}; train and test are pairs (images, labels)."""
    raise NotImplementedError("probe_by_block_16")'''

SOLUTION_16 = r'''from torchvision.models.feature_extraction import create_feature_extractor

STEM_NODE_16 = "maxpool"


def block_embeddings_16(model, images, size, blocks=RESNET_BLOCKS, batch_size=64):
    """{block: float32 NumPy array (N, C)}: the global average pooling of the output of each block of `blocks`.

    model: a torchvision ResNet-18 in eval() mode (its head is not used); images: uint8, in colour (N, H, W, 3) or
    grayscale (N, H, W), each mini-batch prepared by to_input(batch, size); "stem" is the output of model.maxpool.
    ONE forward pass per mini-batch for all the blocks, without gradient."""
    nodes = {(STEM_NODE_16 if b == "stem" else b): b for b in blocks}
    extractor = create_feature_extractor(model, return_nodes=nodes)
    parts = {b: [] for b in blocks}
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            maps = extractor(to_input(images[i:i + batch_size], size))
            for b in blocks:
                parts[b].append(maps[b].mean(dim=(2, 3)))       # global average pooling: one value per channel
    return {b: torch.cat(parts[b]).numpy() for b in blocks}


def probe_by_block_16(model, train, test, size, blocks=RESNET_BLOCKS):
    """{block: test accuracy of probe_13 on the embeddings of that block}; train and test are pairs (images, labels)."""
    E_tr = block_embeddings_16(model, train[0], size, blocks)
    E_te = block_embeddings_16(model, test[0], size, blocks)
    return {b: probe_13(E_tr[b], train[1], E_te[b], test[1]) for b in blocks}'''

CHECK_16 = r'''with checked("B1.16"):
    calls_16, grad_16 = [], []
    net_16 = copy.deepcopy(RESNET.full).requires_grad_(True).eval()   # trainable, like the network of the experiment
    def count_16(module, inputs, output):            # notes each pass and its gradient mode (returns None: output kept)
        calls_16.append(output.shape[0])
        grad_16.append(torch.is_grad_enabled())

    hook_16 = net_16.conv1.register_forward_hook(count_16)
    try:
        for name_16, sample_16 in (("CIFAR-10", X_TEST[:6].copy()), ("Fashion-MNIST", XF_TE_16[:6].copy())):
            want_16 = RESNET.embed_blocks(sample_16, 64, batch_size=4)
            calls_16.clear()                             # count the passes of YOUR function only
            grad_16.clear()
            try:
                got_16 = block_embeddings_16(net_16, sample_16, 64, batch_size=4)
            except RuntimeError as exc_16:
                if "requires grad" not in str(exc_16):
                    raise
                got_16, grad_16 = None, [True]           # numpy() refused an output that requires a gradient
            passes_16 = list(calls_16)
            if any(grad_16):
                print(f"❌ Ex B1.16 : {name_16} : les passes avant se font avec le calcul du gradient : le contrat demande "
                      "« sans gradient » (torch.no_grad() ou torch.inference_mode() autour de la boucle).")
                raise StopCheck
            if not returned("B1.16", "block_embeddings_16", got_16):
                raise StopCheck
            if not isinstance(got_16, dict) or set(got_16) != set(RESNET_BLOCKS):
                print(f"❌ Ex B1.16 : attendu un dictionnaire aux clés {list(RESNET_BLOCKS)}, reçu "
                      f"{sorted(got_16) if isinstance(got_16, dict) else type(got_16).__name__}.")
                raise StopCheck
            ok_16 = all(same("B1.16", f"{name_16}, bloc {b}", got_16[b], want_16[b], rtol=1e-4, atol=1e-4)
                        for b in RESNET_BLOCKS)
            verdict("B1.16", passes_16 == [4, 2], f"{name_16} : une seule passe avant par mini-batch pour les cinq blocs.",
                    f"{name_16} : {len(passes_16)} passes dans conv1 pour 6 images en mini-batches de 4 ({passes_16}) : "
                    "attendu une passe par mini-batch, tous les blocs à la fois.")
    finally:
        hook_16.remove()
    tr_16, te_16 = nested(10), nested(10, "test")
    probes_16 = probe_by_block_16(net_16, (X_TRAIN[tr_16], Y_TRAIN[tr_16]), (X_TEST[te_16], Y_TEST[te_16]), 64,
                                  blocks=("stem", "layer4"))
    if not returned("B1.16", "probe_by_block_16", probes_16):
        raise StopCheck
    if not isinstance(probes_16, dict) or set(probes_16) != {"stem", "layer4"}:
        print(f"❌ Ex B1.16 : probe_by_block_16(..., blocks=('stem', 'layer4')) doit rendre un dictionnaire à ces deux "
              f"clés, reçu {probes_16!r:.120}.")
        raise StopCheck
    for b_16 in ("stem", "layer4"):
        want_16 = reference_probe(RESNET.embed(X_TRAIN[tr_16], 64, b_16), Y_TRAIN[tr_16],
                                  RESNET.embed(X_TEST[te_16], 64, b_16), Y_TEST[te_16])
        verdict("B1.16", abs(float(probes_16[b_16]) - want_16) < 0.011,
                f"probe_by_block_16, bloc {b_16} : {pct(float(probes_16[b_16]))}, comme la référence.",
                f"probe_by_block_16, bloc {b_16} : "
                + (pct(float(probes_16[b_16])) if isinstance(probes_16[b_16], (float, np.floating)) else repr(probes_16[b_16]))
                + f", attendu {pct(want_16)}.")'''

EXPERIMENT_16 = r'''with checked("B1.16"):
    need("B1.16", "probe_by_block_16")
    model_16 = make_backbone_13()
    try:
        results_16 = {"CIFAR-10": probe_by_block_16(model_16, (XC_TR_16, YC_TR_16), (XC_TE_16, YC_TE_16), SIZE),
                      "Fashion-MNIST": probe_by_block_16(model_16, (XF_TR_16, YF_TR_16), (XF_TE_16, YF_TE_16), SIZE)}
    except NotImplementedError:
        raise
    except Exception as exc_16:                       # the learner's code: one readable line, then the cell stops
        print(f"❌ Ex B1.16 : le sondage s'arrête sur une erreur de ton code ({type(exc_16).__name__} : {str(exc_16)[:120]}) ; "
              "fais d'abord passer la cellule de vérification ci-dessus (« sans gradient », formes, une passe par mini-batch).")
        raise StopCheck
    print(f"{'bloc':>8} " + " ".join(f"{name:>14}" for name in results_16))
    for b_16 in RESNET_BLOCKS:
        print(f"{b_16:>8} " + " ".join(f"{pct(results_16[name][b_16]):>14}" for name in results_16))
    plt.figure(figsize=(7, 3.8))
    for name_16, accs_16 in results_16.items():
        plt.plot(list(RESNET_BLOCKS), [accs_16[b] for b in RESNET_BLOCKS], "o-", label=name_16)
    plt.ylabel("accuracy du linear probe (test)")
    plt.xlabel("bloc sondé (sortie, pooling moyen global)")
    plt.title(f"Linear probe bloc par bloc (ResNet-18 gelé, {BLOCK_PER_CLASS} images par classe)", fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.show()'''

# --- Part B -----------------------------------------------------------------------------------------------------------
GIVEN_B = r'''# The data and the helpers of part B: fine-tuning ResNet-18 on CIFAR-10
from wb.transfer import to_input

FT_PER_CLASS = 50 if FAST_MODE else 1000     # training images per class of the fine-tunings (nested in X_TRAIN)
FT_EPOCHS = 3 if FAST_MODE else 10
XT_B, YT_B = X_TRAIN[nested(FT_PER_CLASS)], Y_TRAIN[nested(FT_PER_CLASS)]
IMAGENET_RESNET18 = RESNET.full.state_dict()       # the pre-trained weights, ImageNet head included (for the checks)


def batches(X, y, batch_size, seed):
    """Shuffled mini-batches (x, y) of uint8 images X: x prepared by to_input(..., SIZE) (normalised), both on DEVICE.
    The order depends on `seed` only."""
    order = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).numpy()
    for i in range(0, len(X), batch_size):
        idx = order[i:i + batch_size]
        yield to_input(X[idx], SIZE).to(DEVICE), torch.from_numpy(y[idx]).to(DEVICE)


def evaluate(model, X, y, batch_size=128):
    """Accuracy of `model` on uint8 images X at SIZE pixels, in eval() mode, without gradient (the model stays in
    eval() mode afterwards)."""
    model.eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(X), batch_size):
            pred = model(to_input(X[i:i + batch_size], SIZE).to(DEVICE)).argmax(1).cpu().numpy()
            correct += int((pred == y[i:i + batch_size]).sum())
    return correct / len(X)


def changed(a, b):
    """True when two tensors differ."""
    return not torch.equal(a.detach().cpu(), b.detach().cpu())


print(f"fine-tuning : {len(XT_B)} images d'entraînement ({FT_PER_CLASS} par classe), {len(X_VAL)} de validation, "
      f"{FT_EPOCHS} epochs au plus, {SIZE} pixels")'''

TODO_17 = r'''def param_groups_17(modules, head_lr, gamma, weight_decay=0.01):
    """Parameter groups for AdamW. modules: a list of modules from the head DOWN (e.g. [model.fc, model.layer4]); the
    k-th one gets the learning rate head_lr * gamma**k. Each module gives (at most) two dicts {"params", "lr",
    "weight_decay"}: its parameters of dimension 2 or more with weight_decay, the others (biases, batchnorm parameters)
    with 0. Only the parameters that require a gradient; no empty group."""
    raise NotImplementedError("param_groups_17")


def make_partial_17(num_classes=10):
    """ResNet-18 IMAGENET1K_V1 with a new head nn.Linear(512, num_classes); every parameter frozen except those of
    layer4 and of the head. On DEVICE."""
    raise NotImplementedError("make_partial_17")


def freeze_batchnorm_17(model):
    """Put every batchnorm of `model` in eval() mode (the other modules keep their mode)."""
    raise NotImplementedError("freeze_batchnorm_17")


def train_partial_17(model, X, y, epochs, head_lr, gamma, batch_size=32, seed=0):
    """Fine-tunes the model of make_partial_17 on (X, y) and returns the mean training loss of each epoch (floats)."""
    raise NotImplementedError("train_partial_17")'''

SOLUTION_17 = r'''from torchvision.models import ResNet18_Weights, resnet18


def param_groups_17(modules, head_lr, gamma, weight_decay=0.01):
    """Parameter groups for AdamW. modules: a list of modules from the head DOWN (e.g. [model.fc, model.layer4]); the
    k-th one gets the learning rate head_lr * gamma**k. Each module gives (at most) two dicts {"params", "lr",
    "weight_decay"}: its parameters of dimension 2 or more with weight_decay, the others (biases, batchnorm parameters)
    with 0. Only the parameters that require a gradient; no empty group."""
    groups = []
    for k, module in enumerate(modules):
        lr = head_lr * gamma ** k
        params = [p for p in module.parameters() if p.requires_grad]
        decay = [p for p in params if p.ndim >= 2]                 # weights of the convolutions and dense layers
        no_decay = [p for p in params if p.ndim < 2]               # biases, gamma and beta of the batchnorms
        groups += [{"params": ps, "lr": lr, "weight_decay": wd}
                   for ps, wd in ((decay, weight_decay), (no_decay, 0.0)) if ps]
    return groups


def make_partial_17(num_classes=10):
    """ResNet-18 IMAGENET1K_V1 with a new head nn.Linear(512, num_classes); every parameter frozen except those of
    layer4 and of the head. On DEVICE."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)       # the new head, BEFORE the optimizer
    for p in model.parameters():
        p.requires_grad_(False)
    for module in (model.layer4, model.fc):
        for p in module.parameters():
            p.requires_grad_(True)
    return model.to(DEVICE)


def freeze_batchnorm_17(model):
    """Put every batchnorm of `model` in eval() mode (the other modules keep their mode)."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def train_partial_17(model, X, y, epochs, head_lr, gamma, batch_size=32, seed=0):
    """Fine-tunes the model of make_partial_17 on (X, y) and returns the mean training loss of each epoch (floats)."""
    optimizer = torch.optim.AdamW(param_groups_17([model.fc, model.layer4], head_lr, gamma))
    losses = []
    for epoch in range(epochs):
        model.train()                       # train() puts EVERY module in training mode...
        freeze_batchnorm_17(model)          # ...so the batchnorms go back to eval() right after, at each epoch
        total, count = 0.0, 0
        for xb, yb in batches(X, y, batch_size, seed + epoch):
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(yb)
            count += len(yb)
        losses.append(total / count)
    return losses'''

CHECK_17 = r'''class SpyAdamW_17(torch.optim.AdamW):
    """torch.optim.AdamW, which also remembers the learning rate of each of its groups (for the check)."""
    seen = []

    def __init__(self, params, *args, **kwargs):
        super().__init__(params, *args, **kwargs)
        SpyAdamW_17.seen.append([(g["lr"], g["weight_decay"], [id(p) for p in g["params"]]) for g in self.param_groups])


def group_report_17(groups, modules, head_lr, gamma, weight_decay):
    """What is wrong with a list of parameter groups ("" when it follows the contract)."""
    if not isinstance(groups, list) or not all(isinstance(g, dict) and {"params", "lr", "weight_decay"} <= set(g)
                                               for g in groups):
        return 'attendu une liste de dictionnaires {"params", "lr", "weight_decay"}'
    owner = {}
    for k, module in enumerate(modules):
        for p in module.parameters():
            if p.requires_grad:
                owner[id(p)] = (k, p.ndim)
    seen = []
    for g in groups:
        params = list(g["params"])
        if not params:
            return "un groupe est vide"
        for p in params:
            if id(p) not in owner:
                return "un groupe contient un paramètre gelé ou d'un autre module"
            k, ndim = owner[id(p)]
            if not math.isclose(g["lr"], head_lr * gamma ** k, rel_tol=1e-9):
                return f"le module n° {k} (en partant de la tête) a le learning rate {g['lr']:.3g}, attendu head_lr × gamma^{k}"
            want = weight_decay if ndim >= 2 else 0.0
            if not math.isclose(g["weight_decay"], want, abs_tol=1e-12):
                return (f"un paramètre de dimension {ndim} a weight_decay={g['weight_decay']}, attendu {want} "
                        "(les biais et les paramètres des batchnorms n'en ont pas)")
            seen.append(id(p))
    if len(seen) != len(set(seen)):
        return "un paramètre est dans deux groupes"
    if set(seen) != set(owner):
        return f"{len(set(owner) - set(seen))} paramètre(s) entraînable(s) dans aucun groupe"
    return ""


with checked("B1.17"):
    toy_17 = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Linear(3, 2))
    toy_17[0].bias.requires_grad_(False)
    modules_17 = [toy_17[2], nn.ModuleList([toy_17[0], toy_17[1]])]
    groups_17 = param_groups_17(modules_17, 1e-3, 0.5, weight_decay=0.05)
    if not returned("B1.17", "param_groups_17", groups_17):
        raise StopCheck
    problem_17 = group_report_17(groups_17, modules_17, 1e-3, 0.5, 0.05)
    verdict("B1.17", not problem_17, "param_groups_17 : learning rates par module, weight decay sur les poids seulement, "
            "paramètres gelés exclus.", f"param_groups_17 sur un petit réseau : {problem_17}.")
    if problem_17:
        raise StopCheck

with checked("B1.17"):
    model_17 = make_partial_17()
    if not returned("B1.17", "make_partial_17", model_17):
        raise StopCheck
    head_ok_17 = isinstance(getattr(model_17, "fc", None), nn.Linear) and model_17.fc.out_features == 10
    verdict("B1.17", head_ok_17, "une nouvelle tête à 10 sorties.", "attendu model.fc = nn.Linear(512, 10).")
    trainable_17 = {n for n, p in model_17.named_parameters() if p.requires_grad}
    want_17 = {n for n, _ in model_17.named_parameters() if n.startswith(("layer4.", "fc."))}
    verdict("B1.17", trainable_17 == want_17, "seuls layer4 et la tête sont entraînables.",
            f"{len(trainable_17 - want_17)} paramètre(s) entraînable(s) en trop, {len(want_17 - trainable_17)} gelé(s) "
            "à tort : seuls layer4 et la tête s'entraînent.")
    sd_17 = model_17.state_dict()
    verdict("B1.17", all(torch.equal(sd_17[k].cpu(), v) for k, v in IMAGENET_RESNET18.items() if not k.startswith("fc.")),
            "le backbone a les poids IMAGENET1K_V1.", "le backbone n'a pas les poids IMAGENET1K_V1.")
    model_17.train()
    freeze_batchnorm_17(model_17)
    bns_17 = [m for m in model_17.modules() if isinstance(m, nn.BatchNorm2d)]
    verdict("B1.17", bns_17 and not any(m.training for m in bns_17) and model_17.training and model_17.layer1.training,
            "freeze_batchnorm_17 : les 20 batchnorms en eval(), le reste en train().",
            "après model.train() puis freeze_batchnorm_17(model), attendu les batchnorms en eval() et le reste en train().")

with checked("B1.17"), torch.random.fork_rng():
    model_17 = make_partial_17()                       # a fresh model for two training steps
    if not returned("B1.17", "make_partial_17", model_17):
        raise StopCheck
    head_before_17 = model_17.fc.weight.detach().clone()
    SpyAdamW_17.seen.clear()
    adamw_17, torch.optim.AdamW = torch.optim.AdamW, SpyAdamW_17
    try:
        losses_17 = train_partial_17(model_17, X_TRAIN[nested(2)], Y_TRAIN[nested(2)], 1, 1e-3, 0.1, batch_size=10)
    finally:
        torch.optim.AdamW = adamw_17
    if not returned("B1.17", "train_partial_17", losses_17):
        raise StopCheck
    verdict("B1.17", isinstance(losses_17, list) and len(losses_17) == 1 and all(isinstance(v, float) and math.isfinite(v) for v in losses_17),
            f"train_partial_17 rend une loss par epoch ({fr(losses_17[0], 3) if isinstance(losses_17, list) and losses_17 else '?'}).",
            f"attendu une liste d'un float par epoch, reçu {losses_17!r:.100}.")
    if SpyAdamW_17.seen:
        lr_of_17 = {pid: lr for lr, _, ids in SpyAdamW_17.seen[-1] for pid in ids}   # the learning rate of each parameter
        head_lr_17 = {lr_of_17.get(id(p)) for p in model_17.fc.parameters()}
        l4_lr_17 = {lr_of_17.get(id(p)) for p in model_17.layer4.parameters()}
        close_17 = lambda lrs, want: bool(lrs) and all(v is not None and math.isclose(v, want, rel_tol=1e-6) for v in lrs)
        verdict("B1.17", close_17(head_lr_17, 1e-3) and close_17(l4_lr_17, 1e-4),
                "AdamW reçoit 1e-3 pour chaque paramètre de la tête et 1e-4 pour chaque paramètre de layer4 (gamma = 0,1).",
                f"learning rates reçus par AdamW : tête {sorted(f'{v:.3g}' for v in head_lr_17 if v is not None)}, layer4 "
                f"{sorted(f'{v:.3g}' for v in l4_lr_17 if v is not None)} (None : un paramètre absent de l'optimiseur) ; "
                "attendu 1e-3 pour la tête et 1e-4 pour layer4 : dans quel ordre param_groups_17 reçoit-il les modules, "
                "et lequel a gamma**0 ?")
    else:
        print("⚠️ Ex B1.17 : l'optimiseur n'a pas pu être observé (crée-le par torch.optim.AdamW dans train_partial_17).")
    sd_17 = model_17.state_dict()
    frozen_17 = [k for k, v in IMAGENET_RESNET18.items() if not k.startswith(("layer4.", "fc.")) and "running" not in k
                 and "num_batches" not in k and changed(sd_17[k], v)]
    stats_17 = [k for k, v in IMAGENET_RESNET18.items() if ("running" in k or "num_batches" in k) and changed(sd_17[k], v)]
    verdict("B1.17", not frozen_17, "les blocs gelés n'ont pas bougé.", f"{len(frozen_17)} tenseurs gelés ont changé (par ex. {frozen_17[:1]}).")
    verdict("B1.17", not stats_17, "les statistiques glissantes des batchnorms sont restées celles d'ImageNet.",
            f"{len(stats_17)} statistiques glissantes ont changé (par ex. {stats_17[:1]}) : dans quel mode étaient les "
            "batchnorms pendant l'entraînement ?")
    verdict("B1.17", changed(model_17.fc.weight, head_before_17) and any(changed(sd_17[k], IMAGENET_RESNET18[k]) for k in sd_17 if k.startswith("layer4.") and "running" not in k),
            "la tête et layer4 ont appris.", "la tête ou layer4 n'ont pas bougé : l'optimiseur les reçoit-il ?")'''

EXPERIMENT_17 = r'''with checked("B1.17"), torch.random.fork_rng():
    torch.manual_seed(17)
    MODEL_17 = make_partial_17()
    start_17 = time.perf_counter()
    losses_17 = train_partial_17(MODEL_17, XT_B, YT_B, FT_EPOCHS, head_lr=1e-3, gamma=0.1)
    seconds_17 = time.perf_counter() - start_17
    val_17, test_17 = evaluate(MODEL_17, X_VAL, Y_VAL), evaluate(MODEL_17, X_TEST, Y_TEST)
    probe_17 = reference_probe(reference_embeddings(X_TRAIN, SIZE, "train")[nested(FT_PER_CLASS)], YT_B,
                               reference_embeddings(X_TEST, SIZE, "test"), Y_TEST)
    print("loss d'entraînement par epoch :", ", ".join(fr(v, 3) for v in losses_17), f"({seconds_17:.0f} s)")
    print(f"layer4 + tête : validation {pct(val_17)}, test {pct(test_17)} ; tête seule (linear probe sur les mêmes "
          f"{len(XT_B)} images) : test {pct(probe_17)}")'''

TODO_18 = r'''# The fine-tuning to repair IN PLACE (same signature, same returns): the diagnostics of the next cell start from it
from torchvision.models import ResNet18_Weights, resnet18


def finetune_18(images, labels, steps=12, batch_size=4, seed=0):
    """A short fine-tuning of the whole ResNet-18 on CIFAR-10 images (uint8 (N, 32, 32, 3)), by mini-batches of
    batch_size images at SIZE pixels. Returns (model, losses): the network in eval() mode, the loss of each step."""
    torch.manual_seed(seed)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-1)
    model.fc = nn.Linear(model.fc.in_features, 10)
    model.train()
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed)).numpy()
    losses = []
    for step in range(steps):
        idx = order[(np.arange(batch_size) + step * batch_size) % len(images)]
        x = torch.from_numpy(images[idx]).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        loss = F.cross_entropy(model(x), torch.from_numpy(labels[idx]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model.eval(), losses'''

SOLUTION_18 = r'''from torchvision.models import ResNet18_Weights, resnet18

MEAN_18 = torch.tensor(wb.datasets.IMAGENET_MEAN).view(1, 3, 1, 1)
STD_18 = torch.tensor(wb.datasets.IMAGENET_STD).view(1, 3, 1, 1)


def finetune_18(images, labels, steps=12, batch_size=4, seed=0):
    """A short fine-tuning of the whole ResNet-18 on CIFAR-10 images (uint8 (N, 32, 32, 3)), by mini-batches of
    batch_size images at SIZE pixels. Returns (model, losses): the network in eval() mode, the loss of each step."""
    torch.manual_seed(seed)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 10)                 # 1. the new head first...
    backbone = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    optimizer = torch.optim.AdamW([{"params": model.fc.parameters(), "lr": 1e-3},    # ...then the optimizer, which sees it
                                   {"params": backbone, "lr": 1e-5}])               # 4. small steps for the pre-trained layers
    model.train()
    freeze_batchnorm_17(model)                                     # 3. batchnorms in eval(): batches of 4 images
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed)).numpy()
    losses = []
    for step in range(steps):
        idx = order[(np.arange(batch_size) + step * batch_size) % len(images)]
        x = torch.from_numpy(images[idx]).permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        x = (x - MEAN_18) / STD_18                                 # 2. the ImageNet normalisation
        loss = F.cross_entropy(model(x), torch.from_numpy(labels[idx]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model.eval(), losses'''

GIVEN_18 = r'''def diagnose_18(fn, steps=12):
    """Four diagnoses of a short fine-tuning, in a row: the first one that fails stops the chain (one error can hide
    another). Returns True when the four pass."""
    images, labels = X_TRAIN[nested(5)], Y_TRAIN[nested(5)]
    record = {"head": None, "inputs": []}

    def spy(module, inputs):                    # sees every module call: the first 3-channel convolution, the new head
        if isinstance(module, nn.Conv2d) and module.in_channels == 3 and module.out_channels == 64:
            record["inputs"].append((float(inputs[0].mean()), float(inputs[0].std())))
        if isinstance(module, nn.Linear) and module.out_features == 10 and record["head"] is None:
            record["head"] = module.weight.detach().clone()

    handle = torch.nn.modules.module.register_module_forward_pre_hook(spy)
    try:
        with torch.random.fork_rng():
            result = fn(images, labels, steps=steps)
    finally:
        handle.remove()
    if not (isinstance(result, tuple) and len(result) == 2):
        print(f"❌ Ex B1.18 : finetune_18 doit rendre le couple (model, losses), reçu {type(result).__name__}.")
        return False
    model, losses = result
    ref = IMAGENET_RESNET18
    head = getattr(model, "fc", None)
    moved_head = (float(np.nan_to_num((head.weight.detach() - record["head"]).abs().max().item(), nan=np.inf))
                  if record["head"] is not None and isinstance(head, nn.Linear)
                  and head.weight.shape == record["head"].shape else 0.0)                 # NaN weights have moved
    mean_in = float(np.mean([m for m, _ in record["inputs"]])) if record["inputs"] else float("nan")
    std_in = float(np.mean([s for _, s in record["inputs"]])) if record["inputs"] else float("nan")
    drift = float((model.bn1.running_mean.detach() - ref["bn1.running_mean"]).abs().max())
    w0 = ref["conv1.weight"]
    rel = float((model.conv1.weight.detach() - w0).norm() / w0.norm())
    last = float(np.mean(losses[-4:])) if len(losses) else float("nan")
    points = [  # (what passes, test, what was measured, a question that points where to look)
        ("la nouvelle tête apprend", moved_head > 1e-6,
         f"plus grand changement d'un poids de la tête à 10 classes en {steps} pas : {fr(moved_head, 6)}",
         "les poids de la tête n'ont pas bougé : quels paramètres l'optimiseur met-il à jour, et depuis quand existe la tête ?"),
        ("la première convolution reçoit des entrées à l'échelle de son pré-entraînement", std_in > 0.6,
         f"entrées de conv1 : moyenne {fr(mean_in, 2)}, écart-type {fr(std_in, 2)}",
         "ce sont des pixels entre 0 et 1 : est-ce ainsi qu'étaient préparées les images sur lesquelles ResNet-18 a appris ?"),
        ("les statistiques glissantes des batchnorms restent celles d'ImageNet", drift < 1e-6,
         f"plus grand écart de bn1.running_mean à sa valeur ImageNet : {fr(drift, 4)}",
         f"bn1.running_mean a dérivé en {steps} pas de 4 images : avec quelles statistiques les batchnorms normalisent-elles "
         "pendant l'entraînement, et que mettent-elles à jour ?"),
        ("les couches pré-entraînées bougent peu et la loss reste finie", rel < 0.02 and math.isfinite(last),
         f"changement relatif des poids de conv1 : {pct(rel, 2)} ; loss moyenne des 4 derniers pas : "
         + (fr(last, 3) if abs(last) < 1e4 else f"{last:.2e}".replace(".", ",")),
         "les premières couches changent beaucoup en quelques pas : quelle taille de pas reçoivent-elles ?"),
    ]
    for k, (name, ok, measured, why) in enumerate(points, start=1):
        if ok:
            print(f"✅ Ex B1.18 : point {k}, {name} ({measured}).")
        else:
            print(f"❌ Ex B1.18 : point {k} : {measured} ; {why}")
            for later in range(k + 1, len(points) + 1):
                print(f"⏳ Ex B1.18 : point {later} : corrige d'abord le point {k}.")
            return False
    print("✅ Ex B1.18 : les quatre diagnostics passent.")
    return True'''

CHECK_18 = r'''STEPS_18 = 60 if FAST_MODE else 300     # the steps of the training that follows the diagnoses
with checked("B1.18"):
    ok_18 = diagnose_18(finetune_18)'''

EXPERIMENT_18 = r'''if not globals().get("ok_18"):
    print("⏳ Ex B1.18 : l'entraînement attend que les quatre points de la cellule précédente passent.")
else:
    with checked("B1.18"), torch.random.fork_rng():
        model_18, losses_18 = finetune_18(XT_B, YT_B, steps=STEPS_18)
        acc_18 = evaluate(model_18, X_TEST[nested(100, "test")], Y_TEST[nested(100, "test")])
        print(f"{STEPS_18} pas de 4 images : loss {fr(np.mean(losses_18[:10]), 2)} sur les 10 premiers pas, "
              f"{fr(np.mean(losses_18[-10:]), 2)} sur les 10 derniers ; accuracy de test {pct(acc_18)} (le hasard : 10 %).")
        verdict("B1.18", acc_18 > 0.15,
                "le fine-tuning réparé apprend : nettement au-dessus du hasard (avec 60 pas de 4 images, de 20 à 60 % "
                "selon les learning rates et la graine : c'est normal, ce n'est pas un entraînement complet).",
                "l'accuracy reste au niveau du hasard alors que les quatre points passent : les couches pré-entraînées "
                "reçoivent-elles un pas assez petit, et la tête un pas assez grand (fiche §201.4) ?")'''

TODO_19 = r'''def warmup_cosine_19(step, t_warmup, t_total):
    """The factor of the learning rate at step `step` (0, 1, 2...): step / t_warmup during the warmup, then a cosine
    from 1 down to 0 at step t_total (0 at step 0, as in the fiche)."""
    raise NotImplementedError("warmup_cosine_19")


def make_full_19(num_classes=10):
    """ResNet-18 IMAGENET1K_V1 with a new head nn.Linear(512, num_classes), every parameter trainable. On DEVICE."""
    raise NotImplementedError("make_full_19")


def fine_tune_19(model, train, val, epochs, head_lr, gamma, t_warmup, patience, batch_size=32, seed=0):
    """Full fine-tuning with warmup + cosine and early stopping; leaves in `model` the weights of its best epoch.

    Returns {"train_loss": [one float per epoch], "val_acc": [one float per epoch],
             "lr": [[the learning rate of each group] for each step], "best_epoch": index of the best epoch}."""
    raise NotImplementedError("fine_tune_19")'''

SOLUTION_19 = r'''def warmup_cosine_19(step, t_warmup, t_total):
    """The factor of the learning rate at step `step` (0, 1, 2...): step / t_warmup during the warmup, then a cosine
    from 1 down to 0 at step t_total (0 at step 0, as in the fiche)."""
    if step < t_warmup:
        return step / t_warmup
    progress = (step - t_warmup) / max(1, t_total - t_warmup)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def make_full_19(num_classes=10):
    """ResNet-18 IMAGENET1K_V1 with a new head nn.Linear(512, num_classes), every parameter trainable. On DEVICE."""
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(DEVICE)


def fine_tune_19(model, train, val, epochs, head_lr, gamma, t_warmup, patience, batch_size=32, seed=0):
    """Full fine-tuning with warmup + cosine and early stopping; leaves in `model` the weights of its best epoch.

    Returns {"train_loss": [one float per epoch], "val_acc": [one float per epoch],
             "lr": [[the learning rate of each group] for each step], "best_epoch": index of the best epoch}."""
    (X, y), (X_val, y_val) = train, val
    depth = [model.fc, model.layer4, model.layer3, model.layer2, nn.ModuleList([model.conv1, model.bn1, model.layer1])]
    optimizer = torch.optim.AdamW(param_groups_17(depth, head_lr, gamma))
    t_total = epochs * math.ceil(len(X) / batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: warmup_cosine_19(t, t_warmup, t_total))
    history = {"train_loss": [], "val_acc": [], "lr": [], "best_epoch": None}
    best_acc, best_state, waited = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        freeze_batchnorm_17(model)
        total, count = 0.0, 0
        for xb, yb in batches(X, y, batch_size, seed + epoch):
            history["lr"].append([g["lr"] for g in optimizer.param_groups])   # the rates used by this step
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()                                                  # one step of the planning per mini-batch
            total += loss.item() * len(yb)
            count += len(yb)
        history["train_loss"].append(total / count)
        acc = evaluate(model, X_val, y_val)
        history["val_acc"].append(acc)
        if acc > best_acc:                                                    # a better epoch: keep a COPY of its weights
            best_acc, best_state, waited = acc, copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch
        else:
            waited += 1
            if waited >= patience:                                            # `patience` epochs without progress: stop
                break
    model.load_state_dict(best_state)                                         # the best checkpoint, not the last one
    model.eval()
    return history'''

CHECK_19 = r'''with checked("B1.19"):
    for args_19, want_19 in (((0, 4, 20), 0.0), ((2, 4, 20), 0.5), ((4, 4, 20), 1.0), ((12, 4, 20), 0.5),
                             ((20, 4, 20), 0.0), ((25, 4, 20), 0.0), ((3, 0, 10), 0.5 * (1 + math.cos(math.pi * 0.3)))):
        got_19 = warmup_cosine_19(*args_19)
        if not returned("B1.19", "warmup_cosine_19", got_19):
            raise StopCheck
        if not math.isclose(float(got_19), want_19, abs_tol=1e-9):
            print(f"❌ Ex B1.19 : warmup_cosine_19{args_19} = {got_19!r}, attendu {want_19:.4f}.")
            raise StopCheck
    print("✅ Ex B1.19 : warmup_cosine_19 suit le warmup puis le cosinus (0 au pas 0, 1 à la fin du warmup, 0 à t_total).")

with checked("B1.19"):
    model_19 = make_full_19()
    if not returned("B1.19", "make_full_19", model_19):
        raise StopCheck
    verdict("B1.19", isinstance(getattr(model_19, "fc", None), nn.Linear) and model_19.fc.out_features == 10
            and all(p.requires_grad for p in model_19.parameters())
            and all(torch.equal(model_19.state_dict()[k].cpu(), v) for k, v in IMAGENET_RESNET18.items() if not k.startswith("fc.")),
            "make_full_19 : les poids IMAGENET1K_V1, une tête à 10 sorties, tout est entraînable.",
            "make_full_19 : attendu les poids IMAGENET1K_V1, model.fc = nn.Linear(512, 10) et tous les paramètres entraînables.")

with checked("B1.19"), torch.random.fork_rng():
    # a scripted validation: evaluate() returns these accuracies in turn and remembers the weights it saw
    script_19, seen_19 = [0.30, 0.50, 0.40, 0.45, 0.60], []
    evaluate_19 = evaluate

    def scripted_evaluate_19(model, X, y, batch_size=128):
        seen_19.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        return script_19[len(seen_19) - 1] if len(seen_19) <= len(script_19) else 0.0

    tiny_19 = (X_TRAIN[nested(2)], Y_TRAIN[nested(2)])
    net_19 = make_full_19()
    evaluate = scripted_evaluate_19
    SpyAdamW_17.seen.clear()
    adamw_19, torch.optim.AdamW = torch.optim.AdamW, SpyAdamW_17      # notes the parameters of each group
    try:
        hist_19 = fine_tune_19(net_19, tiny_19, (X_VAL[:10], Y_VAL[:10]), epochs=5, head_lr=1e-3, gamma=0.5,
                               t_warmup=3, patience=2, batch_size=10, seed=0)
    finally:
        evaluate = evaluate_19
        torch.optim.AdamW = adamw_19
    if not returned("B1.19", "fine_tune_19", hist_19):
        raise StopCheck
    if not isinstance(hist_19, dict) or not {"train_loss", "val_acc", "lr", "best_epoch"} <= set(hist_19):
        print('❌ Ex B1.19 : attendu un dictionnaire {"train_loss", "val_acc", "lr", "best_epoch"}, reçu '
              f"{type(hist_19).__name__} {sorted(hist_19) if isinstance(hist_19, dict) else ''}.")
        raise StopCheck
    verdict("B1.19", len(seen_19) == 4 and list(hist_19["val_acc"]) == script_19[:4],
            "early stopping : avec une patience de 2, l'entraînement s'arrête après la 4ᵉ epoch (validation 0,30, 0,50, 0,40, 0,45).",
            f"avec les accuracies de validation 0,30, 0,50, 0,40, 0,45, 0,60 et une patience de 2, attendu 4 epochs "
            f"(et evaluate appelée une fois par epoch) ; reçu {len(seen_19)} appel(s) d'evaluate, val_acc = {hist_19['val_acc']!r:.80}.")
    verdict("B1.19", hist_19["best_epoch"] == 1, "best_epoch = 1 (l'epoch à 0,50).",
            f"best_epoch = {hist_19['best_epoch']!r}, attendu l'indice (à partir de 0) de l'epoch à 0,50.")
    lrs_19 = hist_19["lr"]
    n_steps_19 = 2 * min(len(seen_19), 5)           # 20 images in mini-batches of 10: 2 steps per epoch
    t_total_19 = 5 * 2                               # the planned total: epochs x steps per epoch
    lr_ok_19 = isinstance(lrs_19, list) and len(lrs_19) == n_steps_19 and all(
        sorted(round(v, 15) for v in row) == sorted(round(1e-3 * 0.5 ** k * warmup_cosine_19(t, 3, t_total_19), 15)
                                                     for k in range(5) for _ in range(2))
        for t, row in enumerate(lrs_19))
    verdict("B1.19", lr_ok_19, "learning rates : 5 modules × 2 groupes, head_lr × gamma^k × warmup_cosine_19(t), pas par pas "
            "(t_total = epochs × pas par epoch).",
            f"history['lr'] : attendu {n_steps_19} lignes (une par pas), chacune avec les 10 learning rates des groupes au pas t, "
            "lus avant optimizer.step() (relis le contrat : modules, gamma, t_warmup, t_total).")
    if SpyAdamW_17.seen:
        # LambdaLR keeps the starting learning rate of each group in "initial_lr": it must follow the depth of the module
        lr_of_19 = {pid: lr for lr, _, ids in SpyAdamW_17.seen[-1] for pid in ids}
        depth_19 = [(net_19.fc, 0), (net_19.layer4, 1), (net_19.layer3, 2), (net_19.layer2, 3),
                    (nn.ModuleList([net_19.conv1, net_19.bn1, net_19.layer1]), 4)]
        wrong_19 = [k for module, k in depth_19
                    if not all(lr_of_19.get(id(p)) is not None and math.isclose(lr_of_19[id(p)], 1e-3 * 0.5 ** k, rel_tol=1e-6)
                               for p in module.parameters())]
        names_19 = ["fc", "layer4", "layer3", "layer2", "conv1/bn1/layer1"]
        verdict("B1.19", not wrong_19, "chaque paramètre reçoit le learning rate de sa profondeur (head_lr pour fc, "
                "head_lr × gamma⁴ pour conv1, bn1 et layer1).",
                f"learning rates de départ faux pour {[names_19[k] for k in wrong_19]} : le module n° k en partant de la tête "
                "reçoit head_lr × gamma^k ; dans quel ordre passes-tu les modules à param_groups_17 ?")
    else:
        print("⚠️ Ex B1.19 : l'optimiseur n'a pas pu être observé (crée-le par torch.optim.AdamW dans fine_tune_19).")

with checked("B1.19"), torch.random.fork_rng():
    # the best checkpoint: the weights left in the model must be those seen at the best epoch, not the last ones
    seen_19 = []
    model_19 = make_full_19()
    evaluate = scripted_evaluate_19
    try:
        fine_tune_19(model_19, tiny_19, (X_VAL[:10], Y_VAL[:10]), epochs=5, head_lr=1e-3, gamma=0.5, t_warmup=3,
                     patience=2, batch_size=10, seed=0)
    finally:
        evaluate = evaluate_19
    if len(seen_19) >= 4:
        final_19 = model_19.state_dict()
        best_19 = all(torch.equal(final_19[k], seen_19[1][k]) for k in final_19)
        last_19 = all(torch.equal(final_19[k], seen_19[-1][k]) for k in final_19)
        verdict("B1.19", best_19, "le modèle rendu a les poids de la meilleure epoch (une copie, rechargée à la fin).",
                "le modèle rendu a les poids de la dernière epoch : as-tu gardé une COPIE des poids de la meilleure, et l'as-tu "
                "rechargée ?" if last_19 else "le modèle rendu n'a les poids d'aucune epoch évaluée : que recharges-tu à la fin ?")'''

EXPERIMENT_19 = r'''with checked("B1.19"), torch.random.fork_rng():
    torch.manual_seed(19)
    MODEL_19 = make_full_19()
    steps_per_epoch_19 = math.ceil(len(XT_B) / 32)
    start_19 = time.perf_counter()
    history_19 = fine_tune_19(MODEL_19, (XT_B, YT_B), (X_VAL, Y_VAL), epochs=FT_EPOCHS, head_lr=1e-3, gamma=0.2,
                              t_warmup=steps_per_epoch_19, patience=1 if FAST_MODE else 2)
    seconds_19 = time.perf_counter() - start_19
    test_19 = evaluate(MODEL_19, X_TEST, Y_TEST)
    print("validation par epoch :", ", ".join(pct(a) for a in history_19["val_acc"]),
          f"; meilleure epoch : {history_19['best_epoch']} ; test du meilleur modèle : {pct(test_19)} ({seconds_19:.0f} s)")
    lr_19 = np.array(history_19["lr"])
    fig_19, axes_19 = plt.subplots(1, 2, figsize=(10, 3.4))
    steps_19 = np.arange(1, len(lr_19))                 # step 0 has a learning rate of 0: no place on a log scale
    for k_19 in range(lr_19.shape[1]):
        axes_19[0].plot(steps_19, lr_19[1:, k_19], lw=1)
    axes_19[0].set(yscale="log", xlabel="pas", ylabel="learning rate (échelle log)",
                   title="Un planning par groupe (deux groupes par module)")
    axes_19[1].plot(range(len(history_19["val_acc"])), history_19["val_acc"], "o-")
    axes_19[1].axvline(history_19["best_epoch"], color="gray", ls="--", lw=1)
    axes_19[1].set_xticks(range(len(history_19["val_acc"])))
    axes_19[1].set(xlabel="epoch", ylabel="accuracy de validation", title="Validation et meilleur checkpoint")
    plt.tight_layout()
    plt.show()'''

# --- Part C -----------------------------------------------------------------------------------------------------------
GIVEN_C = r'''# Part C: the from-scratch baseline (a small CNN, as in chapter 21) and the learning-curve helpers
import base64
import json
import zlib

SCRATCH_WIDTH = 16          # channels of the first convolution, then x 2 and x 4: 24 000 parameters or so


def small_cnn(in_channels=3, width=SCRATCH_WIDTH, num_classes=10):
    """The from-scratch baseline: three blocks conv 3x3 - batchnorm - ReLU (width, 2 x width, 4 x width channels), a
    max pooling after the first two, a global average pooling, then a dense layer."""
    def block(c_in, c_out):
        return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    return nn.Sequential(*block(in_channels, width), nn.MaxPool2d(2), *block(width, 2 * width), nn.MaxPool2d(2),
                         *block(2 * width, 4 * width), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(4 * width, num_classes))


def scratch_steps(n, batch_size=32, epochs=15, minimum=200):
    """The training budget of the baseline: `epochs` passes over the n images, and at least `minimum` steps."""
    return max(minimum, epochs * math.ceil(n / batch_size))


def _pixels(images):
    x = torch.from_numpy(np.ascontiguousarray(images)).float() / 255
    return x.unsqueeze(1) if x.ndim == 3 else x.permute(0, 3, 1, 2)     # grayscale (N, H, W) or colour (N, H, W, 3)


class ScratchModel:
    """A small CNN trained from scratch, with the statistics of its training images: predict(images) -> labels."""

    def __init__(self, net, mean, std):
        self.net, self.mean, self.std = net.eval(), mean, std

    def predict(self, images, batch_size=500):
        with torch.inference_mode():
            return np.concatenate([self.net((_pixels(images[i:i + batch_size]) - self.mean) / self.std).argmax(1).numpy()
                                   for i in range(0, len(images), batch_size)])

    def accuracy(self, images, labels):
        return float(np.mean(self.predict(images) == labels))


def train_scratch(X, y, seed=0, batch_size=32, lr=3e-3, steps=None):
    """Train small_cnn FROM SCRATCH on uint8 images X, (N, H, W, 3) or grayscale (N, H, W), at their own size: pixels
    standardised by the mean and standard deviation of THESE images (per channel), mini-batches drawn with replacement,
    random horizontal flips and shifted crops (reflect padding of H / 8 pixels), AdamW (weight decay 5e-4) with a
    one-cycle planning, scratch_steps(len(X)) steps by default. Returns a ScratchModel. On the CPU (small images)."""
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        x = _pixels(X)
        mean, std = x.mean(dim=(0, 2, 3), keepdim=True), x.std(dim=(0, 2, 3), keepdim=True) + 1e-6
        x, targets = (x - mean) / std, torch.from_numpy(np.asarray(y))
        net = small_cnn(x.shape[1])
        steps = steps or scratch_steps(len(X), batch_size)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps)
        pad, side = x.shape[-1] // 8, x.shape[-1]
        net.train()
        for _ in range(steps):
            idx = torch.randint(0, len(x), (min(batch_size, len(x)),), generator=g)
            xb = x[idx]
            flip = torch.rand(len(xb), generator=g) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            i, j = torch.randint(0, 2 * pad + 1, (2,), generator=g).tolist()
            xb = F.pad(xb, (pad,) * 4, mode="reflect")[:, :, i:i + side, j:j + side]
            loss = F.cross_entropy(net(xb), targets[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    return ScratchModel(net, mean, std)


def unpack(text):
    """Data packed by the builder (zlib + base64 of a JSON text): the numbers stay hidden until the cell runs."""
    return json.loads(zlib.decompress(base64.b64decode(text)).decode("utf-8"))


print(f"from scratch : small_cnn() a {n_params(small_cnn())} paramètres ; train_scratch fait "
      f"{scratch_steps(100)} pas pour 100 images, {scratch_steps(1000)} pour 1 000.")'''

TODO_20 = r'''gap10_20 = ...     # a) at 10 images per class: accuracy of the linear probe MINUS that of the CNN from scratch, in points:
                   #    "A" less than 10 points, "B" from 10 to 25 points, "C" more than 25 points
gap1000_20 = ...   # b) the same gap at 1 000 images per class: "A" less than 10 points, "B" from 10 to 25, "C" more than 25'''

EXPERIMENT_20 = r'''with checked("B1.20"), torch.random.fork_rng():
    # the draw of the notebook, 10 images per class, measured now (the embeddings come from the cache)
    idx_20 = nested(10)
    probe_now_20 = reference_probe(reference_embeddings(X_TRAIN, SIZE, "train")[idx_20], Y_TRAIN[idx_20],
                                   reference_embeddings(X_TEST, SIZE, "test"), Y_TEST, C=0.01)
    start_20 = time.perf_counter()
    scratch_now_20 = train_scratch(X_TRAIN[idx_20], Y_TRAIN[idx_20], seed=0).accuracy(X_TEST, Y_TEST)
    print(f"10 images par classe, tirage du notebook ({SIZE} pixels) : linear probe {pct(probe_now_20)}, CNN from scratch "
          f"{pct(scratch_now_20)} ({time.perf_counter() - start_20:.0f} s d'entraînement) ; écart "
          f"{fr(100 * (probe_now_20 - scratch_now_20), 1)} points")
    # the same protocol on three draws, and at 1 000 images per class (10 000 images): precomputed, 96 pixels
    runs_20 = unpack("{RUNS_20}")
    print("\nprécalculé (tools/chapters/history_chB1.py, 96 pixels, test de 2 000 images) :")
    for size_20 in ("10", "1000"):
        for r_20 in runs_20[size_20]:
            print(f"  {size_20:>4} images par classe, tirage {r_20['seed']} : linear probe {pct(r_20['probe'])}, from scratch "
                  f"{pct(r_20['scratch'])}, écart {fr(100 * (r_20['probe'] - r_20['scratch']), 1)} points")
    gap1000_now_20 = float(np.mean([100 * (r["probe"] - r["scratch"]) for r in runs_20["1000"]]))
    wb.check("B1.20a", gap10_20)
    wb.check("B1.20b", gap1000_20)'''

TODO_21 = r'''FT_RECIPE_21 = {"head_lr": 1e-3, "gamma": 0.2, "patience": 2}   # the fine-tuning recipe of the curves (B1.19)


def probe_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of the linear probe: your probe_13 with C = 0.01 on the frozen embeddings of the reference
    ResNet-18, reference_embeddings(images, SIZE, subset) ("curve" for the training images, "test" for the test).
    `seed` is not used (nothing is drawn)."""
    raise NotImplementedError("probe_21")


def scratch_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of the from-scratch baseline: train_scratch(X, y, seed=seed), then its accuracy on the test."""
    raise NotImplementedError("scratch_21")


def finetune_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of a full fine-tuning: make_full_19(), then fine_tune_19 on (X, y), validated on (X_VAL, Y_VAL),
    with FT_RECIPE_21, t_warmup = one epoch of steps (mini-batches of 32), epochs = the larger of FT_EPOCHS and the
    number of epochs that makes at least 40 steps, and seed=seed; then evaluate on the test."""
    raise NotImplementedError("finetune_21")


def learning_curve_21(fit_eval, plan, test, load=wb.datasets.load_cifar10_subset):
    """The points of a learning curve: a list of {"size", "seed", "accuracy"}.

    plan: {images per class: seeds}; for each size in INCREASING order, for each of its seeds in the order given:
    the nested, stratified subset X, y = load(size, "train", seed), then fit_eval(X, y, X_test, y_test, seed=seed),
    test = (X_test, y_test) being the same for every point."""
    raise NotImplementedError("learning_curve_21")


def summarize_21(rows):
    """{size: (mean, std, n)} of the accuracies of each size of `rows` (std: np.std, ddof = 0), sizes in increasing
    order; plain Python floats and ints."""
    raise NotImplementedError("summarize_21")'''

SOLUTION_21 = r'''FT_RECIPE_21 = {"head_lr": 1e-3, "gamma": 0.2, "patience": 2}   # the fine-tuning recipe of the curves (B1.19)


def probe_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of the linear probe: your probe_13 with C = 0.01 on the frozen embeddings of the reference
    ResNet-18, reference_embeddings(images, SIZE, subset) ("curve" for the training images, "test" for the test).
    `seed` is not used (nothing is drawn)."""
    return probe_13(reference_embeddings(X, SIZE, "curve"), y, reference_embeddings(X_test, SIZE, "test"), y_test, C=0.01)


def scratch_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of the from-scratch baseline: train_scratch(X, y, seed=seed), then its accuracy on the test."""
    return train_scratch(X, y, seed=seed).accuracy(X_test, y_test)


def finetune_21(X, y, X_test, y_test, seed=0):
    """Test accuracy of a full fine-tuning: make_full_19(), then fine_tune_19 on (X, y), validated on (X_VAL, Y_VAL),
    with FT_RECIPE_21, t_warmup = one epoch of steps (mini-batches of 32), epochs = the larger of FT_EPOCHS and the
    number of epochs that makes at least 40 steps, and seed=seed; then evaluate on the test."""
    per_epoch = math.ceil(len(X) / 32)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = make_full_19()
        fine_tune_19(model, (X, y), (X_VAL, Y_VAL), epochs=max(FT_EPOCHS, math.ceil(40 / per_epoch)),
                     t_warmup=per_epoch, batch_size=32, seed=seed, **FT_RECIPE_21)
    return evaluate(model, X_test, y_test)


def learning_curve_21(fit_eval, plan, test, load=wb.datasets.load_cifar10_subset):
    """The points of a learning curve: a list of {"size", "seed", "accuracy"}.

    plan: {images per class: seeds}; for each size in INCREASING order, for each of its seeds in the order given:
    the nested, stratified subset X, y = load(size, "train", seed), then fit_eval(X, y, X_test, y_test, seed=seed),
    test = (X_test, y_test) being the same for every point."""
    X_test, y_test = test
    rows = []
    for size in sorted(plan):
        for seed in plan[size]:
            X, y = load(size, "train", seed)
            rows.append({"size": size, "seed": seed, "accuracy": float(fit_eval(X, y, X_test, y_test, seed=seed))})
    return rows


def summarize_21(rows):
    """{size: (mean, std, n)} of the accuracies of each size of `rows` (std: np.std, ddof = 0), sizes in increasing
    order; plain Python floats and ints."""
    out = {}
    for size in sorted({r["size"] for r in rows}):
        accs = np.array([r["accuracy"] for r in rows if r["size"] == size])
        out[size] = (float(accs.mean()), float(accs.std()), int(len(accs)))
    return out'''

CHECK_21 = r'''class Recorder_21:
    """A fake fit_eval: remembers what it receives and returns a known accuracy (0.1 x size + seed / 1000)."""

    def __init__(self):
        self.calls = []

    def __call__(self, X, y, X_test, y_test, seed=0):
        self.calls.append({"X": X, "y": y, "test": (X_test, y_test), "seed": seed})
        return 0.001 * len(y) / 10 + seed / 1000


with checked("B1.21"):
    rec_21 = Recorder_21()
    plan_21 = {30: (5, 3), 10: (3, 5, 7)}                 # given out of order: the sizes are sorted, the seeds are not
    test_21 = (X_TEST[:7], Y_TEST[:7])
    rows_21 = learning_curve_21(rec_21, plan_21, test_21)
    if not returned("B1.21", "learning_curve_21", rows_21):
        raise StopCheck
    if not (isinstance(rows_21, list) and all(isinstance(r, dict) and {"size", "seed", "accuracy"} <= set(r) for r in rows_21)):
        print('❌ Ex B1.21 : learning_curve_21 doit rendre une liste de dictionnaires {"size", "seed", "accuracy"}, '
              f"reçu {rows_21!r:.120}.")
        raise StopCheck
    order_21 = [(r["size"], r["seed"]) for r in rows_21]
    verdict("B1.21", order_21 == [(10, 3), (10, 5), (10, 7), (30, 5), (30, 3)],
            "un point par taille et par graine : les tailles croissantes, les graines dans l'ordre reçu.",
            f"points rendus {order_21}, attendu [(10, 3), (10, 5), (10, 7), (30, 5), (30, 3)] (tailles croissantes, "
            "graines dans l'ordre du plan).")
    good_21 = True
    for call_21, (size_21, seed_21) in zip(rec_21.calls, order_21):
        X_want_21, y_want_21 = wb.datasets.load_cifar10_subset(size_21, "train", seed_21)
        if not (np.array_equal(call_21["X"], X_want_21) and np.array_equal(call_21["y"], y_want_21)):
            good_21 = False
            got_counts_21 = np.bincount(np.asarray(call_21["y"]), minlength=10).tolist()
            print(f"❌ Ex B1.21 : pour la taille {size_21} et la graine {seed_21}, fit_eval n'a pas reçu "
                  f"load({size_21}, \"train\", {seed_21}) (images par classe reçues : {got_counts_21}).")
            break
        if call_21["seed"] != seed_21 or not np.array_equal(call_21["test"][0], test_21[0]):
            good_21 = False
            print(f"❌ Ex B1.21 : fit_eval doit recevoir le même test à chaque point et seed={seed_21} (reçu seed="
                  f"{call_21['seed']!r}).")
            break
    verdict("B1.21", good_21 and len(rec_21.calls) == 5, "chaque point reçoit son sous-ensemble emboîté et stratifié, "
            "sa graine et le même test.", f"{len(rec_21.calls)} appels de fit_eval pour 5 points.")
    verdict("B1.21", all(isinstance(r["accuracy"], float) and math.isclose(r["accuracy"], 0.001 * len(c["y"]) / 10 + c["seed"] / 1000)
                         for r, c in zip(rows_21, rec_21.calls)),
            "accuracy : la valeur rendue par fit_eval, en float.", "les accuracies rendues ne sont pas celles de fit_eval (en float).")
    fm_rec_21 = Recorder_21()
    learning_curve_21(fm_rec_21, {10: (4,)}, test_21, load=wb.datasets.load_fashion_mnist_subset)
    verdict("B1.21", len(fm_rec_21.calls) == 1 and np.ndim(fm_rec_21.calls[0]["X"]) == 3,
            "load= remplace le chargement (Fashion-MNIST pour B1.22).",
            "avec load=wb.datasets.load_fashion_mnist_subset, fit_eval n'a pas reçu d'images de Fashion-MNIST : "
            "learning_curve_21 doit charger par son argument load.")

with checked("B1.21"):
    rows_s_21 = [{"size": 30, "seed": 1, "accuracy": 0.5}, {"size": 10, "seed": 1, "accuracy": 0.2},
                 {"size": 10, "seed": 2, "accuracy": 0.3}, {"size": 10, "seed": 3, "accuracy": 0.7}]
    summary_21 = summarize_21(rows_s_21)
    if not returned("B1.21", "summarize_21", summary_21):
        raise StopCheck
    want_s_21 = {10: (0.4, float(np.std([0.2, 0.3, 0.7])), 3), 30: (0.5, 0.0, 1)}
    ok_s_21 = (isinstance(summary_21, dict) and list(summary_21) == [10, 30]
               and all(len(summary_21[k]) == 3 and np.allclose(summary_21[k][:2], v[:2]) and summary_21[k][2] == v[2]
                       for k, v in want_s_21.items()))
    hint_21 = ""
    if isinstance(summary_21, dict) and 10 in summary_21 and len(summary_21[10]) == 3:
        if math.isclose(summary_21[10][1], float(np.std([0.2, 0.3, 0.7], ddof=1))):
            hint_21 = " : l'écart-type demandé est celui de np.std (ddof = 0)"
    verdict("B1.21", ok_s_21, "summarize_21 : moyenne, écart-type (ddof = 0) et nombre de points par taille, tailles croissantes.",
            f"summarize_21 : attendu {want_s_21}, reçu {summary_21!r:.160}{hint_21}.")

with checked("B1.21"):
    small_21 = wb.datasets.load_cifar10_subset(2, "train", 9)
    acc_p_21 = probe_21(*small_21, X_TEST[:200], Y_TEST[:200], seed=9)
    if not returned("B1.21", "probe_21", acc_p_21):
        raise StopCheck
    want_p_21 = reference_probe(RESNET.embed(small_21[0], SIZE), small_21[1], reference_embeddings(X_TEST, SIZE, "test")[:200],
                                Y_TEST[:200], C=0.01)
    verdict("B1.21", isinstance(acc_p_21, (float, np.floating)) and abs(float(acc_p_21) - want_p_21) < 0.006,
            f"probe_21 : {pct(float(acc_p_21))}, comme le linear probe de référence (C = 0,01).",
            f"probe_21 : {acc_p_21!r:.40}, attendu {pct(want_p_21)} (probe_13 avec C = 0,01 sur les embeddings de référence).")
    steps_21 = scratch_steps                          # a short training (20 steps): the check compares, it does not train
    scratch_steps = lambda n, batch_size=32: 20
    try:
        acc_s_21 = scratch_21(*small_21, X_TEST[:200], Y_TEST[:200], seed=9)
        want_s_21 = train_scratch(*small_21, seed=9).accuracy(X_TEST[:200], Y_TEST[:200])
    finally:
        scratch_steps = steps_21
    verdict("B1.21", isinstance(acc_s_21, (float, np.floating)) and abs(float(acc_s_21) - want_s_21) < 1e-9,
            f"scratch_21 : {pct(float(acc_s_21))}, comme train_scratch avec la même graine.",
            f"scratch_21 : {acc_s_21!r:.40}, attendu {pct(want_s_21)} : train_scratch(X, y, seed=seed), puis accuracy sur le test.")

with checked("B1.21"):
    need("B1.21", "make_full_19", "fine_tune_19")
    seen_21, real_ft_21 = {}, fine_tune_19

    def spy_fine_tune_21(model, train, val, epochs, head_lr, gamma, t_warmup, patience, batch_size=32, seed=0):
        seen_21.update(model=model, n=len(train[0]), val=val[0] is X_VAL, epochs=epochs, head_lr=head_lr, gamma=gamma,
                       t_warmup=t_warmup, patience=patience, batch_size=batch_size, seed=seed)
        model.eval()
        return {"train_loss": [], "val_acc": [], "lr": [], "best_epoch": 0}

    fine_tune_19 = spy_fine_tune_21                 # no training here: the check only reads the arguments
    try:
        acc_f_21 = finetune_21(X_TRAIN[nested(5)], Y_TRAIN[nested(5)], X_TEST[:20], Y_TEST[:20], seed=4)
    finally:
        fine_tune_19 = real_ft_21
    if not returned("B1.21", "finetune_21", acc_f_21):
        raise StopCheck
    want_f_21 = {"n": 50, "val": True, "epochs": max(FT_EPOCHS, math.ceil(40 / 2)), "head_lr": 1e-3, "gamma": 0.2,
                 "t_warmup": 2, "patience": 2, "batch_size": 32, "seed": 4}
    got_f_21 = {k: seen_21.get(k) for k in want_f_21}
    verdict("B1.21", got_f_21 == want_f_21, "finetune_21 : la recette FT_RECIPE_21, une epoch de warmup, au moins 40 pas, "
            "la validation X_VAL.", f"finetune_21 sur 50 images : arguments de fine_tune_19 {got_f_21}, attendu {want_f_21}.")
    if seen_21.get("model") is not None:
        want_acc_21 = evaluate(seen_21["model"], X_TEST[:20], Y_TEST[:20])
        verdict("B1.21", isinstance(acc_f_21, (float, np.floating)) and abs(float(acc_f_21) - want_acc_21) < 1e-9,
                "finetune_21 rend l'accuracy de test du modèle fine-tuné.",
                f"finetune_21 rend {acc_f_21!r:.40}, attendu evaluate(model, X_test, y_test) = {want_acc_21}.")'''

EXPERIMENT_21 = r'''CURVE_PLAN_21 = ({10: (2011, 1, 2), 30: (2011, 1, 2), 100: (2011,)} if FAST_MODE else
                 {10: (2011, 1, 2), 30: (2011, 1, 2), 100: (2011, 1, 2), 300: (2011,), 1000: (2011,)})
with checked("B1.21"):
    need("B1.21", "learning_curve_21", "summarize_21", "probe_21", "scratch_21")
    start_21 = time.perf_counter()
    methods_21 = {"linear probe": probe_21, "from scratch": scratch_21}
    if not FAST_MODE:                              # 🚀 the fine-tunings: hours on a CPU, minutes on a Colab GPU
        methods_21["fine-tuning complet"] = finetune_21
    curves_21 = {name: summarize_21(learning_curve_21(fn, CURVE_PLAN_21, (X_TEST, Y_TEST)))
                 for name, fn in methods_21.items()}
    print(f"mesuré maintenant ({time.perf_counter() - start_21:.0f} s) :")
    for name_21, curve_21 in curves_21.items():
        print(f"  {name_21:<20}", " ; ".join(f"{k} : {pct(m)} ± {fr(100 * s, 1)} ({n})" for k, (m, s, n) in curve_21.items()))
    history_21 = unpack("{CURVES_21}")             # the whole protocol, precomputed at 96 pixels (history_chB1.py)
    print("précalculé (96 pixels, mêmes fonctions, jusqu'à 1 000 images par classe) :")
    for name_21, curve_21 in history_21.items():
        print(f"  {name_21:<20}", " ; ".join(f"{k} : {pct(m)} ± {fr(100 * s, 1)} ({n})" for k, (m, s, n) in curve_21.items()))
    colors_21 = {"linear probe": "C0", "from scratch": "C3", "fine-tuning complet": "C2"}
    plt.figure(figsize=(7.5, 4.2))
    for name_21, curve_21 in history_21.items():
        k_21 = [int(k) for k in curve_21]
        plt.errorbar(k_21, [v[0] for v in curve_21.values()], yerr=[v[1] for v in curve_21.values()], fmt="o--",
                     color=colors_21[name_21], alpha=0.45, capsize=3, label=f"{name_21} (précalculé)")
    for name_21, curve_21 in curves_21.items():
        plt.errorbar(list(curve_21), [v[0] for v in curve_21.values()], yerr=[v[1] for v in curve_21.values()], fmt="s-",
                     color=colors_21[name_21], capsize=3, label=f"{name_21} (ton code)")
    plt.xscale("log")
    plt.xlabel("images d'entraînement par classe (échelle log)")
    plt.ylabel(f"accuracy sur les {len(Y_TEST)} images de test")
    plt.title("Courbes d'apprentissage sur CIFAR-10 (barres : écart-type sur les tirages)", fontsize=10)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()'''

WIDGET_21 = r"""# 🎛️ Provided manipulation: the three strategies at one training-set size (precomputed at 96 pixels, B1.21)
STRATEGIES_W = unpack("{CURVES_W}")    # {strategy: {images per class: [mean, std, draws]}}


def draw_strategies(ax, images_par_classe=10):
    k = str(images_par_classe)
    names = ["from scratch", "linear probe", "fine-tuning complet"]
    means = [STRATEGIES_W[n][k][0] for n in names]
    stds = [STRATEGIES_W[n][k][1] for n in names]
    draws = [STRATEGIES_W[n][k][2] for n in names]
    colors = [wb.plot.TEXT_MUTED, wb.plot.CATEGORICAL[0], wb.plot.CATEGORICAL[1]]
    ax.bar(range(3), means, yerr=stds, capsize=4, color=colors, width=0.62)
    for i, (m, d) in enumerate(zip(means, draws)):
        ax.text(i, m - 0.03, f"{fr(100 * m, 1)} %\n({d} tirage{'s' if d > 1 else ''})", ha="center", va="top",
                fontsize=8, color="white")
    best = int(np.argmax(means[1:])) + 1
    ax.annotate("", xy=(best, means[best] + 0.04), xytext=(0, means[0] + 0.04),
                arrowprops=dict(arrowstyle="->", color=wb.plot.TEXT, lw=1.2))
    ax.text(1, 1.17, f"gain du pré-entraînement : +{fr(100 * (means[best] - means[0]), 1)} points",
            ha="center", va="top", fontsize=8.5)
    ax.set_xticks(range(3), ["from\nscratch", "linear\nprobe", "fine-tuning\ncomplet"], fontsize=8.5)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.set_ylabel("accuracy de test")


wbw.explore(draw_strategies, images_par_classe=[10, 30, 100, 300, 1000],
            grid={"images_par_classe": [10, 30, 100, 1000]}, sharey=True,
            labels={"images_par_classe": "{} images par classe"})
plt.show()"""

GIVEN_22 = r'''# Fashion-MNIST, the far domain: the same nested, stratified subsets, a fixed test, cached block embeddings
FM_SIZE = 64 if FAST_MODE else SIZE          # the side of the enlarged clothes for the frozen ResNet-18
FM_TEST_PER_CLASS = 100 if FAST_MODE else 1000
XF_TE_22, YF_TE_22 = wb.datasets.load_fashion_mnist_subset(FM_TEST_PER_CLASS, "test")


def fm_embeddings(images):
    """{"layer3": (N, 256), "layer4": (N, 512)}: the global average pooling of those two blocks of the reference
    ResNet-18 for grayscale images (N, 28, 28) enlarged to FM_SIZE pixels; one pass, computed once (cache)."""
    return transfer.cached_block_embeddings(RESNET, images, size=FM_SIZE, blocks=("layer3", "layer4"), subset="fmnist",
                                            verbose=False)


print(f"Fashion-MNIST : test de {len(XF_TE_22)} images ; embeddings à {FM_SIZE} pixels")'''

TODO_22 = r'''def fm_probe_22(block):
    """A fit_eval function (X, y, X_test, y_test, seed=0) -> test accuracy for Fashion-MNIST: your probe_13 with
    C = 0.01 on fm_embeddings(images)[block] ("layer3" or "layer4"), the backbone frozen."""
    raise NotImplementedError("fm_probe_22")


def fm_scratch_22(X, y, X_test, y_test, seed=0):
    """Test accuracy of the from-scratch baseline on grayscale images: train_scratch(X, y, seed=seed), then its
    accuracy on the test."""
    raise NotImplementedError("fm_scratch_22")'''

SOLUTION_22 = r'''def fm_probe_22(block):
    """A fit_eval function (X, y, X_test, y_test, seed=0) -> test accuracy for Fashion-MNIST: your probe_13 with
    C = 0.01 on fm_embeddings(images)[block] ("layer3" or "layer4"), the backbone frozen."""
    def fit_eval(X, y, X_test, y_test, seed=0):
        return probe_13(fm_embeddings(X)[block], y, fm_embeddings(X_test)[block], y_test, C=0.01)
    return fit_eval


def fm_scratch_22(X, y, X_test, y_test, seed=0):
    """Test accuracy of the from-scratch baseline on grayscale images: train_scratch(X, y, seed=seed), then its
    accuracy on the test."""
    return train_scratch(X, y, seed=seed).accuracy(X_test, y_test)'''

CHECK_22 = r'''with checked("B1.22"):
    Xs_22, ys_22 = wb.datasets.load_fashion_mnist_subset(2, "train", 9)
    fe_22 = fm_probe_22("layer3")
    if not returned("B1.22", "fm_probe_22", fe_22):
        raise StopCheck
    if not callable(fe_22):
        print(f"❌ Ex B1.22 : fm_probe_22(block) doit rendre une fonction fit_eval, reçu {type(fe_22).__name__}.")
        raise StopCheck
    for block_22 in ("layer3", "layer4"):
        got_22 = fm_probe_22(block_22)(Xs_22, ys_22, XF_TE_22[:200], YF_TE_22[:200], seed=9)
        want_22 = reference_probe(fm_embeddings(Xs_22)[block_22], ys_22, fm_embeddings(XF_TE_22[:200])[block_22],
                                  YF_TE_22[:200], C=0.01)
        verdict("B1.22", isinstance(got_22, (float, np.floating)) and abs(float(got_22) - want_22) < 0.006,
                f"fm_probe_22(\"{block_22}\") : {pct(float(got_22))}, comme le probe de référence sur ce bloc.",
                f"fm_probe_22(\"{block_22}\") : {got_22!r:.40}, attendu {pct(want_22)} (probe_13, C = 0,01, sur fm_embeddings(...)"
                f"[\"{block_22}\"]).")
    steps_22 = scratch_steps                          # a short training (20 steps): the check compares, it does not train
    scratch_steps = lambda n, batch_size=32: 20
    try:
        got_s_22 = fm_scratch_22(Xs_22, ys_22, XF_TE_22[:200], YF_TE_22[:200], seed=9)
        want_s_22 = train_scratch(Xs_22, ys_22, seed=9).accuracy(XF_TE_22[:200], YF_TE_22[:200])
    finally:
        scratch_steps = steps_22
    verdict("B1.22", isinstance(got_s_22, (float, np.floating)) and abs(float(got_s_22) - want_s_22) < 1e-9,
            f"fm_scratch_22 : {pct(float(got_s_22))}, comme train_scratch avec la même graine.",
            f"fm_scratch_22 : {got_s_22!r:.40}, attendu {pct(want_s_22)}.")'''

EXPERIMENT_22 = r'''FM_PLAN_22 = ({10: (2011, 1), 100: (2011,), 300: (2011,)} if FAST_MODE else
              {10: (2011, 1, 2), 30: (2011, 1, 2), 100: (2011, 1, 2), 300: (2011,), 1000: (2011,)})
with checked("B1.22"):
    need("B1.22", "learning_curve_21", "summarize_21", "fm_probe_22", "fm_scratch_22")
    start_22 = time.perf_counter()
    methods_22 = {"from scratch": fm_scratch_22, "probe layer4 (gelé)": fm_probe_22("layer4"),
                  "probe layer3 (gelé)": fm_probe_22("layer3")}
    if not FAST_MODE and globals().get("train_partial_17") is not None:   # 🚀 the partial fine-tuning of B1.17

        def fm_partial_22(X, y, X_test, y_test, seed=0):
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                model = make_partial_17()
                train_partial_17(model, X, y, max(FT_EPOCHS, math.ceil(40 / math.ceil(len(X) / 32))), 1e-3, 0.1, seed=seed)
            return evaluate(model, X_test, y_test)

        methods_22["layer4 + tête fine-tunés"] = fm_partial_22
    curves_22 = {name: summarize_21(learning_curve_21(fn, FM_PLAN_22, (XF_TE_22, YF_TE_22),
                                                      load=wb.datasets.load_fashion_mnist_subset))
                 for name, fn in methods_22.items()}
    print(f"Fashion-MNIST, mesuré maintenant ({time.perf_counter() - start_22:.0f} s) :")
    for name_22, curve_22 in curves_22.items():
        print(f"  {name_22:<26}", " ; ".join(f"{k} : {pct(m)}" + (f" ± {fr(100 * s, 1)}" if n > 1 else "")
                                              for k, (m, s, n) in curve_22.items()))
    history_22 = unpack("{CURVES_22}")
    print(f"précalculé ({FM_SIZE if FAST_MODE else 64} pixels pour le ResNet, mêmes fonctions, jusqu'à 1 000 images par classe) :")
    for name_22, curve_22 in history_22.items():
        print(f"  {name_22:<26}", " ; ".join(f"{k} : {pct(m)}" for k, (m, s, n) in curve_22.items()))
    colors_22 = {"from scratch": "C3", "probe layer4 (gelé)": "C0", "probe layer3 (gelé)": "C1", "layer4 + tête fine-tunés": "C2"}
    plt.figure(figsize=(7.5, 4.2))
    for name_22, curve_22 in history_22.items():
        plt.plot([int(k) for k in curve_22], [v[0] for v in curve_22.values()], "o--", color=colors_22[name_22], alpha=0.45,
                 label=f"{name_22} (précalculé)")
    for name_22, curve_22 in curves_22.items():
        plt.plot(list(curve_22), [v[0] for v in curve_22.values()], "s-", color=colors_22[name_22], label=f"{name_22} (ton code)")
    plt.xscale("log")
    plt.xlabel("images d'entraînement par classe (échelle log)")
    plt.ylabel(f"accuracy sur les {len(YF_TE_22)} images de test")
    plt.title("Fashion-MNIST : transfert depuis ImageNet contre CNN from scratch", fontsize=10)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()'''

TODO_23 = r'''def imagenet_agreement_23(model, reference, images, size=SIZE, batch_size=128):
    """The top-1 agreement (a float in [0, 1]) between two ImageNet classifiers on uint8 CIFAR-10 images:
    - the backbone of `model` (a fine-tuned ResNet-18 whose fc is a 10-class head), topped with the ImageNet head of
      `reference` (reference.fc), instead of its own head;
    - `reference` itself (the pre-trained ResNet-18, ImageNet head included).
    Both in eval() mode, without gradient, the images prepared by to_input(batch, size). `model` is left unchanged:
    its head, its weights and its mode."""
    raise NotImplementedError("imagenet_agreement_23")'''

ANSWERS_23 = r'''# What you read in the table of the previous cell (the values: a letter between quotes, then True or False)
kept19_23 = ...         # a) the agreement of MODEL_19 (whole network fine-tuned): "A" below 30 %, "B" from 30 to 70 %,
                        #    "C" above 70 %
partial_more_23 = ...   # b) True or False: MODEL_17 (only layer4 and the head trained) keeps more ImageNet predictions
                        #    than MODEL_19'''

SOLUTION_23 = r'''def imagenet_agreement_23(model, reference, images, size=SIZE, batch_size=128):
    """The top-1 agreement (a float in [0, 1]) between two ImageNet classifiers on uint8 CIFAR-10 images:
    - the backbone of `model` (a fine-tuned ResNet-18 whose fc is a 10-class head), topped with the ImageNet head of
      `reference` (reference.fc), instead of its own head;
    - `reference` itself (the pre-trained ResNet-18, ImageNet head included).
    Both in eval() mode, without gradient, the images prepared by to_input(batch, size). `model` is left unchanged:
    its head, its weights and its mode."""
    old = copy.deepcopy(model).cpu().eval()             # a copy: the model of the learner keeps its 10-class head
    old.fc = copy.deepcopy(reference.fc).cpu()          # the ImageNet head put back on the fine-tuned backbone
    reference = reference.cpu().eval()
    same = 0
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            x = to_input(images[i:i + batch_size], size)
            same += int((old(x).argmax(1) == reference(x).argmax(1)).sum())
    return same / len(images)'''

CHECK_23 = r'''with checked("B1.23"):
    # a known case: a copy of the pre-trained network, ImageNet head replaced by a 10-class head, layer4 shifted
    toy_23 = copy.deepcopy(RESNET.full).eval()
    toy_23.fc = nn.Linear(512, 10)
    with torch.no_grad(), torch.random.fork_rng():
        torch.manual_seed(23)
        for p_23 in toy_23.layer4.parameters():
            p_23.add_(0.005 * torch.randn_like(p_23))
    toy_23.train()
    fc_before_23 = toy_23.fc.weight.detach().clone()
    images_23 = X_TEST[nested(10, "test")]
    grad_23 = []
    def grad_mode_23(module, inputs, output):         # returns None: the output is kept
        grad_23.append(torch.is_grad_enabled())

    hook_23 = RESNET.full.conv1.register_forward_hook(grad_mode_23)
    try:
        got_23 = imagenet_agreement_23(toy_23, RESNET.full, images_23, size=64)
    finally:
        hook_23.remove()
    if any(grad_23):
        print("❌ Ex B1.23 : les passes avant se font avec le calcul du gradient : le contrat demande « sans gradient » "
              "(torch.no_grad() ou torch.inference_mode()).")
    if not returned("B1.23", "imagenet_agreement_23", got_23):
        raise StopCheck
    ref_23 = copy.deepcopy(toy_23).eval()
    ref_23.fc = RESNET.full.fc
    with torch.inference_mode():
        x_23 = to_input(images_23, 64)
        want_23 = int((ref_23(x_23).argmax(1) == RESNET.full(x_23).argmax(1)).sum()) / len(images_23)
    if isinstance(got_23, bool) or not isinstance(got_23, (float, np.floating)):
        print(f"❌ Ex B1.23 : attendu une part (un float entre 0 et 1), reçu {got_23!r:.60}.")
        raise StopCheck
    verdict("B1.23", abs(float(got_23) - want_23) < 1e-6,
            f"sur 100 images et un réseau dont layer4 a bougé : accord {pct(float(got_23))}, comme attendu.",
            f"accord {pct(float(got_23))}, attendu {pct(want_23)}"
            + (" : c'est la part de 1 si tout est compté comme accord ; compares-tu bien des classes ImageNet ?" if got_23 == 1 else
               " : as-tu remis la tête ImageNet de reference sur le backbone de model, en mode eval() ?"))
    verdict("B1.23", toy_23.fc.out_features == 10 and torch.equal(toy_23.fc.weight.detach(), fc_before_23) and toy_23.training,
            "model est intact : sa tête à 10 classes et son mode train().",
            "model a changé (sa tête, ses poids ou son mode) : travaille sur une copie (copy.deepcopy).")'''

EXPERIMENT_23 = r'''with checked("B1.23"):
    need("B1.23", "imagenet_agreement_23")
    images_23 = X_TEST[nested(50, "test")]           # 500 test images of CIFAR-10
    rows_23 = {"réseau pré-entraîné (contrôle)": RESNET.full}
    for name_23, ex_23, label_23 in (("MODEL_17", "B1.17", "MODEL_17 : layer4 + tête (B1.17)"),
                                     ("MODEL_19", "B1.19", "MODEL_19 : tout le réseau (B1.19)")):
        if globals().get(name_23) is None:
            print(f"⏳ Ex B1.23 : {name_23} n'existe pas encore : fais d'abord Ex {ex_23} (sa cellule d'expérience le crée).")
        else:
            rows_23[label_23] = globals()[name_23]
    for label_23, model_23 in rows_23.items():
        a_23 = imagenet_agreement_23(model_23, RESNET.full, images_23)
        print(f"{label_23:<38} accord top-1 avec les prédictions ImageNet d'origine : {pct(a_23)}")'''

CHECK_23B = r'''for id_23, value_23 in (("B1.23a", kept19_23), ("B1.23b", partial_more_23)):
    with wb.attempt(id_23):
        wb.check(id_23, value_23)'''

# --- Part D -----------------------------------------------------------------------------------------------------------
GIVEN_24 = r'''# CLIP ViT-B/32 (≈ 600 Mo the first time) and the test images of part D
CLIP = transfer.try_backbone("clip_b32", "B1.24")       # None, with a ⏳ line, when CLIP cannot be downloaded
D_PER_CLASS = 50 if FAST_MODE else TEST_PER_CLASS        # test images per class for the zero-shot and the few-shot
idx_D = nested(D_PER_CLASS, "test")
X_D, Y_D = X_TEST[idx_D], Y_TEST[idx_D]
# the image embeddings of CLIP (224 pixels, its own statistics), computed once (≈ 25 s in fast mode), then cached
CLIP_D = None if CLIP is None else transfer.cached_embeddings(CLIP, X_D, size=224, subset="test", verbose=False)
CLIP_SCALE = None if CLIP is None else float(CLIP.full.logit_scale.exp())   # s, read in the trained weights
# the 18 templates of the CLIP authors for CIFAR-10 (github.com/openai/CLIP, data/prompts.md)
CLIP_TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a black and white photo of a {}.",
                  "a low contrast photo of a {}.", "a high contrast photo of a {}.", "a bad photo of a {}.",
                  "a good photo of a {}.", "a photo of a small {}.", "a photo of a big {}.", "a photo of the {}.",
                  "a blurry photo of the {}.", "a black and white photo of the {}.", "a low contrast photo of the {}.",
                  "a high contrast photo of the {}.", "a bad photo of the {}.", "a good photo of the {}.",
                  "a photo of the small {}.", "a photo of the big {}."]
if CLIP is not None:
    print(f"CLIP : embeddings d'image {CLIP_D.shape} pour {len(X_D)} images de test ; s = exp(logit_scale) = {fr(CLIP_SCALE, 2)}")'''

TODO_24 = r'''def text_embeddings_24(model, processor, classnames, templates):
    """The CLIP text vector of each class: a float32 NumPy array (K, 512) whose rows have a norm of 1.

    For a class c: the texts template.format(c) for every template, encoded by model.get_text_features(
    **processor(text=texts, return_tensors="pt", padding=True)) (its .pooler_output with transformers 5), each vector
    divided by its norm, then their mean, divided again by its norm. Without gradient."""
    raise NotImplementedError("text_embeddings_24")


def zero_shot_24(image_emb, text_emb, scale):
    """The zero-shot probabilities, a float NumPy array (N, K): for each image, the softmax over the K classes of
    scale x cos(image, class). image_emb (N, d) and text_emb (K, d) are NumPy arrays, not necessarily normalised."""
    raise NotImplementedError("zero_shot_24")'''

SOLUTION_24 = r'''def text_embeddings_24(model, processor, classnames, templates):
    """The CLIP text vector of each class: a float32 NumPy array (K, 512) whose rows have a norm of 1.

    For a class c: the texts template.format(c) for every template, encoded by model.get_text_features(
    **processor(text=texts, return_tensors="pt", padding=True)) (its .pooler_output with transformers 5), each vector
    divided by its norm, then their mean, divided again by its norm. Without gradient."""
    rows = []
    with torch.inference_mode():
        for name in classnames:
            out = model.get_text_features(**processor(text=[t.format(name) for t in templates], return_tensors="pt",
                                                      padding=True))
            v = out.pooler_output if hasattr(out, "pooler_output") else out      # transformers 5: an output object
            v = v / v.norm(dim=-1, keepdim=True)                                 # each sentence on the unit sphere...
            v = v.mean(dim=0)                                                    # ...the mean of the templates...
            rows.append(v / v.norm())                                            # ...back on the unit sphere
    return torch.stack(rows).float().numpy()


def zero_shot_24(image_emb, text_emb, scale):
    """The zero-shot probabilities, a float NumPy array (N, K): for each image, the softmax over the K classes of
    scale x cos(image, class). image_emb (N, d) and text_emb (K, d) are NumPy arrays, not necessarily normalised."""
    u = image_emb / np.linalg.norm(image_emb, axis=1, keepdims=True)
    v = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)
    z = scale * (u @ v.T)                                                        # (N, K) logits
    z = z - z.max(axis=1, keepdims=True)                                         # a stable softmax (ch. 17)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)'''

CHECK_24 = r'''def softmax_rows_24(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


with checked("B1.24"):
    rng_24 = np.random.default_rng(24)
    u_24 = rng_24.normal(size=(6, 8)) * rng_24.uniform(0.5, 3, size=(6, 1))     # image embeddings of various norms
    v_24 = rng_24.normal(size=(3, 8)) * rng_24.uniform(0.5, 3, size=(3, 1))
    cos_24 = (u_24 / np.linalg.norm(u_24, axis=1, keepdims=True)) @ (v_24 / np.linalg.norm(v_24, axis=1, keepdims=True)).T
    for scale_24 in (100.0, 1.0):
        got_24 = zero_shot_24(u_24.copy(), v_24.copy(), scale_24)
        if not returned("B1.24", "zero_shot_24", got_24):
            raise StopCheck
        got_24 = np.asarray(got_24, dtype=float)
        want_24 = softmax_rows_24(scale_24 * cos_24)
        if got_24.shape != want_24.shape:
            print(f"❌ Ex B1.24 : zero_shot_24 sur 6 images et 3 classes : attendu la forme {want_24.shape}, reçu {got_24.shape}.")
            raise StopCheck
        if not np.allclose(got_24, want_24, atol=1e-6):
            v_unit_24 = v_24 / np.linalg.norm(v_24, axis=1, keepdims=True)
            u_unit_24 = u_24 / np.linalg.norm(u_24, axis=1, keepdims=True)
            hints_24 = [(softmax_rows_24(scale_24 * (u_24 @ v_24.T)), "divise chaque embedding par sa norme : on compare des cosinus"),
                        (softmax_rows_24(scale_24 * (u_24 @ v_unit_24.T)), "divise aussi les embeddings d'image par leur norme"),
                        (softmax_rows_24(scale_24 * (u_unit_24 @ v_24.T)), "divise aussi les vecteurs de texte par leur norme"),
                        (softmax_rows_24(cos_24), "multiplie les cosinus par scale avant la softmax"),
                        ((lambda e: e / e.sum(axis=0, keepdims=True))(np.exp(scale_24 * cos_24 - (scale_24 * cos_24).max())),
                         "la softmax se fait sur les classes, pour chaque image (axis=1)")]
            why_24 = next((m for w, m in hints_24 if np.allclose(got_24, w, atol=1e-6)),
                          "la softmax se fait sur les classes, pour chaque image : chaque ligne doit sommer à 1"
                          if not np.allclose(got_24.sum(axis=1), 1) else "relis la formule du zéro-shot (§201.8)")
            print(f"❌ Ex B1.24 : zero_shot_24 avec scale = {fr(scale_24, 0)} ne rend pas les probabilités attendues : {why_24}.")
            raise StopCheck
    verdict("B1.24", True, "zero_shot_24 : softmax sur les classes de scale × cosinus, pour des embeddings de normes quelconques.", "")

with checked("B1.24"):
    if CLIP is None:
        print("⏳ Ex B1.24 : CLIP n'a pas pu être chargé ici : text_embeddings_24 est à valider sur Colab.")
        raise StopCheck
    names_24, temps_24 = ["cat", "truck"], ["a photo of a {}.", "a drawing of a {}."]
    got_t_24 = text_embeddings_24(CLIP.full, CLIP.processor, names_24, temps_24)
    if not returned("B1.24", "text_embeddings_24", got_t_24):
        raise StopCheck
    with torch.inference_mode():
        raw_24 = CLIP.full.get_text_features(**CLIP.processor(text=[t.format(c) for c in names_24 for t in temps_24],
                                                              return_tensors="pt", padding=True))
    raw_24 = (raw_24.pooler_output if hasattr(raw_24, "pooler_output") else raw_24).numpy().reshape(2, 2, -1)
    unit_24 = raw_24 / np.linalg.norm(raw_24, axis=-1, keepdims=True)
    want_t_24 = unit_24.mean(axis=1)
    want_t_24 = want_t_24 / np.linalg.norm(want_t_24, axis=1, keepdims=True)
    if not isinstance(got_t_24, np.ndarray):
        print(f"❌ Ex B1.24 : text_embeddings_24 doit rendre un tableau NumPy, reçu {type(got_t_24).__name__}"
              + (" (convertis avec .numpy())." if torch.is_tensor(got_t_24) else "."))
        raise StopCheck
    if got_t_24.shape != want_t_24.shape:
        print(f"❌ Ex B1.24 : 2 classes : attendu la forme {want_t_24.shape}, reçu {got_t_24.shape}.")
        raise StopCheck
    if not np.allclose(got_t_24, want_t_24, atol=1e-4):
        mean_raw_24 = raw_24.mean(axis=1)
        hints_t_24 = [(mean_raw_24 / np.linalg.norm(mean_raw_24, axis=1, keepdims=True),
                       "divise chaque vecteur de phrase par sa norme AVANT la moyenne"),
                      (unit_24.mean(axis=1), "divise la moyenne par sa norme : chaque ligne doit être de norme 1"),
                      (unit_24[:, 0], "fais la moyenne sur TOUS les gabarits")]
        why_t_24 = next((m for w, m in hints_t_24 if np.allclose(got_t_24, w, atol=1e-4)),
                        "chaque gabarit se remplit avec le nom de la classe (template.format(c)) ; relis le contrat")
        print(f"❌ Ex B1.24 : text_embeddings_24 ne rend pas les vecteurs attendus : {why_t_24}.")
        raise StopCheck
    verdict("B1.24", got_t_24.dtype == np.float32, "text_embeddings_24 : un vecteur par classe, moyenne des gabarits normalisés, "
            "de norme 1, en float32.", f"text_embeddings_24 rend du {got_t_24.dtype}, attendu float32.")'''

EXPERIMENT_24 = r'''with checked("B1.24"):
    if CLIP is None:
        print("⏳ Ex B1.24 : CLIP absent : le zéro-shot est à valider sur Colab.")
        raise StopCheck
    need("B1.24", "text_embeddings_24", "zero_shot_24")
    sets_24 = {"nom seul": ["{}"], "un gabarit": ["a photo of a {}."], f"{len(CLIP_TEMPLATES)} gabarits": CLIP_TEMPLATES}
    for label_24, temps_24 in sets_24.items():
        V_24 = text_embeddings_24(CLIP.full, CLIP.processor, list(CLASSES), temps_24)
        P_24 = zero_shot_24(CLIP_D, V_24, CLIP_SCALE)
        print(f"{label_24:<12} : accuracy {pct(np.mean(P_24.argmax(1) == Y_D))} sur {len(Y_D)} images de test ; "
              f"probabilité moyenne de la classe choisie {fr(P_24.max(1).mean(), 2)}")
    TEXT_24 = V_24                                   # the class vectors of the 18 templates, reused by B1.25
    P1_24 = zero_shot_24(CLIP_D, TEXT_24, 1.0)
    print(f"même ensemble avec s = 1 : même accuracy {pct(np.mean(P1_24.argmax(1) == Y_D))}, probabilité moyenne de la classe "
          f"choisie {fr(P1_24.max(1).mean(), 3)}")
    per_class_24 = [np.mean(P_24.argmax(1)[Y_D == c] == c) for c in range(10)]
    print("par classe (18 gabarits) :", " ; ".join(f"{CLASSES[c]} {pct(a, 0)}" for c, a in enumerate(per_class_24)))'''

GIVEN_25 = r'''# The support pool of the few-shot: 16 training images per class, embedded once by DINOv2 and by CLIP
SHOTS_25 = (1, 2, 4, 8, 16)
DRAWS_25 = 10 if FAST_MODE else 20
idx_S25 = nested(16)
XS_25, YS_25 = X_TRAIN[idx_S25], Y_TRAIN[idx_S25]
DINO_S_25 = None if DINO is None else transfer.cached_embeddings(DINO, XS_25, size=DINO_SIZE, subset="train", verbose=False)
DINO_D_25 = None if DINO is None else DINO_TEST[idx_D]               # the 500 test images of B1.24, by DINOv2
CLIP_S_25 = None if CLIP is None else transfer.cached_embeddings(CLIP, XS_25, size=224, subset="train", verbose=False)


def draw_support(labels, k, draw, seed=0):
    """The positions (sorted) of k examples of each class of `labels` for the draw number `draw`: always the same for
    the same (seed, k, draw)."""
    labels = np.asarray(labels)
    return np.sort(np.concatenate([np.random.default_rng([seed, k, draw, int(c)]).choice(np.flatnonzero(labels == c), k,
                                                                                        replace=False)
                                   for c in np.unique(labels)]))


print(f"support : {len(XS_25)} images (16 par classe) ; requêtes : les {len(Y_D)} images de test de B1.24")'''

TODO_25 = r'''def prototypes_25(emb, labels, n_classes=10):
    """The prototype of each class: the mean of the L2-normalised embeddings of its examples, shape (n_classes, d)."""
    raise NotImplementedError("prototypes_25")


def predict_25(emb, protos):
    """For each embedding, the class (an int) of the prototype with the largest cosine."""
    raise NotImplementedError("predict_25")


def few_shot_25(support, query, shots, draws, seed=0):
    """[{"shots": k, "mean": float, "std": float}] for each k of `shots`, in that order. support and query are pairs
    (embeddings, labels). For each draw d in range(draws): the prototypes of the support examples at the positions
    draw_support(support_labels, k, d, seed), then the accuracy of predict_25 on the query; mean and std (np.std,
    ddof = 0) of the `draws` accuracies."""
    raise NotImplementedError("few_shot_25")'''

SOLUTION_25 = r'''def _unit(a):
    a = np.asarray(a, dtype=float)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def prototypes_25(emb, labels, n_classes=10):
    """The prototype of each class: the mean of the L2-normalised embeddings of its examples, shape (n_classes, d)."""
    emb, labels = _unit(emb), np.asarray(labels)
    return np.stack([emb[labels == c].mean(axis=0) for c in range(n_classes)])


def predict_25(emb, protos):
    """For each embedding, the class (an int) of the prototype with the largest cosine."""
    return (_unit(emb) @ _unit(protos).T).argmax(axis=1)


def few_shot_25(support, query, shots, draws, seed=0):
    """[{"shots": k, "mean": float, "std": float}] for each k of `shots`, in that order. support and query are pairs
    (embeddings, labels). For each draw d in range(draws): the prototypes of the support examples at the positions
    draw_support(support_labels, k, d, seed), then the accuracy of predict_25 on the query; mean and std (np.std,
    ddof = 0) of the `draws` accuracies."""
    (E_s, y_s), (E_q, y_q) = support, query
    rows = []
    for k in shots:
        accs = []
        for d in range(draws):
            pos = draw_support(y_s, k, d, seed)
            accs.append(np.mean(predict_25(E_q, prototypes_25(E_s[pos], y_s[pos])) == y_q))
        rows.append({"shots": k, "mean": float(np.mean(accs)), "std": float(np.std(accs))})
    return rows'''

CHECK_25 = r'''ok_25 = False                         # becomes True once prototypes_25 and predict_25 pass
with checked("B1.25"):
    rng_25 = np.random.default_rng(25)
    E_25 = rng_25.normal(size=(12, 5)) * rng_25.uniform(0.2, 5, size=(12, 1))   # embeddings of very different norms
    y_25 = np.array([0, 1, 2] * 4)
    got_p_25 = prototypes_25(E_25.copy(), y_25.copy(), 3)
    if not returned("B1.25", "prototypes_25", got_p_25):
        raise StopCheck
    unit_25 = E_25 / np.linalg.norm(E_25, axis=1, keepdims=True)
    want_p_25 = np.stack([unit_25[y_25 == c].mean(0) for c in range(3)])
    if np.shape(got_p_25) != want_p_25.shape:
        print(f"❌ Ex B1.25 : prototypes_25 (12 exemples, 3 classes, d = 5) : attendu la forme {want_p_25.shape}, reçu {np.shape(got_p_25)}.")
        raise StopCheck
    raw_25 = np.stack([E_25[y_25 == c].mean(0) for c in range(3)])
    ok_p_25 = np.allclose(np.asarray(got_p_25, dtype=float), want_p_25, atol=1e-6)
    verdict("B1.25", ok_p_25, "prototypes_25 : la moyenne des embeddings normalisés de chaque classe.",
            "prototypes_25 : " + ("normalise chaque embedding AVANT la moyenne (ici, la moyenne des embeddings bruts)."
                                  if np.allclose(np.asarray(got_p_25, dtype=float), raw_25, atol=1e-6) else
                                  "ce n'est pas la moyenne des embeddings normalisés de chaque classe."))
    q_25 = rng_25.normal(size=(9, 5)) * rng_25.uniform(0.2, 5, size=(9, 1))
    protos_25 = rng_25.normal(size=(3, 5)) * np.array([[0.1], [1.0], [8.0]])   # prototypes of very different norms
    got_c_25 = predict_25(q_25.copy(), protos_25.copy())
    if not returned("B1.25", "predict_25", got_c_25):
        raise StopCheck
    want_c_25 = ((q_25 / np.linalg.norm(q_25, axis=1, keepdims=True))
                 @ (protos_25 / np.linalg.norm(protos_25, axis=1, keepdims=True)).T).argmax(1)
    ok_25 = ok_p_25 and np.shape(got_c_25) == want_c_25.shape and np.array_equal(np.asarray(got_c_25), want_c_25)
    verdict("B1.25", np.array_equal(np.asarray(got_c_25), want_c_25), "predict_25 : la classe du prototype au plus grand cosinus.",
            "predict_25 : " + ("ce sont les classes du plus grand produit scalaire : normalise les prototypes aussi (cosinus)."
                               if np.array_equal(np.asarray(got_c_25), (q_25 @ protos_25.T).argmax(1)) else
                               f"attendu {want_c_25.tolist()}, reçu {np.asarray(got_c_25).tolist()}."))

with checked("B1.25"):
    if not ok_25:
        print("⏳ Ex B1.25 : few_shot_25 se vérifie une fois prototypes_25 et predict_25 justes (cellule ci-dessus).")
        raise StopCheck
    rng_25 = np.random.default_rng(250)
    sup_25 = (rng_25.normal(size=(40, 6)), np.repeat(np.arange(10), 4))      # 10 classes, 4 support examples each
    qry_25 = (rng_25.normal(size=(30, 6)), rng_25.integers(0, 10, 30))
    got_f_25 = few_shot_25(sup_25, qry_25, (1, 3), draws=4, seed=7)
    if not returned("B1.25", "few_shot_25", got_f_25):
        raise StopCheck
    want_f_25 = []
    for k_25 in (1, 3):
        accs_25 = []
        for d_25 in range(4):
            pos_25 = draw_support(sup_25[1], k_25, d_25, 7)
            u_25 = sup_25[0][pos_25] / np.linalg.norm(sup_25[0][pos_25], axis=1, keepdims=True)
            m_25 = np.stack([u_25[sup_25[1][pos_25] == c].mean(0) for c in range(10)])
            pred_25 = (qry_25[0] / np.linalg.norm(qry_25[0], axis=1, keepdims=True) @ (m_25 / np.linalg.norm(m_25, axis=1, keepdims=True)).T).argmax(1)
            accs_25.append(np.mean(pred_25 == qry_25[1]))
        want_f_25.append({"shots": k_25, "mean": float(np.mean(accs_25)), "std": float(np.std(accs_25))})
    ok_f_25 = (isinstance(got_f_25, list) and len(got_f_25) == 2 and all(isinstance(r, dict) for r in got_f_25)
               and all(r.get("shots") == w["shots"] and math.isclose(r.get("mean", -1), w["mean"], abs_tol=1e-9)
                       and math.isclose(r.get("std", -1), w["std"], abs_tol=1e-9) for r, w in zip(got_f_25, want_f_25)))
    verdict("B1.25", ok_f_25, "few_shot_25 : une ligne par nombre d'exemples, la moyenne et l'écart-type sur les tirages de draw_support.",
            f"few_shot_25 (k = 1 et 3, 4 tirages, graine 7) : attendu {want_f_25}, reçu {got_f_25!r:.200} "
            "(relis le contrat : draw_support(labels, k, d, seed), np.std avec ddof = 0).")'''

EXPERIMENT_25 = r'''with checked("B1.25"):
    need("B1.25", "few_shot_25", "prototypes_25", "predict_25")
    if not globals().get("ok_25"):
        print("⏳ Ex B1.25 : l'expérience attend que prototypes_25 et predict_25 passent la vérification ci-dessus.")
        raise StopCheck
    models_25 = {name: emb for name, emb in (("DINOv2-small", (DINO_S_25, DINO_D_25)), ("CLIP B/32", (CLIP_S_25, CLIP_D)))
                 if emb[0] is not None}
    if not models_25:
        print("⏳ Ex B1.25 : ni DINOv2 ni CLIP n'ont pu être chargés : à valider sur Colab.")
        raise StopCheck
    if CLIP is None:
        print("⏳ Ex B1.25 : CLIP absent : seuls les prototypes de DINOv2 sont mesurés (à valider sur Colab).")
    curves_25 = {name: few_shot_25((S, YS_25), (Q, Y_D), SHOTS_25, DRAWS_25) for name, (S, Q) in models_25.items()}
    plt.figure(figsize=(7.5, 4.2))
    for name_25, rows_25 in curves_25.items():
        print(f"{name_25:<13}", " ; ".join(f"{r['shots']} : {pct(r['mean'])} ± {fr(100 * r['std'], 1)}" for r in rows_25))
        plt.errorbar([r["shots"] for r in rows_25], [r["mean"] for r in rows_25], yerr=[r["std"] for r in rows_25],
                     fmt="o-", capsize=3, label=f"prototypes {name_25}")
    if CLIP is not None and globals().get("TEXT_24") is not None:
        zero_25 = float(np.mean(predict_25(CLIP_D, TEXT_24) == Y_D))
        plt.axhline(zero_25, color="gray", ls="--", label="CLIP zéro-shot (18 gabarits, B1.24)")
        mixed_25 = []                                # the text vector of each class plus its prototype, renormalised
        for k_25 in SHOTS_25:
            accs_25 = []
            for d_25 in range(DRAWS_25):
                pos_25 = draw_support(YS_25, k_25, d_25)
                m_25 = prototypes_25(CLIP_S_25[pos_25], YS_25[pos_25])
                m_25 = m_25 / np.linalg.norm(m_25, axis=1, keepdims=True)
                accs_25.append(np.mean(predict_25(CLIP_D, TEXT_24 + m_25) == Y_D))
            mixed_25.append(float(np.mean(accs_25)))
        print(f"CLIP zéro-shot {pct(zero_25)} ; texte + prototype :", " ; ".join(f"{k} : {pct(a)}" for k, a in zip(SHOTS_25, mixed_25)))
        plt.plot(SHOTS_25, mixed_25, "s:", label="CLIP texte + prototype")
    plt.xscale("log", base=2)
    plt.xticks(SHOTS_25, [str(k) for k in SHOTS_25])
    plt.xlabel("exemples étiquetés par classe")
    plt.ylabel(f"accuracy sur {len(Y_D)} images de test")
    plt.title(f"Few-shot par prototypes ({DRAWS_25} tirages du support ; barres : écart-type)", fontsize=10)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()'''

GIVEN_26 = r'''# Three backbones for the comparison: the reference ResNet-18, MobileNetV3-small and DINOv2-small (frozen, eval())
MOBILE = transfer.load_backbone("mobilenet_v3_small")
BACKBONES_26 = {"MobileNetV3-small": (MOBILE, SIZE), "ResNet-18": (RESNET, SIZE)}
if DINO is not None:
    BACKBONES_26["DINOv2-small"] = (DINO, DINO_SIZE)
idx_26 = nested(16)                      # 16 training images per class (the support of B1.25) for each linear probe
val_26 = np.sort(np.concatenate([np.flatnonzero(Y_VAL == c)[:20] for c in range(10)]))   # 200 validation images
print(f"threads de PyTorch : {torch.get_num_threads()} ; backbones : {', '.join(BACKBONES_26)}")'''

TODO_26 = r'''def latency_ms_26(model, x, reps=20, warmup=3):
    """The time of one call model(x), in milliseconds: the MEDIAN of `reps` timed calls (time.perf_counter), after
    `warmup` calls that are not timed; the model in eval() mode, the calls under torch.inference_mode()."""
    raise NotImplementedError("latency_ms_26")


def size_26(model):
    """(number of parameters, their size in MB: the sum of numel x element_size of the parameters, divided by 1e6)."""
    raise NotImplementedError("size_26")


def profile_26(model, size, batch=32):
    """{"params", "mb", "latency_ms", "images_per_s"} of a backbone at size x size pixels: size_26; the latency of ONE
    image (a batch of 1, torch.randn(1, 3, size, size)); the throughput in images per second of batches of `batch`
    images (batch / the latency of such a batch, in seconds), with reps=5 and warmup=1 for the batches."""
    raise NotImplementedError("profile_26")'''

SOLUTION_26 = r'''def latency_ms_26(model, x, reps=20, warmup=3):
    """The time of one call model(x), in milliseconds: the MEDIAN of `reps` timed calls (time.perf_counter), after
    `warmup` calls that are not timed; the model in eval() mode, the calls under torch.inference_mode()."""
    model.eval()
    times = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)                                   # warm-up: allocations, choice of the algorithms
        for _ in range(reps):
            start = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))              # the median resists a background task


def size_26(model):
    """(number of parameters, their size in MB: the sum of numel x element_size of the parameters, divided by 1e6)."""
    params = list(model.parameters())
    return sum(p.numel() for p in params), sum(p.numel() * p.element_size() for p in params) / 1e6


def profile_26(model, size, batch=32):
    """{"params", "mb", "latency_ms", "images_per_s"} of a backbone at size x size pixels: size_26; the latency of ONE
    image (a batch of 1, torch.randn(1, 3, size, size)); the throughput in images per second of batches of `batch`
    images (batch / the latency of such a batch, in seconds), with reps=5 and warmup=1 for the batches."""
    n, mb = size_26(model)
    one = latency_ms_26(model, torch.randn(1, 3, size, size))
    many = latency_ms_26(model, torch.randn(batch, 3, size, size), reps=5, warmup=1)
    return {"params": n, "mb": mb, "latency_ms": one, "images_per_s": batch / (many / 1000)}'''

CHECK_26 = r'''class Clocked_26(nn.Module):
    """A fake backbone with a known timing: 0.3 s for each of its first `slow` calls (a cold start), one call of 0.3 s
    in the middle (a background task), 10 ms otherwise; it notes its mode and the inference mode of each call."""

    def __init__(self, slow=3, base=0.010):
        super().__init__()
        self.lin, self.calls, self.slow, self.base, self.modes = nn.Linear(4, 4), 0, slow, base, set()

    def forward(self, x):
        self.calls += 1
        self.modes.add((self.training, torch.is_inference_mode_enabled()))
        time.sleep(0.3 if self.calls <= self.slow or self.calls == self.slow + 7 else self.base)
        return x


with checked("B1.26"):
    probe_26 = Clocked_26().train()
    ms_26 = latency_ms_26(probe_26, torch.zeros(1, 4), reps=20, warmup=3)
    if not returned("B1.26", "latency_ms_26", ms_26):
        raise StopCheck
    ms_26 = float(ms_26)
    verdict("B1.26", probe_26.calls == 23, "latency_ms_26 : 3 appels de chauffe, puis 20 appels chronométrés.",
            f"latency_ms_26 a appelé le modèle {probe_26.calls} fois, attendu 3 + 20 = 23.")
    verdict("B1.26", probe_26.modes == {(False, True)}, "les appels se font en mode eval(), sous torch.inference_mode().",
            f"modes vus pendant les appels (training, inference_mode) : {sorted(probe_26.modes)}, attendu [(False, True)].")
    why_26 = ("une durée en secondes ? attendu des millisecondes" if ms_26 < 1 else
              "c'est la moyenne (un appel lent l'a tirée vers le haut) : garde la médiane" if 18 <= ms_26 <= 40 else
              "les appels de chauffe sont-ils comptés ?" if ms_26 > 40 else "relis le contrat")
    verdict("B1.26", 9 <= ms_26 <= 16, f"latency_ms_26 : {fr(ms_26, 1)} ms pour des appels de 10 ms, malgré un appel lent : la médiane.",
            f"latency_ms_26 : {fr(ms_26, 1)} ms pour des appels de 10 ms (et un seul appel de 300 ms) : {why_26}.")

with checked("B1.26"):
    toy_26 = nn.Sequential(nn.Linear(10, 5), nn.Linear(5, 3).half())
    got_26 = size_26(toy_26)
    if not returned("B1.26", "size_26", got_26):
        raise StopCheck
    want_26 = (55 + 18, (55 * 4 + 18 * 2) / 1e6)
    ok_26 = isinstance(got_26, (tuple, list)) and len(got_26) == 2 and got_26[0] == want_26[0] and math.isclose(got_26[1], want_26[1])
    verdict("B1.26", ok_26, "size_26 : 73 paramètres, 0,000256 Mo (4 octets en float32, 2 en float16).",
            f"size_26 sur un petit réseau (55 paramètres en float32, 18 en float16) : attendu {want_26}, reçu {got_26!r:.60}"
            + (" : compte les octets de chaque paramètre (element_size)" if isinstance(got_26, (tuple, list)) and len(got_26) == 2
               and got_26[0] == 73 else "") + ".")
    fast_26 = Clocked_26(slow=0, base=0.002)
    prof_26 = profile_26(fast_26, 8, batch=16)
    if not returned("B1.26", "profile_26", prof_26):
        raise StopCheck
    keys_ok_26 = isinstance(prof_26, dict) and {"params", "mb", "latency_ms", "images_per_s"} <= set(prof_26)
    verdict("B1.26", keys_ok_26 and 1.5 <= prof_26["latency_ms"] <= 6 and 16 / 0.006 <= prof_26["images_per_s"] <= 16 / 0.0015,
            "profile_26 : la latence d'une image et le débit des batches, sur un faux modèle de 2 ms par appel.",
            "profile_26 sur un faux modèle de 2 ms par appel, batches de 16 : "
            + (f"latence {fr(float(prof_26['latency_ms']), 2)} ms et {fr(float(prof_26['images_per_s']), 0)} images/s"
               if keys_ok_26 else f"attendu un dictionnaire {{params, mb, latency_ms, images_per_s}}, reçu {type(prof_26).__name__}")
            + " ; attendu ≈ 2 ms et ≈ 8 000 images/s (si latency_ms_26 n'est pas ✅ ci-dessus, corrige-la d'abord).")'''

EXPERIMENT_26 = r'''with checked("B1.26"):
    need("B1.26", "profile_26")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows_26 = {}
    for name_26, (bb_26, side_26) in BACKBONES_26.items():
        rows_26[name_26] = {**profile_26(bb_26.model, 224, batch=16), "side": side_26,
                            "latency_side_ms": latency_ms_26(bb_26.model, torch.randn(1, 3, side_26, side_26))}
    for name_26, (bb_26, side_26) in BACKBONES_26.items():     # the accuracy, once the timings are done
        E_tr_26 = transfer.cached_embeddings(bb_26, X_TRAIN[idx_26], size=side_26, subset="train", verbose=False)
        E_va_26 = transfer.cached_embeddings(bb_26, X_VAL[val_26], size=side_26, subset="val", verbose=False)
        rows_26[name_26]["accuracy"] = float(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
                                             .fit(E_tr_26, Y_TRAIN[idx_26]).score(E_va_26, Y_VAL[val_26]))
    print(f"{'backbone':<18} {'paramètres':>11} {'Mo':>6} {'latence 224 px':>15} {'images/s (16)':>14} "
          f"{'latence, côté du probe':>23} {'probe (16 / classe, val.)':>26}")
    for name_26, r_26 in rows_26.items():
        side_text_26 = f"{fr(r_26['latency_side_ms'], 1)} ms ({r_26['side']} px)"
        print(f"{name_26:<18} {format(r_26['params'], ',').replace(',', ' '):>11} {fr(r_26['mb'], 1):>6} "
              f"{fr(r_26['latency_ms'], 1) + ' ms':>15} {fr(r_26['images_per_s'], 0):>14} {side_text_26:>23} "
              f"{pct(r_26['accuracy']):>26}")
    lat_26 = {k: v["latency_ms"] for k, v in rows_26.items()}
    verdict("B1.26", lat_26["MobileNetV3-small"] * 2 < lat_26["ResNet-18"],
            "à 224 pixels, MobileNetV3-small répond au moins deux fois plus vite que ResNet-18.",
            "MobileNetV3-small n'est pas deux fois plus rapide que ResNet-18 : la machine travaillait-elle à autre chose ? "
            "relance la cellule.")'''

GIVEN_27 = r'''# Where the published model goes: next to your notebook in mon_travail, else in a temporary folder
import tempfile
from pathlib import Path

import torchvision

WORK_DIR = Path(tempfile.mkdtemp(prefix="wb_chB1_"))
PUBLISH_DIR_27 = (Path("resnet18_cifar10_b1") if "mon_travail" in str(Path.cwd()) else WORK_DIR / "resnet18_cifar10_b1")
BASE_MODEL_27 = "torchvision resnet18 IMAGENET1K_V1"     # the exact name of the starting weights
CARD_SECTIONS_27 = ["Modèle de base", "Données", "Entraînement", "Résultats", "Limites et biais"]
print("dossier de publication :", PUBLISH_DIR_27.resolve())'''

TODO_27 = r'''def publish_27(model, folder, test_accuracy):
    """Write the three files of a derived model into `folder` (created if needed) and return the folder (a Path):
    - model.safetensors: model.state_dict() (on the CPU, contiguous tensors), with metadata {"base_model":
      BASE_MODEL_27, "num_classes": "10", ...}: strings only;
    - config.json: {"architecture": "resnet18", "base_model": BASE_MODEL_27, "num_classes": 10, "class_names": the
      10 names in the order of the outputs, "image_size": SIZE, "interpolation": "bilinear", "mean": [...], "std":
      [...], "test_accuracy": test_accuracy, "versions": {"torch": ..., "torchvision": ...}};
    - README.md: the model card, with the "## " sections CARD_SECTIONS_27, in that order."""
    raise NotImplementedError("publish_27")


def load_published_27(folder):
    """(model, config): the network rebuilt from config.json (resnet18 without weights, a new head of
    config["num_classes"] outputs), its weights read from model.safetensors (no pickle), in eval() mode, on the CPU."""
    raise NotImplementedError("load_published_27")'''

SOLUTION_27 = r'''import json

from safetensors.torch import load_file, save_file
from torchvision.models import resnet18

CARD_27 = """# ResNet-18 fine-tuné sur CIFAR-10 (chapitre B1)

Un classifieur de 10 classes d'objets et d'animaux pour des images de 32 × 32 pixels, obtenu par fine-tuning complet d'un ResNet-18 pré-entraîné. Modèle d'apprentissage, publié dans un portfolio : pas un produit.

## Modèle de base

ResNet-18 de torchvision, poids `IMAGENET1K_V1` (K. He et coll., 2015, « Deep Residual Learning for Image Recognition »), 11,7 millions de paramètres, 69,8 % de top-1 sur ImageNet ; https://docs.pytorch.org/vision/0.26/models/generated/torchvision.models.resnet18.html. Licence : le code de torchvision est sous BSD-3-Clause, et torchvision prévient qu'il revient à l'utilisateur de vérifier qu'il a le droit de se servir des poids ; ces poids ont été appris sur ImageNet, dont les conditions d'utilisation se limitent à la recherche et à l'enseignement, non commercial. Ce modèle dérivé hérite de ces conditions.

## Données

CIFAR-10 (A. Krizhevsky, 2009, « Learning Multiple Layers of Features from Tiny Images ») : photos de 32 × 32 pixels en 10 classes, sans licence formelle ; les auteurs demandent de citer le rapport technique. Fine-tuning sur {N_TRAIN} images d'entraînement ({PER_CLASS} par classe, un sous-ensemble stratifié à graine fixe), validation sur {N_VAL} autres images du train, test sur {N_TEST} images du split de test, jamais utilisées pour régler.

## Entraînement

Tout le réseau, nouvelle tête de 10 sorties ; images agrandies à {SIZE} × {SIZE} pixels (bilinéaire), normalisées par les statistiques d'ImageNet ; AdamW, learning rates discriminatifs (1e-3 pour la tête, multipliés par 0,2 à chaque bloc vers l'entrée), weight decay 0,01 sur les poids seulement, une epoch de warmup puis un cosinus, batchnorms gelées sur leurs statistiques d'ImageNet, early stopping sur la validation et retour au meilleur checkpoint.

## Résultats

Accuracy sur le test : {ACC} ({N_TEST} images). Les classes de sortie, dans l'ordre : {CLASSES}.

## Limites et biais

Images de 32 × 32 pixels seulement, dix classes : toute autre image reçoit quand même l'une d'elles. Biais hérités d'ImageNet (photos surtout nord-américaines et européennes) et de CIFAR-10 (photos du Web des années 2000, tirées de la base « 80 Million Tiny Images », retirée en 2020) : à mesurer sur les images de l'usage visé avant toute utilisation. Le fine-tuning a fait oublier une partie des prédictions ImageNet du modèle de base (🔬 B1.23).
"""


def publish_27(model, folder, test_accuracy):
    """Write the three files of a derived model into `folder` (created if needed) and return the folder (a Path):
    - model.safetensors: model.state_dict() (on the CPU, contiguous tensors), with metadata {"base_model":
      BASE_MODEL_27, "num_classes": "10", ...}: strings only;
    - config.json: {"architecture": "resnet18", "base_model": BASE_MODEL_27, "num_classes": 10, "class_names": the
      10 names in the order of the outputs, "image_size": SIZE, "interpolation": "bilinear", "mean": [...], "std":
      [...], "test_accuracy": test_accuracy, "versions": {"torch": ..., "torchvision": ...}};
    - README.md: the model card, with the "## " sections CARD_SECTIONS_27, in that order."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(state, folder / "model.safetensors",
              metadata={"base_model": BASE_MODEL_27, "num_classes": str(model.fc.out_features),
                        "dataset": "CIFAR-10", "license_note": "derived from ImageNet weights: research and teaching"})
    config = {"architecture": "resnet18", "base_model": BASE_MODEL_27, "num_classes": model.fc.out_features,
              "class_names": list(CLASSES), "image_size": SIZE, "interpolation": "bilinear",
              "mean": list(wb.datasets.IMAGENET_MEAN), "std": list(wb.datasets.IMAGENET_STD),
              "test_accuracy": float(test_accuracy),
              "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__}}
    (folder / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    card = CARD_27
    for key, value in {"{N_TRAIN}": len(XT_B), "{PER_CLASS}": FT_PER_CLASS, "{N_VAL}": len(X_VAL), "{N_TEST}": len(X_TEST),
                       "{SIZE}": SIZE, "{ACC}": pct(test_accuracy), "{CLASSES}": ", ".join(CLASSES)}.items():
        card = card.replace(key, str(value))
    (folder / "README.md").write_text(card, encoding="utf-8")
    return folder


def load_published_27(folder):
    """(model, config): the network rebuilt from config.json (resnet18 without weights, a new head of
    config["num_classes"] outputs), its weights read from model.safetensors (no pickle), in eval() mode, on the CPU."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, config["num_classes"])
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model.eval(), config'''

CHECK_27 = r'''with checked("B1.27"):
    import json

    from safetensors import safe_open
    if globals().get("MODEL_19") is None:
        print("⏳ Ex B1.27 : MODEL_19 n'existe pas encore : fais d'abord Ex B1.19 (sa cellule d'expérience le crée).")
        raise StopCheck
    acc_27 = globals().get("test_19")
    if acc_27 is None:
        acc_27 = evaluate(MODEL_19, X_TEST, Y_TEST)
    sd_before_27 = {k: v.detach().cpu().clone() for k, v in MODEL_19.state_dict().items()}
    out_27 = publish_27(MODEL_19, PUBLISH_DIR_27, acc_27)
    if not returned("B1.27", "publish_27", out_27):
        raise StopCheck
    folder_27 = Path(out_27)
    names_27 = sorted(p.name for p in folder_27.iterdir())
    missing_27 = [n for n in ("README.md", "config.json", "model.safetensors") if n not in names_27]
    if missing_27:
        print(f"❌ Ex B1.27 : fichiers manquants dans {folder_27} : {missing_27} (présents : {names_27}).")
        raise StopCheck
    pickles_27 = [n for n in names_27 if n.endswith((".pt", ".pth", ".bin", ".pkl"))]
    verdict("B1.27", not pickles_27, "les poids sont publiés en safetensors seulement.",
            f"fichiers au format pickle publiés ({pickles_27}) : safetensors suffit, et se charge sans exécuter de code.")
    with safe_open(str(folder_27 / "model.safetensors"), framework="pt") as f_27:
        meta_27 = f_27.metadata() or {}
        keys_27 = set(f_27.keys())
        same_27 = keys_27 == set(sd_before_27) and all(torch.equal(f_27.get_tensor(k), sd_before_27[k]) for k in keys_27)
    verdict("B1.27", same_27, f"model.safetensors : les {len(keys_27)} tenseurs du state_dict de MODEL_19.",
            "model.safetensors ne contient pas exactement le state_dict de MODEL_19 (des clés en trop ou en moins, ou d'autres valeurs).")
    verdict("B1.27", meta_27.get("base_model") == BASE_MODEL_27 and meta_27.get("num_classes") == "10",
            f"métadonnées : {meta_27}.",
            f"métadonnées reçues {meta_27} : attendu au moins base_model = {BASE_MODEL_27!r} et num_classes = '10' (des chaînes).")
    config_27 = json.loads((folder_27 / "config.json").read_text(encoding="utf-8"))
    want_cfg_27 = {"architecture": "resnet18", "base_model": BASE_MODEL_27, "num_classes": 10, "class_names": list(CLASSES),
                   "image_size": SIZE, "interpolation": "bilinear"}
    bad_cfg_27 = [k for k, v in want_cfg_27.items() if config_27.get(k) != v]
    stats_ok_27 = (np.allclose(config_27.get("mean", []), wb.datasets.IMAGENET_MEAN) and np.allclose(config_27.get("std", []), wb.datasets.IMAGENET_STD)
                   if len(config_27.get("mean", [])) == 3 and len(config_27.get("std", [])) == 3 else False)
    versions_ok_27 = isinstance(config_27.get("versions"), dict) and {"torch", "torchvision"} <= set(config_27["versions"])
    acc_ok_27 = isinstance(config_27.get("test_accuracy"), (int, float)) and abs(config_27["test_accuracy"] - acc_27) < 1e-9
    verdict("B1.27", not bad_cfg_27 and stats_ok_27 and versions_ok_27 and acc_ok_27,
            "config.json : architecture, poids de départ, classes dans l'ordre des sorties, prétraitement, accuracy, versions.",
            "config.json : " + ", ".join([f"{k} = {config_27.get(k)!r} (attendu {v!r})" for k, v in want_cfg_27.items() if k in bad_cfg_27]
                                        + ([] if stats_ok_27 else ["mean et std d'ImageNet"])
                                        + ([] if versions_ok_27 else ["versions de torch et torchvision"])
                                        + ([] if acc_ok_27 else ["test_accuracy"])) + ".")
    card_27 = (folder_27 / "README.md").read_text(encoding="utf-8")
    import re
    heads_27 = [h.strip() for h in re.findall(r"^##\s+(.+?)\s*$", card_27, flags=re.MULTILINE)]
    order_27 = [h for h in heads_27 if h in CARD_SECTIONS_27]
    problems_27 = []
    if order_27 != CARD_SECTIONS_27:
        problems_27.append(f"sections « ## » attendues dans l'ordre {CARD_SECTIONS_27}, trouvées {heads_27}")
    low_27 = card_27.lower()
    for label_27, needles_27 in (("le modèle de base", ["resnet-18", "imagenet1k_v1"]), ("sa licence", ["bsd-3-clause"]),
                                 ("les conditions d'ImageNet", ["imagenet", "commercial"]), ("le dataset", ["cifar-10", "krizhevsky"]),
                                 ("l'accuracy de test", [pct(acc_27).lower()])):
        if not all(re.search(r"(?<![\d,.])" + re.escape(n), low_27) for n in needles_27):
            problems_27.append(f"{label_27} ({' et '.join(needles_27)}) n'apparaît pas")
    words_27 = len(re.findall(r"\w+", card_27))
    if words_27 < 150:
        problems_27.append(f"{words_27} mots : une fiche modèle utile en compte au moins 150")
    verdict("B1.27", not problems_27, "README.md : la fiche modèle cite le modèle de base, sa licence, les données, les résultats et les limites.",
            "README.md : " + " ; ".join(problems_27) + ".")

with checked("B1.27"):
    if globals().get("MODEL_19") is None or globals().get("folder_27") is None:
        raise StopCheck
    torch_load_27 = torch.load

    def no_pickle_27(*args, **kwargs):
        raise RuntimeError("torch.load (pickle) appelé : lis les poids avec safetensors.torch.load_file")

    torch.load = no_pickle_27
    try:
        loaded_27 = load_published_27(folder_27)
    finally:
        torch.load = torch_load_27
    if not (isinstance(loaded_27, tuple) and len(loaded_27) == 2):
        print(f"❌ Ex B1.27 : load_published_27 doit rendre le couple (model, config), reçu {type(loaded_27).__name__}.")
        raise StopCheck
    model_27, cfg_27 = loaded_27
    x_27 = to_input(X_TEST[:8], SIZE)
    ref_27 = copy.deepcopy(MODEL_19).cpu().eval()
    with torch.inference_mode():
        same_out_27 = torch.allclose(model_27.cpu()(x_27), ref_27(x_27), atol=1e-5)
    verdict("B1.27", not model_27.training and same_out_27, "load_published_27 : le modèle rechargé, en eval(), donne les mêmes logits que MODEL_19.",
            "le modèle rechargé " + ("est en mode train()" if model_27.training else "ne donne pas les mêmes logits que MODEL_19 sur 8 images") + ".")
    print("\n" + (folder_27 / "README.md").read_text(encoding="utf-8")[:900] + "…")'''

GIVEN_28 = r'''# The challenge: 100 training images per class, the test revealed once, 10 minutes of CPU
import shutil
import tempfile
from pathlib import Path

X_TR_28, Y_TR_28 = X_TRAIN[nested(100)], Y_TRAIN[nested(100)]   # the ONLY labelled images of the challenge
GOAL_28, GATE_28, LIMIT_28 = 0.90, 0.80, 600.0      # test accuracy to reach; validation needed to reveal; seconds
# every global variable of the notebook that holds CIFAR-10 labels (the test subsets of B1.15, B1.16 and part D too)
LABEL_GLOBALS_28 = ("Y_TRAIN", "Y_VAL", "Y_TEST", "Y_TR_28", "YT_B", "Y_D", "YS_25", "YC_TR_16", "YC_TE_16", "y_15")


class empty_cache_28:
    """Within this block, the embeddings cache of wb.transfer is an EMPTY temporary folder (removed afterwards): a
    method that calls cached_embeddings computes everything, and the timer measures it."""

    def __enter__(self):
        self.folder, self.real = Path(tempfile.mkdtemp(prefix="wb_b1_28_")), transfer.embeddings_dir
        transfer.embeddings_dir = lambda: self.folder
        return self.folder

    def __exit__(self, *exc):
        transfer.embeddings_dir = self.real
        shutil.rmtree(self.folder, ignore_errors=True)
        return False


def evaluate_28(method):
    """Run the challenge: method(X, y) -> predict, predict(images) -> labels (N,). The embeddings cache is empty
    (empty_cache_28) during both steps.
    1. a leak control: the method trained on 300 images with SHUFFLED labels (every global variable of labels,
       LABEL_GLOBALS_28, shuffled too, then restored) must stay near chance on 100 validation and 100 test images;
    2. the real run, timed (training + predicting the test), the validation accuracy first: the test is revealed only
       above GATE_28, and only once per session (REVEALED_28)."""
    g = globals()
    names = [n for n in LABEL_GLOBALS_28 if g.get(n) is not None]
    saved = {n: g[n] for n in names}
    # the positions in X_TEST of the test subsets whose labels are kept in other variables
    subsets = {"Y_D": g.get("idx_D"), "y_15": g.get("idx_15"),
               "YC_TE_16": nested(g["BLOCK_PER_CLASS"], "test") if "BLOCK_PER_CLASS" in g else None}
    ctrl_tr = nested(30)                                    # 300 training images for the control
    ctrl_val = np.sort(np.concatenate([np.flatnonzero(Y_VAL == c)[:10] for c in range(10)]))
    ctrl_te = nested(10, "test")                            # 100 test images, inside every test subset above
    rng = np.random.default_rng(28)
    try:
        for n in names:
            g[n] = rng.permutation(saved[n])
        with empty_cache_28():
            fake = method(X_TRAIN[ctrl_tr].copy(), g["Y_TRAIN"][ctrl_tr].copy())
            on_val = np.asarray(fake(X_VAL[ctrl_val].copy()))
            on_test = np.asarray(fake(X_TEST[ctrl_te].copy()))
        # an honest method trained on shuffled labels agrees with no labelling: neither the true validation labels,
        # nor the shuffled global labels it could have read (validation, test, the test subsets)
        leaks = {"labels de validation": float(np.mean(on_val == saved["Y_VAL"][ctrl_val])),
                 "labels globaux mélangés de la validation": float(np.mean(on_val == g["Y_VAL"][ctrl_val])),
                 "labels globaux mélangés du test": float(np.mean(on_test == g["Y_TEST"][ctrl_te]))}
        for n, pos in subsets.items():
            if n in saved and pos is not None and len(pos) == len(saved[n]):
                common = np.intersect1d(ctrl_te, pos)
                leaks[f"labels globaux mélangés de {n}"] = float(np.mean(
                    on_test[np.searchsorted(ctrl_te, common)] == g[n][np.searchsorted(pos, common)]))
    finally:
        for n in names:
            g[n] = saved[n]
    leak = max(leaks.values())
    verdict("B1.28", leak < 0.3, "contrôle anti-fuite : entraînée sur des labels mélangés, ta méthode reste au hasard "
            f"({pct(leaks['labels de validation'])} sur 100 images de validation ; le hasard : 10 %).",
            f"entraînée sur des labels mélangés, ta méthode retrouve encore des labels ({max(leaks, key=leaks.get)} : "
            f"{pct(leak)}) : elle lit des labels ailleurs que dans ses arguments (une variable globale ?).")
    if leak >= 0.3:
        return None
    with empty_cache_28():                                  # cold: the first computation of the embeddings is timed
        start = time.perf_counter()
        predict = method(X_TR_28.copy(), Y_TR_28.copy())
        fit_seconds = time.perf_counter() - start
        val = float(np.mean(np.asarray(predict(X_VAL.copy())) == Y_VAL))
        print(f"validation : {pct(val)} ({len(Y_VAL)} images) ; entraînement en {fit_seconds:.0f} s, à froid")
        if val < GATE_28:                                 # VL V7: a bilan, and a ❌ in the log, not a bare print
            challenge_report("B1.28", "accuracy de validation (la porte du test)", val, GATE_28, unit="%", digits=1,
                             see="B1.14, B1.25, B1.26", hints=[
                "c'est la représentation qui manque, pas le réglage : un modèle de fondation gelé (DINOv2, CLIP) "
                "sépare mieux CIFAR-10 qu'un ResNet ImageNet (B1.25, B1.26)",
                (fit_seconds < LIMIT_28 / 3, f"entraînement en {fit_seconds:.0f} s sur {LIMIT_28:.0f} permises : une "
                 "résolution d'entrée plus grande (B1.14) tient dans le budget"),
                "un linear probe se règle peu : standardise les embeddings et essaie C entre 0,1 et 10 sur une partie "
                "de l'entraînement, jamais sur la validation"])
            print("Le test n'est pas révélé tant que la validation reste sous la porte.")
            return None
        revealed = globals().get("REVEALED_28")
        if revealed is None:                              # revealed once per session: the first result is frozen
            start = time.perf_counter()
            test = float(np.mean(np.asarray(predict(X_TEST.copy())) == Y_TEST))
            revealed = {"test": test, "seconds": fit_seconds + time.perf_counter() - start, "val": val}
            globals()["REVEALED_28"] = revealed
        else:
            print("(le test a déjà été révélé dans cette session : résultat de la première révélation)")
    print(f"test : {pct(revealed['test'])} sur {len(Y_TEST)} images ; entraînement + prédiction du test : "
          f"{revealed['seconds']:.0f} s, à froid")
    return revealed'''

TODO_28 = r'''def method_28(X, y):
    """Your method for the challenge: train on the uint8 images X (N, 32, 32, 3) and their labels y ONLY (no other
    labelled image, no global variable of the test), and return a function predict(images) -> int labels (N,)."""
    raise NotImplementedError("method_28")'''

SOLUTION_28 = r'''from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def method_28(X, y):
    """Your method for the challenge: train on the uint8 images X (N, 32, 32, 3) and their labels y ONLY (no other
    labelled image, no global variable of the test), and return a function predict(images) -> int labels (N,)."""
    # DINOv2-small, frozen: a linear probe on its embeddings (≈ 27 ms per image at 140 pixels on 2 cores; during the
    # challenge the cache starts empty, so every embedding is computed and timed)
    E = transfer.cached_embeddings(DINO, X, size=DINO_SIZE, subset="train", verbose=False)
    probe = make_pipeline(StandardScaler(), LogisticRegression(C={C28}, max_iter=3000)).fit(E, y)

    def predict(images):
        return probe.predict(transfer.cached_embeddings(DINO, images, size=DINO_SIZE, subset="test", verbose=False))

    return predict'''

CHECK_28 = r'''with checked("B1.28"):
    need("B1.28", "method_28")
    if globals().get("DINO") is None:
        print("ℹ️ Ex B1.28 : DINOv2 n'a pas pu être chargé ici ; une méthode qui s'en sert est à valider sur Colab.")
    result_28 = evaluate_28(method_28)
    if result_28 is not None:
        verdict("B1.28", result_28["seconds"] <= LIMIT_28, f"en {result_28['seconds']:.0f} s, sous les {LIMIT_28 / 60:.0f} minutes.",
                f"{result_28['seconds']:.0f} s : le défi demande au plus {LIMIT_28 / 60:.0f} minutes (entraînement + prédiction du test).")
        if result_28["seconds"] <= LIMIT_28:
            challenge_report("B1.28", "accuracy de test", result_28["test"], GOAL_28, unit="%", digits=1,
                             see="B1.14, B1.25, B1.26", hints=[
                (result_28["val"] < GOAL_28, "la validation est elle aussi sous l'objectif : c'est la représentation "
                                             "qui manque, pas le réglage ; essaie un autre backbone (B1.25, B1.26)"),
                (result_28["val"] >= GOAL_28, "la validation atteint l'objectif mais pas le test : sur 500 images, "
                                              "une accuracy de 90 % a ≈ 1,3 point d'écart-type ; ne règle pas sur le test"),
                "un modèle de fondation gelé sépare mieux CIFAR-10 qu'un ResNet ImageNet (B1.25) ; la résolution "
                "d'entrée (B1.14) se paie en secondes, mesure-la à froid",
                f"temps utilisé : {result_28['seconds']:.0f} s sur {LIMIT_28:.0f} : de la marge pour une résolution plus "
                "grande ou des versions retournées des images"])'''
