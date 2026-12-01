"""Data and simulations of bonus chapter B9 (evaluation statistics).

Quick reference
---------------
>>> cal = california()                 # frozen split of California, classified (price above the median) and regressed
>>> cal.X_train, cal.y_train           # 15 480 districts (y: 0/1) ; cal.r_train: the price itself
>>> cal.X_test, cal.y_test             # the 2 000 test districts of the chapter ; cal.r_test
>>> cal.X_val, cal.y_val               # 1 000 validation districts ; cal.X_pool, cal.y_pool: the 5 160 held-out ones
>>> X, y = symmetric_data(300, seed=0) # 20 features that weigh the same: models on 3 of them are worth the same
>>> d = null_cv_diffs(seed=0)          # 10 × 10 fold differences of two models of equal value (B9.19)
>>> ch = challenge()                   # the challenge B9.26: train, validation and a sealed test
>>> X_test, y_test = ch.open_test(model)   # once; a second opening is refused and counted
>>> ch.truth(model, baseline)          # the accuracies on 200 000 new examples (after the conclusion)

The generators are deterministic (``np.random.default_rng(seed)``): the same call gives the same arrays.
Nothing is downloaded but California, which ``wb.datasets.load_california`` reads from scikit-learn or from the
copy of the repository.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from wb import datasets

N_TEST, N_VAL = 2000, 1000
CHALLENGE_SIZES = {"train": 3000, "val": 1000, "test": 2000, "truth": 200_000}
CHALLENGE_STRENGTH = 1.15        # weight of the non-linear term |x5| - 0.8 of the challenge (calibrated: ≈ 1 point)


@dataclass
class CaliforniaSplit:
    """California, frozen: features, the class (price above the median of all districts) and the price."""

    features: list
    X_train: object
    y_train: np.ndarray
    r_train: np.ndarray
    X_test: object
    y_test: np.ndarray
    r_test: np.ndarray
    X_val: object
    y_val: np.ndarray
    r_val: np.ndarray
    X_pool: object
    y_pool: np.ndarray
    r_pool: np.ndarray
    threshold: float = 0.0


def california() -> CaliforniaSplit:
    """The frozen split of the chapter: 75 % training (stratified, ``random_state=0``), then, in the 25 % held out
    (5 160 districts, ``X_pool``), the first 2 000 for the test and the next 1 000 for the validation."""
    from sklearn.model_selection import train_test_split

    X, price = datasets.load_california(return_X_y=True)
    price = np.asarray(price, dtype=float)
    threshold = float(np.median(price))
    label = (price > threshold).astype(int)
    X_train, X_pool, y_train, y_pool, r_train, r_pool = train_test_split(
        X, label, price, test_size=0.25, random_state=0, stratify=label)
    X_train, X_pool = X_train.reset_index(drop=True), X_pool.reset_index(drop=True)
    test, val = slice(0, N_TEST), slice(N_TEST, N_TEST + N_VAL)
    return CaliforniaSplit(list(X.columns), X_train, y_train, r_train,
                           X_pool.iloc[test].reset_index(drop=True), y_pool[test], r_pool[test],
                           X_pool.iloc[val].reset_index(drop=True), y_pool[val], r_pool[val],
                           X_pool, y_pool, r_pool, threshold)


def symmetric_data(n: int, seed: int = 0, n_features: int = 20, signal: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """``n`` examples whose ``n_features`` features weigh the same: ``P(y = 1) = sigmoid(signal * sum of x_j)``.

    Every model that sees ``k`` of the features (the same estimator) is worth exactly the same in expectation, by
    symmetry: the B9.23 models and the animation « vingt modèles identiques »."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n_features))
    logit = signal * X.sum(axis=1)
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return X, y


def window(k: int, width: int = 3, n_features: int = 20) -> list[int]:
    """The features seen by model ``k`` of B9.23: ``width`` neighbours, cyclic (model 19 sees 19, 0, 1)."""
    return [(k + j) % n_features for j in range(width)]


def null_data(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Four features of the same weight: ``P(y = 1) = sigmoid(0.8 (x1 + x2 + x3 + x4))``. A model on the first two
    and the same model on the last two are worth exactly the same in expectation (B9.19)."""
    X = rng.normal(size=(n, 4))
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-0.8 * X.sum(axis=1)))).astype(int)
    return X, y


def null_cv_diffs(seed: int, repeats: int = 10, k: int = 10, n: int = 300) -> np.ndarray:
    """The ``repeats * k`` fold differences ``accuracy(A) - accuracy(B)`` of a repeated k-fold cross-validation on one
    dataset of ``n`` examples (``null_data``), A = ``GaussianNB`` on the features 1-2, B = ``GaussianNB`` on 3-4: two
    models of equal value, so a test at 5 % should reject in about 5 % of the datasets. Repeat ``r`` shuffles with
    ``KFold(k, shuffle=True, random_state=r)``; the first ``k`` values are one plain k-fold."""
    from sklearn.model_selection import KFold
    from sklearn.naive_bayes import GaussianNB

    X, y = null_data(n, np.random.default_rng(seed))
    diffs = np.empty(repeats * k)
    i = 0
    for r in range(repeats):
        for tr, te in KFold(k, shuffle=True, random_state=r).split(X):
            a = GaussianNB().fit(X[tr][:, :2], y[tr]).score(X[te][:, :2], y[te])
            b = GaussianNB().fit(X[tr][:, 2:], y[tr]).score(X[te][:, 2:], y[te])
            diffs[i] = a - b
            i += 1
    return diffs


# ---------------------------------------------------------------------------------------------------------------------
# The challenge B9.26: a model that barely beats the baseline, and a sealed test
# ---------------------------------------------------------------------------------------------------------------------
def challenge_generator(n: int, seed: int, strength: float = CHALLENGE_STRENGTH) -> tuple[np.ndarray, np.ndarray]:
    """``n`` examples of 8 features: a linear signal on x1 to x4 plus ``strength * (|x5| - 0.8)``, a term a linear
    model cannot follow; x6 to x8 are noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    logit = (1.1 * X[:, 0] - 0.9 * X[:, 1] + 0.7 * X[:, 2] - 0.5 * X[:, 3]
             + strength * (np.abs(X[:, 4]) - 0.8))
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)
    return X, y


def _fingerprint(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values)).tobytes()).hexdigest()[:16]


@dataclass
class Challenge:
    """The data of the challenge: ``X_train`` (3 000), ``X_val`` (1 000), and a test of 2 000 examples sealed until
    ``open_test(model)``."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    seed: int
    openings: int = 0
    refused: int = 0
    opened_with: str | None = None
    _test: tuple = field(default=(), repr=False)

    def open_test(self, model):
        """Return ``(X_test, y_test)`` the first time, and record the predictions of ``model`` on the test (its
        fingerprint): the model must not change afterwards. A second call raises RuntimeError and is counted."""
        if self.openings:
            self.refused += 1
            raise RuntimeError(f"le test est déjà ouvert (ouverture refusée n° {self.refused}) : un test scellé ne "
                               "s'ouvre qu'une fois ; travaille avec ce que tu as déjà lu")
        X_test, y_test = self._test
        predictions = np.asarray(model.predict(X_test))
        self.openings = 1
        self.opened_with = _fingerprint(predictions)
        return X_test.copy(), y_test.copy()

    def same_model(self, model) -> bool:
        """True when ``model`` predicts on the test exactly what it predicted at the opening."""
        if self.opened_with is None:
            return False
        return _fingerprint(np.asarray(model.predict(self._test[0]))) == self.opened_with

    def test_set(self):
        """The test, for the check cell only (after the opening)."""
        if not self.openings:
            raise RuntimeError("le test n'est pas encore ouvert")
        return self._test[0].copy(), self._test[1].copy()

    def truth(self, *models, n: int = CHALLENGE_SIZES["truth"]) -> list[float]:
        """The accuracy of each model on ``n`` new examples of the generator: what the test only estimates."""
        X, y = challenge_generator(n, self.seed + 3)
        return [float(np.mean(np.asarray(m.predict(X)) == y)) for m in models]


def challenge(seed: int = 2026) -> Challenge:
    """The challenge of Ex B9.26 (sizes in ``CHALLENGE_SIZES``), deterministic for a seed."""
    X_train, y_train = challenge_generator(CHALLENGE_SIZES["train"], seed)
    X_val, y_val = challenge_generator(CHALLENGE_SIZES["val"], seed + 1)
    X_test, y_test = challenge_generator(CHALLENGE_SIZES["test"], seed + 2)
    return Challenge(X_train, y_train, X_val, y_val, seed, _test=(X_test, y_test))
