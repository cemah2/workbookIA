# B7 · Du notebook à la production — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 11 images, section par section : les 4 figures et animations de la [fiche](01_fiche.md), et 7 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [207.1](#2071--du-notebook-au-projet--limites-du-notebook-structure-dun-dépôt-pyprojecttoml-installation-éditable-) · [207.2](#2072--scripts-et-ligne-de-commande--argparse-point-dentrée-logging-codes-de-sortie-) · [207.3](#2073--configuration--dataclasses-yaml-ou-json-surcharges-validation--séparer-code-et-paramètres-) · [207.4](#2074--reproductibilité--graines-déterminisme-versions-figées-empreinte-des-données-) · [207.5](#2075--suivi-dexpériences--runs-métriques-artefacts-comparaison-) · [207.6](#2076--tester-un-projet-ml--tests-unitaires-tests-de-données-test-doverfitting-intégration-continue-) · [207.7](#2077--empaqueter-et-servir--artefact-de-modèle-inférence-par-batches-ou-en-ligne-api-http-latence-) · [207.8](#2078--exporter-et-optimiser-linférence--torchexport-onnx-précision-réduite-quantification-) · [207.9](#2079--conteneurs-et-déploiement--dockerfile-variables-denvironnement-secrets-démos-hébergées-) · [207.10](#20710--surveiller-en-production--dérive-des-données-et-des-performances-journalisation-retour-arrière-)

## 207.1 · Du notebook au projet : limites du notebook, structure d'un dépôt, pyproject.toml, installation éditable ⏩

→ Dans la fiche : [207.1](01_fiche.md#2071--du-notebook-au-projet--limites-du-notebook-structure-dun-dépôt-pyprojecttoml-installation-éditable-)

![À gauche, l'arborescence d'un dépôt : pyproject.toml, requirements.txt, configs, src avec le paquet, tests, notebooks, artifacts. À droite, deux cartes : le notebook explore et appelle le paquet ; le paquet, installé en mode éditable par pip install -e, contient le code qui dure. Une note : redémarrer et tout exécuter avant de croire un résultat.](schemas/depot.png)

*À regarder : c'est la structure de la §207.1, en raccourci.*

## 207.2 · Scripts et ligne de commande : argparse, point d'entrée, logging, codes de sortie ⏩

→ Dans la fiche : [207.2](01_fiche.md#2072--scripts-et-ligne-de-commande--argparse-point-dentrée-logging-codes-de-sortie-)

![Une chaîne : la commande tapée, avec ses options ; argparse et main(argv), qu'un test peut appeler ; le programme écrit ses messages par logging, avec des niveaux DEBUG, INFO, WARNING, ERROR ; il rend un code de sortie, 0 pour un succès, un autre entier pour un échec, que lisent un script ou une intégration continue.](schemas/cli.png)

*À regarder : schéma de principe de la §207.2.*

## 207.3 · Configuration : dataclasses, YAML ou JSON, surcharges, validation ; séparer code et paramètres ⏩

→ Dans la fiche : [207.3](01_fiche.md#2073--configuration--dataclasses-yaml-ou-json-surcharges-validation--séparer-code-et-paramètres-)

![Une chaîne : les valeurs par défaut d'une dataclass figée ; un fichier YAML les remplace ; des surcharges en ligne de commande, --set, les remplacent à leur tour ; la validation, au chargement, refuse une clé inconnue ou un mauvais type ; le run reçoit une configuration complète, qu'il enregistre.](schemas/configuration.png)

*À regarder : schéma de principe ; le code dit comment on entraîne, la configuration avec quoi.*

## 207.4 · Reproductibilité : graines, déterminisme, versions figées, empreinte des données ⏩

→ Dans la fiche : [207.4](01_fiche.md#2074--reproductibilité--graines-déterminisme-versions-figées-empreinte-des-données-)

![Quatre cartes : le code, un commit git ; les données, leur empreinte SHA-256 ; l'environnement, un fichier de verrouillage des versions ; le hasard, une graine passée aussi au DataLoader, et le déterminisme demandé. Elles mènent à un même run, mêmes nombres. Dessous, l'autre sens de reproductible : la conclusion tient avec d'autres graines, rapportée avec un intervalle.](schemas/reproductible.png)

*À regarder : les deux sens de la §207.4 ; l'intervalle sur quelques graines se calcule dans l'✏️ B7.2.*

## 207.5 · Suivi d'expériences : runs, métriques, artefacts, comparaison ⏩

→ Dans la fiche : [207.5](01_fiche.md#2075--suivi-dexpériences--runs-métriques-artefacts-comparaison-)

![Chaque run écrit une ligne JSON : son identifiant, le commit, la configuration complète, les métriques et les chemins de ses artefacts. Les lignes s'accumulent dans un journal, d'où une requête tire un tableau de comparaison. Une note : six mois plus tard, on doit savoir quel run a produit quel modèle.](schemas/suivi.png)

*À regarder : schéma de principe ; MLflow fait la même chose avec une interface.*

## 207.6 · Tester un projet ML : tests unitaires, tests de données, test d'overfitting, intégration continue ⏩

→ Dans la fiche : [207.6](01_fiche.md#2076--tester-un-projet-ml--tests-unitaires-tests-de-données-test-doverfitting-intégration-continue-)

![Sept étapes en chaîne : push ou pull request, checkout, setup-python, installer, lint en option, pytest, entraînement fumée ; une étape en échec arrête le job](figures/integration_continue.png)

*Figure de la fiche. Sept étapes en chaîne : push ou pull request, checkout, setup-python, installer, lint en option, pytest, entraînement fumée ; une étape en échec arrête le job.*

## 207.7 · Empaqueter et servir : artefact de modèle, inférence par batches ou en ligne, API HTTP, latence ⏩

→ Dans la fiche : [207.7](01_fiche.md#2077--empaqueter-et-servir--artefact-de-modèle-inférence-par-batches-ou-en-ligne-api-http-latence-)

![Histogramme de 2 000 latences synthétiques : un pic entre 6 et 11 ms, de rares requêtes entre 18 et 33 ms ; p50 = 7,9 ms, moyenne = 8,5 ms, p95 = 11,5 ms, p99 = 25,5 ms](figures/latences.png)

*Figure de la fiche. Histogramme de 2 000 latences synthétiques : un pic entre 6 et 11 ms, de rares requêtes entre 18 et 33 ms ; p50 = 7,9 ms, moyenne = 8,5 ms, p95 = 11,5 ms, p99 = 25,5 ms.*

## 207.8 · Exporter et optimiser l'inférence : torch.export, ONNX, précision réduite, quantification ⏩

→ Dans la fiche : [207.8](01_fiche.md#2078--exporter-et-optimiser-linférence--torchexport-onnx-précision-réduite-quantification-)

![Une chaîne : le modèle PyTorch ; torch.export enregistre le graphe de calcul ; ONNX le rend lisible par ONNX Runtime et d'autres moteurs ; une vérification compare les sorties sur des données qui n'ont pas servi, à plusieurs tailles de batch. Dessous, trois leviers sur CPU : des batches, l'autograd coupé par torch.inference_mode, la précision réduite ou la quantification int8 des couches denses.](schemas/exporter.png)

*À regarder : schéma de principe, sans tailles d'artefacts : elles se calculent dans l'✏️ B7.1.*

## 207.9 · Conteneurs et déploiement : Dockerfile, variables d'environnement, secrets, démos hébergées ⏩

→ Dans la fiche : [207.9](01_fiche.md#2079--conteneurs-et-déploiement--dockerfile-variables-denvironnement-secrets-démos-hébergées-)

![Un Dockerfile, décrit par ses instructions dans l'ordre : FROM une image de base slim à une version précise, WORKDIR, COPY des dépendances puis RUN pip install, COPY du code, ENV, EXPOSE et CMD. Une flèche mène à l'image, puis à un conteneur lancé, qui reçoit au démarrage ses variables d'environnement, comme le dossier du modèle.](schemas/conteneur.png)

*À regarder : schéma de principe de la §207.9.*

## 207.10 · Surveiller en production : dérive des données et des performances, journalisation, retour arrière ⏩

→ Dans la fiche : [207.10](01_fiche.md#20710--surveiller-en-production--dérive-des-données-et-des-performances-journalisation-retour-arrière-)

![À gauche, les parts de la référence (0,20 partout) et de la production (0,10 à 0,30) ; à droite, la contribution de chaque intervalle au PSI, de somme 0,135](figures/psi.png)

*Figure de la fiche. À gauche, les parts de la référence (0,20 partout) et de la production (0,10 à 0,30) ; à droite, la contribution de chaque intervalle au PSI, de somme 0,135.*

![Deux fonctions de répartition en escalier : la production (bleue) monte avant la référence (grise) ; une flèche rouge en x = 0,30 marque l'écart D = 0,4](figures/ks.png)

*Figure de la fiche. Deux fonctions de répartition en escalier : la production (bleue) monte avant la référence (grise) ; une flèche rouge en x = 0,30 marque l'écart D = 0,4.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
