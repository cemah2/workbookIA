# Quel modèle quand ?

*Des arbres de décision courts, pour choisir une méthode **avant** de calculer. Chacun naît dans le chapitre qui en enseigne les branches, et se retrouve ici, avec sa figure, pour les synthèses des checkpoints, les projets et les entretiens (`docs/AMELIORATIONS.md` §2.11).*

**Mode d'emploi.** Pars de la première question, suis les réponses, lis la feuille : elle nomme une méthode et le chapitre où tu l'as écrite. Un arbre ne remplace pas une mesure : il dit quoi essayer en premier, la validation (ch. 8) tranche ensuite.

| Arbre | Né au | Pour choisir |
|---|---|---|
| [Quel regroupement ?](#regroupement) | ch. 7 | un algorithme de clustering, ou pas de clustering du tout |

<a id="regroupement"></a>

## 1. Quel regroupement ? (ch. 7)

![Arbre de décision : as-tu des labels ? oui, c'est de la classification ; non, beaucoup de features ? oui, réduis d'abord ; non, groupes ronds et k connu ? oui, k-means ; non, la densité est-elle la même partout ? oui, DBSCAN ; non, HDBSCAN](../chapitres/ch07_classification/figures/arbre_regroupement.png)

*À regarder : les deux premières questions écartent les cas où le clustering n'est pas le bon outil (des labels existent) ou ne peut pas voir (trop de features) ; les deux suivantes choisissent entre k-means et la densité.*

1. **As-tu des labels ?** Oui : ce n'est pas du regroupement, c'est de la **classification** : le centroïde le plus proche (ch. 7), les k plus proches voisins et les autres classifieurs du ch. 13. Des labels qui ne servent qu'à **évaluer** (les espèces des manchots en 7.17) ne comptent pas : ils jugent un clustering, ils ne l'entraînent pas.
2. **Beaucoup de features (plus d'une vingtaine) ?** Oui : les distances se ressemblent toutes (concentration des distances, fiche du ch. 7, §7.6.1) ; **réduis d'abord** la dimension (sélection de features, PCA, ch. 12), standardise, puis reviens ici.
3. **Groupes à peu près ronds, d'étalements voisins, et $k$ connu ou imposé ?** Oui : **k-means** (Lloyd, k-means++, plusieurs départs ; 7.25, 7.26), $k$ choisi par la silhouette (7.28, 7.29), le coude ou le besoin métier. C'est aussi le choix quand il faut affecter des points nouveaux (`predict`).
4. **Formes quelconques ou bruit : la densité est-elle la même partout ?** Oui : **DBSCAN** (un seul rayon `eps`) ; non : **HDBSCAN**, qui essaie en quelque sorte tous les rayons (7.18). Ni l'un ni l'autre n'a de `predict`.

**Les pièges qui font mentir l'arbre** : des features à des échelles différentes (standardiser avant toute distance) ; un seul départ de k-means (un minimum local) ; choisir $k$ par l'inertie la plus basse (elle baisse toujours) ; croire qu'un clustering existe parce qu'un algorithme en rend un (k-means rend toujours $k$ clusters).
