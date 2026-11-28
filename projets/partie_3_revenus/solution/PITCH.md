# Pitch de 3 minutes : prédire un revenu à partir du recensement

*Solution de référence : un pitch possible, tenu en 2 min 50 à voix haute.*

1. **Le problème.** Un institut de statistique complète la tranche de revenu (au-dessus ou au-dessous de 50 000 dollars) des personnes qui n'ont pas répondu à cette question ; la prédiction entre dans des statistiques publiées, elle ne décide rien pour une personne.
2. **Les données.** *Adult*, 48 842 personnes du recensement américain de 1994, 14 colonnes mixtes, des valeurs manquantes qui ne tombent pas au hasard, 24 % de revenus élevés.
3. **Le protocole.** 20 % des personnes mises de côté et commitées avant toute exploration ; tout le prétraitement dans un `Pipeline` avec un `ColumnTransformer`, réentraîné dans chaque fold ; huit modèles comparés sur les mêmes cinq folds ; la PR-AUC annoncée comme score de décision avant de comparer.
4. **Le modèle.** Un gradient boosting à catégories natives : 0,829 de PR-AUC en validation croisée, contre 0,765 pour la régression logistique et 0,239 pour la baseline ; il ne remplaçait ses valeurs par défaut que s'il les battait sur 4 folds sur 5.
5. **Le score.** Ouvert une seule fois, le test donne une PR-AUC de 0,832, intervalle à 95 % de 0,821 à 0,845.
6. **Une limite.** Les erreurs ne pèsent pas pareil selon le sexe (l'audit par sous-groupe le mesure), et des données de 1994 ne disent rien des revenus d'aujourd'hui.
7. **Ensuite.** Choisir le seuil d'après l'usage (le taux de sélection face à la prévalence) plutôt que le F1, et refaire le projet sur l'enquête ACS récente.
