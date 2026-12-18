# B4 · LLM en pratique : Hugging Face, prompting, RAG et LoRA — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 6 figures et animations de la [fiche](01_fiche.md), et 6 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [204.1](#2041--panorama--modèles-de-base-instruct-et-chat--tailles-licences-hub--ce-que-fait-vraiment-un-llm-) · [204.2](#2042--charger-et-exécuter-un-modèle-avec-transformers--tokenizer-modèle-pipeline-dtype-mémoire-) · [204.3](#2043--génération--generate-décodage-arrêt-streaming--chat-templates-et-rôles-) · [204.4](#2044--prompting--zéro-shot-few-shot-instructions-sortie-structurée-raisonnement-pas-à-pas-) · [204.5](#2045--évaluer-un-llm--jeux-de-test-métriques-juge-llm-contamination-variance-) · [204.6](#2046--recherche-dinformation--découpage-bm25-recherche-dense-hybride-bases-vectorielles-) · [204.7](#2047--rag--récupérer-augmenter-le-prompt-générer-citer--évaluer-et-diagnostiquer-) · [204.8](#2048--fine-tuning--complet-ou-peft--lora-rang-alpha-modules-ciblés-qlora-) · [204.9](#2049--classer-des-textes--encodeur-fine-tuné-llm-en-zéro-shot-ou-baseline-classique-) · [204.10](#20410--usage-responsable--hallucinations-injection-de-prompt-données-licences-coûts-ai-act-)

## 204.1 · Panorama : modèles de base, instruct et chat ; tailles, licences, Hub ; ce que fait vraiment un LLM ⏩

→ Dans la fiche : [204.1](01_fiche.md#2041--panorama--modèles-de-base-instruct-et-chat--tailles-licences-hub--ce-que-fait-vraiment-un-llm-)

![Trois étapes en dents de scie : le pré-entraînement donne un modèle de base, le fine-tuning supervisé un modèle instruct, l'alignement un modèle qui préfère les réponses jugées meilleures](figures/trois_etapes.png)

*À regarder : en haut, ce que chaque étape reçoit, de moins en moins de données ; en bas, le modèle qui en sort.*

## 204.2 · Charger et exécuter un modèle avec transformers : tokenizer, modèle, pipeline, dtype, mémoire ⏩

→ Dans la fiche : [204.2](01_fiche.md#2042--charger-et-exécuter-un-modèle-avec-transformers--tokenizer-modèle-pipeline-dtype-mémoire-)

![La mémoire des poids de quatre modèles, de 0,6 à 70 milliards de paramètres, en float32, bfloat16, int8 et int4, face aux lignes de 8 et 16 Go](figures/memoire.png)

*À regarder : chaque format divise la barre par deux (l'axe est logarithmique) ; seules les barres sous la ligne des 16 Go tournent sur un portable ordinaire.*

## 204.3 · Génération : generate(), décodage, arrêt, streaming ; chat templates et rôles ⏩

→ Dans la fiche : [204.3](01_fiche.md#2043--génération--generate-décodage-arrêt-streaming--chat-templates-et-rôles-)

![Une chaîne : une liste de messages avec leurs rôles, system, user et assistant ; apply_chat_template avec add_generation_prompt, qui écrit le format que le modèle a vu à l'entraînement ; generate, qui répète passe avant, choix d'un token, ajout. Dessous, trois façons de s'arrêter : le token de fin, max_new_tokens, une chaîne d'arrêt ; et le streaming, qui affiche au fur et à mesure.](schemas/generer.png)

*À regarder : schéma de principe ; les réglages par défaut viennent de generation_config.json.*

## 204.4 · Prompting : zéro-shot, few-shot, instructions, sortie structurée, raisonnement pas à pas ⏩

→ Dans la fiche : [204.4](01_fiche.md#2044--prompting--zéro-shot-few-shot-instructions-sortie-structurée-raisonnement-pas-à-pas-)

![Une pile de cinq blocs, dans l'ordre : le rôle et les règles, dans le message système ; la tâche, précise, avec ce qu'il faut faire si l'information manque ; le contexte, entre délimiteurs ; des exemples et le format de sortie ; la question, à la fin. À droite, deux outils : un JSON qu'on vérifie avant de s'en servir, et l'auto-cohérence, un vote sur plusieurs réponses tirées.](schemas/anatomie.png)

*À regarder : c'est l'ordre de la §204.4 ; un prompt est fragile et se teste comme du code.*

## 204.5 · Évaluer un LLM : jeux de test, métriques, juge LLM, contamination, variance ⏩

→ Dans la fiche : [204.5](01_fiche.md#2045--évaluer-un-llm--jeux-de-test-métriques-juge-llm-contamination-variance-)

![Une chaîne : un jeu de test, des questions représentatives avec leur réponse de référence ; des métriques, l'exact match après normalisation, le F1 de tokens, ou un juge LLM pour les réponses ouvertes ; un score avec son intervalle. Dessous, deux pièges : la contamination, quand le test est dans les données d'entraînement, et la variance, selon la graine, le prompt ou les versions.](schemas/evaluer.png)

*À regarder : schéma de principe ; l'intervalle d'un petit jeu de test se calcule dans le ✋ de la section.*

## 204.6 · Recherche d'information : découpage, BM25, recherche dense, hybride, bases vectorielles ⏩

→ Dans la fiche : [204.6](01_fiche.md#2046--recherche-dinformation--découpage-bm25-recherche-dense-hybride-bases-vectorielles-)

![Une phrase de 13 mots découpée en chunks de 5 mots, sans recouvrement puis avec un recouvrement de 2 : l'extrait « prend son chapeau » est coupé dans le premier cas, entier dans un chunk dans le second](figures/anim_decoupage.gif)

*Suis la fenêtre orange : sans recouvrement (en haut), l'extrait encadré « prend son chapeau » est coupé en deux et aucun chunk ne le contient entier ; avec un recouvrement de 2 (en bas), la fenêtre recule de deux mots à chaque pas et le deuxième chunk le garde entier. — [version fixe](figures/anim_decoupage.png) · [pas à pas](figures/anim_decoupage_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![À gauche, la contribution d'un terme selon son nombre d'occurrences, qui plafonne à k1 + 1 ; à droite, selon la longueur relative du document, pour quatre valeurs de b](figures/bm25.png)

*À regarder : à gauche, chaque courbe plafonne à* $k_1 + 1$ *(la saturation) ; à droite, toutes les courbes passent par 1 à la longueur moyenne, et* $b$ *règle leur pente.*

![Les classements de BM25 (docs 7, 2, 9, 4) et de la recherche dense (docs 2, 5, 7, 1), puis le score RRF de chaque document avec k = 60 et le classement fusionné : 2, 7, 5, 9, 1, 4](figures/rrf.png)

*À regarder : les barres du milieu sont presque égales pour les docs 2 et 7, et deux fois plus hautes que celles des documents vus par une seule méthode.*

## 204.7 · RAG : récupérer, augmenter le prompt, générer, citer ; évaluer et diagnostiquer ⏩

→ Dans la fiche : [204.7](01_fiche.md#2047--rag--récupérer-augmenter-le-prompt-générer-citer--évaluer-et-diagnostiquer-)

![Une chaîne : indexer une fois, découper et ranger chaque passage avec BM25 et les embeddings ; récupérer à chaque question les k meilleurs passages ; augmenter le prompt avec eux ; générer une réponse qui cite ses sources. Dessous, le diagnostic : regarder d'abord la recherche, avec le recall@k, puis la réponse.](schemas/rag.png)

*À regarder : ce sont les étapes de la §204.7 ; le placement des passages dans le contexte est le ✋ de la section.*

## 204.8 · Fine-tuning : complet ou PEFT ; LoRA (rang, alpha, modules ciblés), QLoRA ⏩

→ Dans la fiche : [204.8](01_fiche.md#2048--fine-tuning--complet-ou-peft--lora-rang-alpha-modules-ciblés-qlora-)

![Une couche LoRA : la matrice W gelée, à côté du produit de B (d × r, nulle au départ) par A (r × k), et la passe avant où les deux branches s'additionnent](figures/lora.png)

*À regarder : la branche A puis B est étroite (r colonnes), à côté de la grande matrice gelée ; les deux sorties s'additionnent.*

## 204.9 · Classer des textes : encodeur fine-tuné, LLM en zéro-shot ou baseline classique ⏩

→ Dans la fiche : [204.9](01_fiche.md#2049--classer-des-textes--encodeur-fine-tuné-llm-en-zéro-shot-ou-baseline-classique-)

![Trois cartes. Une baseline classique, TF-IDF et régression logistique, quelques secondes sur CPU et des coefficients lisibles. Un encodeur fine-tuné, MiniLM avec une tête de classification. Un LLM en zéro-shot, sans exemple d'entraînement, avec une réponse à analyser et sa latence. Dessous : les trois se comparent sur les mêmes données.](schemas/trois_approches.png)

*À regarder : les trois approches de la §204.9 ; sur 20 Newsgroups, retirer les en-têtes qui trahissent la classe.*

## 204.10 · Usage responsable : hallucinations, injection de prompt, données, licences, coûts, AI Act ⏩

→ Dans la fiche : [204.10](01_fiche.md#20410--usage-responsable--hallucinations-injection-de-prompt-données-licences-coûts-ai-act-)

![Six cartes. Les hallucinations : un LLM produit la suite plausible, pas la vraie. L'injection de prompt : consignes et données sont le même texte. Les données personnelles : le RGPD et la minimisation. Les licences : celle du modèle, celle des données. Les coûts : au token, ou en matériel. L'AI Act : des obligations selon l'usage.](schemas/responsable.png)

*À regarder : les six rubriques de la §204.10 ; contre l'injection, il faut plusieurs parades à la fois.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
