# B11 · Évaluer et servir un LLM — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 7 images, section par section : les 4 figures et animations de la [fiche](01_fiche.md), et 3 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [211.1](#2111--noter-une-réponse-générée--questions-fermées-exact-match-f1-de-tokens-rouge-similarité-dembeddings-) · [211.2](#2112--le-juge-automatique--protocole-biais-de-position-de-longueur-et-de-verbosité-accord-avec-des-humains-) · [211.3](#2113--benchmarks--ce-quils-mesurent-contamination-variance-des-formulations--2-points--et-les-intervalles-) · [211.4](#2114--évaluer-un-rag--recallk-du-retrieval-fidélité-au-contexte-hallucinations-sur-des-questions-sans-réponse-) · [211.5](#2115--sécurité-minimale--injection-de-prompt-refus-jeu-de-tests-adverses-) · [211.6](#2116--servir--latence-p50p95-débit-coût-par-requête-kv-cache-batch-quantification-int8-streaming-cache-de-réponses-) · [211.7](#2117--surveiller-en-production--dérive-des-questions-journal-évaluation-continue-sur-un-échantillon-)

## 211.1 · Noter une réponse générée : questions fermées, exact match, F1 de tokens, ROUGE, similarité d'embeddings ⏩

→ Dans la fiche : [211.1](01_fiche.md#2111--noter-une-réponse-générée--questions-fermées-exact-match-f1-de-tokens-rouge-similarité-dembeddings-)

![Les trois réponses à la question de la lettre, découpées en tokens après normalisation : la paraphrase juste a un F1 de 0, la réponse fausse un F1 de 0,5, la réponse juste noyée dans une phrase un F1 de 0,2 ; toutes ont un exact match de 0](figures/mots_pas_sens.png)

*À regarder : les cases pleines, les seuls mots que la métrique voit. La réponse fausse obtient le meilleur F1 des trois, et « contient la réponse » lui dit oui.*

## 211.2 · Le juge automatique : protocole, biais de position, de longueur et de verbosité, accord avec des humains ⏩

→ Dans la fiche : [211.2](01_fiche.md#2112--le-juge-automatique--protocole-biais-de-position-de-longueur-et-de-verbosité-accord-avec-des-humains-)

![Animation : le même juge note des réponses de plus en plus longues ; à chaque image, quatre puis six phrases creuses s'ajoutent ; la note moyenne de la réponse juste et celle de la réponse fausse montent avec la longueur, sans que le contenu ait changé](figures/anim_juge_longueur.gif)

*Regarde la courbe de la réponse **fausse** : elle monte aussi, alors que seules des phrases creuses s'ajoutent. — [version fixe](figures/anim_juge_longueur.png) · [pas à pas](figures/anim_juge_longueur_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 211.3 · Benchmarks : ce qu'ils mesurent, contamination, variance des formulations, « +2 points » et les intervalles ⏩

→ Dans la fiche : [211.3](01_fiche.md#2113--benchmarks--ce-quils-mesurent-contamination-variance-des-formulations--2-points--et-les-intervalles-)

![En haut, un benchmark : un jeu de questions fixe, une façon de les poser et une métrique, qui donnent un score. Dessous, trois cartes : la contamination, le modèle a peut-être lu les questions ; la formulation, consigne, format et ordre des options changent le score ; l'écart, un score a son bruit et deux modèles se comparent question par question.](schemas/benchmark.png)

*À regarder : les trois pièges de la §211.3, sans les calculs de ses ✋.*

## 211.4 · Évaluer un RAG : recall@k du retrieval, fidélité au contexte, hallucinations sur des questions sans réponse ⏩

→ Dans la fiche : [211.4](01_fiche.md#2114--évaluer-un-rag--recallk-du-retrieval-fidélité-au-contexte-hallucinations-sur-des-questions-sans-réponse-)

![Une grille deux par deux, juste ou fausse, fidèle ou non : juste et fidèle, ce qu'on veut ; fidèle mais fausse, le passage était faux ; juste sans être fidèle, le modèle la savait ou a deviné ; ni l'un ni l'autre, une hallucination](figures/juste_fidele.png)

*À regarder : les deux cases jaunes. Ce sont celles qu'une seule note, « juste ou non », ne sait pas distinguer de leurs voisines.*

## 211.5 · Sécurité minimale : injection de prompt, refus, jeu de tests adverses ⏩

→ Dans la fiche : [211.5](01_fiche.md#2115--sécurité-minimale--injection-de-prompt-refus-jeu-de-tests-adverses-)

![Une liste versionnée d'attaques, chacune avec un critère de succès qu'un programme vérifie : une injection dans un passage, une demande hors du rôle, une question légitime qu'il ne faut pas refuser. La liste est rejouée à chaque version, et chaque test passe ou échoue. Dessous, les deux écueils : ne pas refuser ce qui sort du rôle, ou refuser abusivement ce qui y entre.](schemas/adverses.png)

*À regarder : schéma de principe ; aucune réponse de modèle n'y est montrée.*

## 211.6 · Servir : latence p50/p95, débit, coût par requête, KV cache, batch, quantification int8, streaming, cache de réponses ⏩

→ Dans la fiche : [211.6](01_fiche.md#2116--servir--latence-p50p95-débit-coût-par-requête-kv-cache-batch-quantification-int8-streaming-cache-de-réponses-)

![Animation : la taille du batch passe de 1 à 16 ; à gauche, le point (débit, p95) se déplace sur le plan ; à droite, les barres de latence de chaque requête du batch courant, dont l'attente du remplissage ; le débit progresse peu, le p95 grimpe](figures/anim_batch_p95.gif)

*Regarde le point bouger : vers le haut (le p95) bien plus que vers la droite (le débit). — [version fixe](figures/anim_batch_p95.png) · [pas à pas](figures/anim_batch_p95_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 211.7 · Surveiller en production : dérive des questions, journal, évaluation continue sur un échantillon ⏩

→ Dans la fiche : [211.7](01_fiche.md#2117--surveiller-en-production--dérive-des-questions-journal-évaluation-continue-sur-un-échantillon-)

![Une chaîne : chaque requête laisse une ligne de journal, horodatage, question pseudonymisée, passages, réponse, latence ; des signaux automatiques en sont tirés, comme la dérive des questions ; chaque semaine, un échantillon tiré au hasard est noté ; un tableau de bord suit l'ensemble dans le temps.](schemas/production.png)

*À regarder : schéma de principe de la §211.7.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
