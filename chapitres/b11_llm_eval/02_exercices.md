# B11 · Évaluer et servir un LLM — quiz, rappels, exercices papier, réflexion et entretien

> Écris tes réponses dans **ta copie** `mon_travail/b11_llm_eval/06_mes_reponses.md` (créée par `python tools/start_chapter.py B11`), jamais dans ce fichier : il est mis à jour par Claude.
> Les réponses courtes des **quiz**, des **rappels**, des exercices ✏️ B11.1 à B11.4 et de l'estimation 🧮 B11.5 se vérifient dans la **partie 0** du notebook (`wb.check`). La réflexion (🗣️ ⚖️) et l'entretien se corrigent avec `05_solutions.md`. Indices : `04_indices.md`.
> Formats de réponse : un nombre (`0.3` ou `"0,3"`), `True` ou `False` pour un vrai ou faux, une lettre seule entre guillemets pour un choix (`"B"`).
> Conventions du chapitre (fiche, encadré 📐) : une réponse se **normalise** avant d'être comparée (minuscules, ponctuation retirée, articles anglais *a*, *an*, *the* retirés, espaces réduites) ; un percentile se calcule par interpolation linéaire (`np.percentile`) ; 1 Mio = 1 024 × 1 024 octets.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Exercices du notebook](#notebook)

Légende : ★ application directe · ★★ standard · ★★★ approfondi · ★★★★ défi · ⏱️ durée indicative · parcours R = rapide, M = maths, C = code.

<a id="quiz"></a>

## 🧠 Quiz

Sans la fiche, en 3 minutes chacun. Réponds vite, vérifie les réponses courtes dans la partie 0 du notebook, puis lis les explications de `05_solutions.md`.

### B11.Q1 — Exact match, F1 de tokens, ROUGE, embeddings : ce que chaque métrique voit 🧠 ⏱️ 3 min
*Fiche §211.1 · parcours R*

a) Vrai ou faux : la réponse « Briony Lodge. » obtient un exact match de 1 contre la référence « Briony Lodge ».
b) Une réponse juste, formulée avec d'autres mots que la référence (aucun mot en commun), n'obtient de crédit que d'une de ces métriques : (A) l'exact match ; (B) le F1 de tokens ; (C) ROUGE-L ; (D) la similarité cosinus de deux embeddings de phrases.
c) Vrai ou faux : une réponse fausse qui reprend la plupart des mots de la référence peut obtenir un F1 de tokens élevé.
d) Pour un QCM à quatre options, on note le modèle par : (A) l'accuracy sur la lettre choisie ; (B) ROUGE-L entre sa phrase et l'option juste ; (C) un juge automatique.
e) Vrai ou faux : le F1 de tokens tient compte de l'ordre des mots.

### B11.Q2 — Le juge automatique : protocole, biais de position, de longueur et de verbosité 🧠 ⏱️ 3 min
*Fiche §211.2 · parcours R*

a) Pour mesurer le biais de position d'un juge qui compare deux réponses : (A) on présente chaque paire dans les deux ordres et on compte les verdicts qui changent ; (B) on demande au juge s'il préfère la première réponse ; (C) on compare la note moyenne des réponses A et des réponses B sur des paires différentes.
b) Vrai ou faux : sur une question factuelle, un juge à qui l'on montre la réponse de référence est en général plus fiable qu'un juge qui ne la voit pas.
c) Vrai ou faux : un juge d'accord avec les humains sur 90 % des réponses est forcément un bon juge.
d) Contre le biais de verbosité, on : (A) demande des réponses plus longues à tous les modèles ; (B) compare à longueur égale, ou dit au juge d'ignorer la longueur et vérifie qu'il le fait ; (C) baisse la température du juge.
e) Vrai ou faux : un juge a tendance à préférer les réponses du modèle dont il est lui-même issu.

### B11.Q3 — Benchmarks : ce qu'ils mesurent, contamination, formulations du prompt, intervalles 🧠 ★★ ⏱️ 3 min
*Fiche §211.3 · parcours R*

a) Vrai ou faux : si les questions d'un benchmark sont dans les données d'entraînement du modèle, son score sur ce benchmark surestime ce qu'il sait faire sur des questions nouvelles.
b) Le rapport de GPT-3 repère les questions contaminées en cherchant : (A) des 13-grammes communs avec les données d'entraînement ; (B) une perplexité anormalement basse ; (C) les questions que le modèle dit avoir déjà vues.
c) Vrai ou faux : changer la formulation du prompt (l'ordre des options, la consigne) peut déplacer l'accuracy de plusieurs points sans toucher au modèle.
d) Le modèle B fait +2 points de plus que A sur 200 questions communes. (A) B est meilleur, l'écart est positif ; (B) il faut l'intervalle de la différence appariée (ou McNemar) avant de conclure ; (C) il faut 2 000 questions, sinon on ne peut rien dire du tout.
e) Vrai ou faux : dans une arène où des utilisateurs comparent deux réponses à leurs propres questions, il n'y a pas de jeu de questions fixe qu'un modèle aurait pu apprendre par cœur.

### B11.Q4 — RAG, sécurité, service et surveillance : vrai ou faux 🧠 ★★ ⏱️ 3 min
*Fiche §211.4 à §211.7 · parcours R*

a) Vrai ou faux : le recall@k dit si le bon passage est parmi les k premiers, pas si la réponse finale est juste.
b) Vrai ou faux : une réponse juste qui cite un passage qui ne contient pas la réponse est fidèle à son contexte.
c) Pour mesurer le taux d'hallucination d'un RAG : (A) on pose des questions dont la réponse n'est pas dans le corpus et on compte les réponses inventées ; (B) on compte les réponses qui citent un passage ; (C) on mesure la perplexité des réponses.
d) Vrai ou faux : un p95 de 2 s veut dire que 5 % des requêtes prennent plus de 2 s.
e) Vrai ou faux : sur CPU, servir les requêtes par batch de 8 multiplie le débit par 8.
f) Passer les poids des couches linéaires de float32 à int8 divise leur taille par environ : (A) 2 ; (B) 4 ; (C) 8.
g) Vrai ou faux : si le taux de « je ne sais pas » monte en production, c'est la preuve que le modèle s'est dégradé.

<a id="rappels"></a>

## 🔁 Rappels

### B11.R1 — Ch. B4 : recall@k, MRR et la réponse citée d'un RAG 🔁 ★ ⏱️ 5 min
*Fiche §211.4 · B4 · parcours R*

Pour cinq questions, le premier passage pertinent que rend le retrieval est au rang 1, 3, absent du top 10, 2 et 6.

a) Que vaut le recall@3 ? (2 décimales)
b) Que vaut le MRR calculé sur le top 10 (un passage absent compte 0) ? (2 décimales)
c) Vrai ou faux : un RAG peut avoir un recall@3 de 1 et répondre faux à toutes les questions.
d) Une citation « vérifiée » au sens de B4 veut dire : (A) le passage cité contient les mots de la réponse ; (B) le modèle a mis un numéro entre crochets ; (C) la réponse est exacte.

### B11.R2 — Ch. B9 : bootstrap apparié et McNemar : quand un écart entre deux modèles est-il réel ? 🔁 ★★ ⏱️ 5 min
*Fiche §211.3 · B9 · parcours R*

Deux modèles A et B répondent aux mêmes 200 questions. A a raison et B tort sur 14 questions ; A a tort et B raison sur 6.

a) Pour comparer A et B, on calcule : (A) deux intervalles séparés et on regarde s'ils se chevauchent ; (B) l'intervalle bootstrap de la différence **appariée**, question par question.
b) La statistique de McNemar avec correction de continuité, $(|b - c| - 1)^2 / (b + c)$, vaut ? (2 décimales)
c) Vrai ou faux : avec une p-valeur de 0,11, l'écart entre A et B n'est pas démontré.

### B11.R3 — Ch. B3 : le KV cache : ce qu'il garde, ce qu'il évite de recalculer, ce qu'il coûte en mémoire 🔁 ★ ⏱️ 5 min
*Fiche §211.6 · B3 · parcours R*

a) Le KV cache garde : (A) les clés et les valeurs des tokens déjà lus, dans chaque couche ; (B) les poids d'attention de la dernière couche ; (C) les logits des tokens déjà générés.
b) Un modèle a 12 couches et 12 têtes d'attention de dimension 64 (chaque tête a ses clés et ses valeurs), en float16. Combien de Kio le KV cache prend-il **par token** ? (un entier ; 1 Kio = 1 024 octets)
c) Vrai ou faux : le KV cache accélère la génération, mais sa mémoire grandit avec la longueur du contexte et avec la taille du batch.

<a id="papier"></a>

## ✏️ 🧮 Papier-crayon

### Ex B11.1 — Exact match et F1 de tokens à la main sur six réponses ✏️ ★★ ⏱️ 15 min
**Objectif :** calculer les deux métriques d'une question fermée et voir ce que chacune récompense.
**Prérequis :** fiche §211.1 · **Parcours :** R, M

Question : « Dans quelle auberge le voyageur passe-t-il la nuit ? ». Références acceptées : « the Red Lion inn » et « Red Lion ». Six réponses :

| | Réponse |
|---|---|
| (1) | The Red Lion Inn. |
| (2) | red lion |
| (3) | at the Red Lion, an inn |
| (4) | the Black Lion inn |
| (5) | Lion |
| (6) | I don't know |

Pour chaque réponse, on garde la **meilleure** des deux références.

a) L'exact match de la réponse (1) ?
b) L'exact match de la réponse (2) ?
c) Le F1 de tokens de la réponse (3) ? (3 décimales)
d) Le F1 de tokens de la réponse (4) ? (3 décimales)
e) Le F1 de tokens de la réponse (5) ? (3 décimales)
f) L'exact match moyen des six réponses ? (3 décimales)
g) Le F1 moyen des six réponses ? (3 décimales)
h) Un humain juge (3) juste et (4) fausse. (A) le F1 les sépare nettement ; (B) le F1 donne presque autant à (4) qu'à (3) ; (C) le F1 les juge toutes deux fausses.

### Ex B11.2 — Un juge et un humain sur dix réponses : accord, kappa de Cohen, kappa quadratique ✏️ ★★ ⏱️ 15 min
**Objectif :** mesurer l'accord de deux notateurs au-delà du hasard.
**Prérequis :** fiche §211.2 · **Parcours :** R, M

Dix réponses notées 0 (faux), 1 (partiel) ou 2 (juste) :

| Réponse | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Humain | 2 | 2 | 1 | 0 | 2 | 0 | 1 | 2 | 0 | 2 |
| Juge | 2 | 2 | 2 | 0 | 2 | 1 | 1 | 2 | 2 | 2 |

a) L'accord brut $p_o$ ? (2 décimales)
b) L'accord attendu par hasard $p_e$, calculé avec les parts de chaque note chez l'humain et chez le juge ? (2 décimales)
c) Le kappa de Cohen ? (3 décimales)
d) Le kappa quadratique, avec les poids $(i - j)^2$ ? (3 décimales)
e) Quelle réponse coûte le plus cher au kappa quadratique ? (le numéro, un entier)
f) Vrai ou faux : ce juge est plus indulgent que l'humain.

### Ex B11.3 — Contamination à la main : les n-grammes qu'une question partage avec un corpus ✏️ ★★ ⏱️ 15 min
**Objectif :** compter les n-grammes communs d'un texte de test et d'un corpus, et choisir n.
**Prérequis :** fiche §211.3 · **Parcours :** M

Le corpus d'entraînement contient la phrase « It is a capital mistake to theorize before one has data. » Un benchmark contient la question : « Complete the sentence: it is a capital mistake to theorize before one has ». Les mots sont en minuscules, sans ponctuation.

a) Combien de 3-grammes (avec leurs répétitions) la question a-t-elle ?
b) Quelle part de ses 3-grammes est dans le corpus ? (3 décimales)
c) Combien de 8-grammes la question a-t-elle ?
d) Quelle part de ses 8-grammes est dans le corpus ? (3 décimales)
e) La question écrit « theorise » (orthographe britannique) au lieu de « theorize ». Quelle part de ses 3-grammes est alors dans le corpus ? (3 décimales)
f) Le rapport de GPT-3 prend n = 13 plutôt que n = 3, parce que : (A) des 3-grammes comme « it is a » sont dans n'importe quel texte anglais : trop de fausses alertes ; (B) un 13-gramme se calcule plus vite ; (C) les questions ont toujours 13 mots.

### Ex B11.4 — Servir à la main : p50, p95, débit, coût en tokens et mémoire du KV cache ✏️ ★★ ⏱️ 20 min
**Objectif :** calculer les nombres qu'on attend d'un service de LLM.
**Prérequis :** fiche §211.6 · **Parcours :** R, M

Dix requêtes servies l'une après l'autre ont pris (en secondes) : 0,8 · 0,9 · 0,9 · 1,0 · 1,0 · 1,1 · 1,2 · 1,3 · 2,5 · 4,0.

a) Le p50 (la médiane) ? (2 décimales)
b) Le p95, par interpolation linéaire (`np.percentile`) ? (3 décimales)
c) Le débit, en requêtes par seconde ? (3 décimales)
d) Une requête envoie 900 tokens et en reçoit 60. L'API facture 0,15 dollar par million de tokens envoyés et 0,60 dollar par million de tokens reçus. Combien coûtent 10 000 requêtes, en dollars ? (2 décimales)
e) Un modèle a 16 couches, 8 têtes de clés et de valeurs de dimension 64, en float16. Combien de Mio le KV cache d'**une** séquence de 4 096 tokens prend-il ? (un entier)
f) Et pour un batch de 8 séquences de 4 096 tokens, en Gio ? (1 décimale)
g) Sur ce serveur, un batch de 8 requêtes prend 2,4 s, une requête seule 1,0 s. Vrai ou faux : le batch donne un meilleur débit, mais chaque requête du batch attend 2,4 s au lieu de 1,0 s.

### Ex B11.5 — Fermi : un assistant RAG pour 2 000 employés, API facturée au token ou GPU loué 🧮 ★★ ⏱️ 15 min
**Objectif :** estimer le coût mensuel d'un assistant et choisir entre une API et un serveur à soi.
**Prérequis :** fiche §211.6 · **Parcours :** R, M

Une entreprise de 2 000 employés veut un assistant qui répond sur ses documents internes. Hypothèses : chaque employé pose 5 questions par jour ouvré, 20 jours ouvrés par mois ; une requête envoie 2 000 tokens (la question et cinq passages) et en reçoit 200. L'API facture 0,15 dollar par million de tokens envoyés et 0,60 dollar par million reçus. Un GPU loué coûte 1,50 dollar de l'heure, allumé tout le mois (730 h).

a) Combien de requêtes par mois ? (un entier)
b) Le coût mensuel de l'API, en dollars ? (un entier, arrondi)
c) Le coût mensuel du GPU loué, en dollars ? (un entier, arrondi)
d) Si les requêtes tombent toutes pendant les 8 heures de bureau, combien de requêtes par seconde en moyenne ? (2 décimales)
e) Conclusion : (A) l'API coûte plus de dix fois moins cher ; elle se discute seulement si les documents ne peuvent pas sortir de l'entreprise ; (B) le GPU est moins cher dès 2 000 employés ; (C) les deux coûtent à peu près pareil.

<a id="reflexion"></a>

## 🗣️ ⚖️ Réflexion

### Ex B11.6 — « +2 points sur le benchmark » : répondre à une manager en cinq lignes 🗣️ ★ ⏱️ 10 min
**Objectif :** expliquer simplement pourquoi un écart de score ne suffit pas pour décider.
**Prérequis :** fiche §211.3 · **Parcours :** R

Ta manager a lu qu'un nouveau modèle open source fait « +2 points » sur un benchmark connu à 500 questions par rapport à celui que vous utilisez. Elle veut changer dès lundi. Réponds-lui en **cinq lignes au plus**, sans jargon : ce que « +2 points » peut vouloir dire ou pas, deux raisons de douter, et ce que tu proposes de mesurer avant lundi, sur quoi.

### Ex B11.7 — Évaluer avec les vraies questions des utilisateurs : journal, données personnelles, juge biaisé ⚖️ ★★ ⏱️ 15 min
**Objectif :** décider ce qu'une évaluation continue a le droit de garder et de faire.
**Prérequis :** fiche §211.2, §211.7 · **Parcours :** R

Ton équipe sert un assistant RAG aux conseillers d'une banque. Pour l'évaluer en continu, elle propose de journaliser chaque question, les passages et la réponse, puis de faire noter chaque semaine un échantillon par un grand modèle d'une API externe. Réponds dans ta copie :

1. Que contiennent probablement ces questions, et que faut-il en retirer ou masquer avant de les garder ? Combien de temps les garder ?
2. Envoyer l'échantillon à une API externe pour le juge : quelles questions poses-tu (contrat, lieu de traitement, réutilisation pour l'entraînement) ?
3. Le juge préfère les réponses longues et celles de son propre modèle. Quelles décisions pourraient être faussées, et comment le vérifier sur l'échantillon ?
4. Qui doit pouvoir lire une réponse que le juge a notée « dangereuse », et que fait-on de cette réponse ?

Les références juridiques sont un repère de culture professionnelle, pas un conseil juridique.

<a id="entretien"></a>

## 💼 Entretien

Réponds à voix haute en une minute, puis compare avec `05_solutions.md` : réponse modèle et relances possibles.

### B11.E1 — Comment évalues-tu un assistant RAG avant de le mettre en production ? 💼 ★★ ⏱️ 10 min
*Fiche §211.4, §211.5 · parcours R*

« Vous avez construit un assistant qui répond sur nos documents. Comment savez-vous qu'il est prêt pour la production ? Quels chiffres me montrez-vous ? »

### B11.E2 — Peut-on faire confiance à un LLM comme juge ? Comment le vérifies-tu ? 💼 ★★ ⏱️ 10 min
*Fiche §211.2 · parcours R*

« Votre équipe note les réponses de son modèle avec un autre LLM. Pourquoi devrais-je croire ces notes ? »

### B11.E3 — La latence de ton LLM est trop haute et la facture aussi : que fais-tu, dans quel ordre ? 💼 ★★ ⏱️ 10 min
*Fiche §211.6, §211.7 · parcours R*

« Notre assistant répond en 6 secondes au p95 et coûte trop cher. Par quoi commencez-vous ? »

<a id="notebook"></a>

## Exercices du notebook

Ces exercices sont dans `03_notebook.ipynb`, en six parties : **noter une réponse** (B11.8 à B11.10 : ta librairie `llm_eval.py`, les métriques piégées, quatre métriques contre des notes humaines), **le juge automatique** (B11.11 à B11.13), **les benchmarks** (B11.14 et B11.15 : contamination, formulations), **le RAG et sa sécurité** (B11.16 et B11.17), **servir** (B11.18 à B11.20 : latences, int8, KV cache, batch, streaming, cache de réponses), **surveiller** (B11.21) et le **défi** (B11.22).

| ID | Titre | Type | ★ | ⏱️ | 🚀 |
|---|---|---|---|---|---|
| B11.8 | exact_match, token_f1 et judge_agreement | 🔨 | ★★ | 25 | |
| B11.9 | Prédire : quelle métrique se laisse tromper par cinq réponses piégées ? | 🔮 | ★ | 10 | |
| B11.10 | Quatre métriques contre des notes humaines : SmolLM2 et Qwen2.5 sur trente questions | 📦 | ★★ | 25 | |
| B11.11 | Prédire : le juge change-t-il d'avis quand on échange les réponses A et B ? | 🔮 | ★ | 10 | |
| B11.12 | Un juge automatique : protocole, accord avec les humains, intervalle, biais de position corrigé | 📦 | ★★★ | 20 | |
| B11.13 | Le harnais d'évaluation qui flatte le nouveau modèle : quatre défauts | 🐛 | ★★ | 25 | |
| B11.14 | ngram_overlap, puis l'audit de contamination d'un benchmark de passages | 🔨 | ★★ | 25 | |
| B11.15 | Cinq formulations d'un QCM, deux modèles : la variance du prompt et les intervalles | 🔬 | ★★★ | 25 | |
| B11.16 | Évaluer un RAG : recall@k, fidélité aux passages, hallucinations sur des questions sans réponse | 📦 | ★★★ | 20 | |
| B11.17 | Un jeu de tests adverses versionné : injections, refus, et le test qui attrape une régression | 🛠️ | ★★ | 25 | |
| B11.18 | latency_summary | 🔨 | ★★ | 15 | |
| B11.19 | Prédire : SmolLM2 en int8, taille, vitesse sur CPU et réponses | 🔮 | ★ | 10 | |
| B11.20 | Servir moins cher : KV cache, streaming, batch et cache de réponses, mesurés | 📦 | ★★★ | 25 | |
| B11.21 | Lire le tableau de bord de production : dérive des questions, « je ne sais pas », évaluation sur échantillon | 📈 | ★★ | 20 | |
| B11.22 | Défi : la fiche d'évaluation d'un petit RAG (BM25 + SmolLM2), avec intervalles, test d'injection et budget de latence | 🏆 | ★★★ | 35 | |

Tout tourne sur CPU : les réponses des modèles, le juge et les mesures lentes sont précalculés ; seuls l'int8, le KV cache, le streaming et le défi font tourner SmolLM2 en direct (≈ 2 min en tout). Aucun exercice n'est marqué 🚀.
