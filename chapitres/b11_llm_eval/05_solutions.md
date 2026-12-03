# B11 · Évaluer et servir un LLM — solutions

> Lis une solution **après** avoir vraiment essayé (règle des 15 minutes, puis les indices de `04_indices.md`). Pour chaque exercice : la réponse, la démarche (le *pourquoi*), les erreurs fréquentes et une variante pour aller plus loin. Les réponses courtes des quiz, des rappels et des exercices ✏️ B11.1 à B11.4 et 🧮 B11.5 se vérifient aussi dans la partie 0 du notebook, où elles sont recalculées avec la référence de `llm_eval.py`, scikit-learn et NumPy ; les exercices du notebook sont résolus et exécutés dans `05_solutions.ipynb`, dont viennent tous les nombres ci-dessous (les durées de B11.20 et B11.22 dépendent de la machine).

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B11.Q1 — Exact match, F1 de tokens, ROUGE, embeddings : ce que chaque métrique voit
a) **Vrai** : la normalisation retire le point ; « briony lodge » = « briony lodge ». b) **D** : seul un encodeur de phrases compare le sens ; EM, F1 et ROUGE comptent des mots communs. c) **Vrai** : « the Duke of Wellington » obtient 0,67 contre « the Duke of Balmoral ». d) **A** : une lettre se compare à une lettre ; l'accuracy est la métrique d'un QCM. e) **Faux** : un sac de mots n'a pas d'ordre ; c'est ROUGE-L (la plus longue sous-séquence commune) qui le regarde.
**À retenir** : EM et F1 comparent des mots normalisés ; aucune métrique automatique ne sait si une réponse est vraie.

### B11.Q2 — Le juge automatique : protocole, biais de position, de longueur et de verbosité
a) **A** : on garde les mêmes réponses et on change leur ordre ; tout changement de verdict vient de la position. b) **Vrai** : la référence transforme une question de connaissance en une comparaison, ce qu'un juge fait mieux. c) **Faux** : si les deux disent « juste » 90 % du temps au hasard, l'accord de hasard vaut déjà 82 % ; c'est le kappa qui compte. d) **B** : comparer à longueur égale (ou pénaliser la longueur) et vérifier. e) **Vrai** : l'auto-préférence est un des biais mesurés par Zheng et coll.
**À retenir** : un juge est un modèle ; ses biais se mesurent par des expériences où l'on ne change qu'une chose.

### B11.Q3 — Benchmarks : ce qu'ils mesurent, contamination, formulations du prompt, intervalles
a) **Vrai**. b) **A** : des 13-grammes communs avec les données d'entraînement. c) **Vrai** : en B11.15, Qwen2.5 va de 32,5 % à 70 % sur le même QCM selon la formulation. d) **B** : l'intervalle de la différence appariée (ou McNemar) ; 200 questions appariées disent déjà quelque chose. e) **Vrai** : les questions d'une arène sont celles des utilisateurs, renouvelées ; l'arène a d'autres biais (le style, la longueur, les sujets des votants).
**À retenir** : un score de benchmark se lit avec sa formulation, son intervalle et une question : « le modèle a-t-il pu voir ces questions ? ».

### B11.Q4 — RAG, sécurité, service et surveillance : vrai ou faux
a) **Vrai**. b) **Faux** : juste mais pas justifiée par ses passages ; l'utilisateur ne peut pas vérifier. c) **A**. d) **Vrai**. e) **Faux** : sur deux cœurs de CPU déjà occupés, le débit de SmolLM2 passe de 0,52 à 0,69 requête par seconde entre les batchs de 1 et de 8 (× 1,3, pas × 8). f) **B** : 4 octets → 1 octet. g) **Faux** : sans changement de modèle ni de prompt, ce sont d'abord les questions qui ont changé.
**À retenir** : chaque nombre d'un service mesure un étage précis ; on le lit avec ce qu'il ne dit pas.

<a id="rappels"></a>

## 🔁 Rappels

### B11.R1 — Ch. B4 : recall@k, MRR et la réponse citée d'un RAG
a) **0,60** : rangs 1, 3 et 2 sur cinq questions. b) **0,40** : $(1 + 1/3 + 0 + 1/2 + 1/6)/5 = 2/5$. c) **Vrai** : le générateur peut ne pas se servir du bon passage (en B11.16, le recall@3 vaut 0,5 et SmolLM2 ne répond juste que 8 fois sur 30). d) **A**.
**À retenir** : le recall@k note le retrieval, pas la réponse.

### B11.R2 — Ch. B9 : bootstrap apparié et McNemar : quand un écart entre deux modèles est-il réel ?
a) **B**. b) **2,45** : $(|14 - 6| - 1)^2 / 20 = 49 / 20$. c) **Vrai** : p > 0,05 ne prouve pas l'égalité, il dit que l'écart n'est pas démontré avec ces 200 questions.
**À retenir** : mêmes questions, comparaison appariée ; seuls les désaccords informent.

### B11.R3 — Ch. B3 : le KV cache : ce qu'il garde, ce qu'il évite de recalculer, ce qu'il coûte en mémoire
a) **A**. b) **36** Kio : $2 \times 12 \times 12 \times 64 \times 2 = 36\ 864$ octets. c) **Vrai**.
**À retenir** : $2 \times L \times n_{kv} \times d_{tête} \times$ octets par token, multiplié par la longueur et par le batch.

<a id="papier"></a>

## ✏️ 🧮 Papier-crayon

### Ex B11.1 — Exact match et F1 de tokens à la main sur six réponses ✏️
**Réponse** : a) **1** ; b) **1** ; c) **0,857** ; d) **0,667** ; e) **0,667** ; f) **0,333** ; g) **0,698** ; h) **B**.
**Démarche** : les références normalisées sont « red lion inn » et « red lion ». (1) devient « red lion inn » : EM = 1. (2) « red lion » égale la seconde référence : EM = 1. (3) devient « at red lion inn » (« the » et « an » disparaissent) : contre « red lion inn », 3 mots communs, P = 3/4, R = 1, F1 = 6/7 ≈ 0,857 ; contre « red lion », F1 = 2/3 ; on garde 0,857. (4) « black lion inn » : 2 mots communs sur 3 de chaque côté, F1 = 2/3 ; contre « red lion », 0,4. (5) « lion » contre « red lion » : P = 1, R = 1/2, F1 = 2/3. (6) : 0. Moyennes : EM 2/6, F1 $(1 + 1 + 0{,}857 + 0{,}667 + 0{,}667 + 0)/6 ≈ 0{,}698$. h) Le F1 donne 0,667 à une réponse fausse et 0,857 à une réponse juste : il ne les sépare presque pas.
**Erreurs fréquentes** : oublier la seconde référence (b vaudrait 0) ; garder « an » (c donnerait 0,75) ; diviser la moyenne par 5 en oubliant la réponse (6).
**Variante** : la réponse « Red Lion, Red Lion ». Réponse : EM 0 ; contre « red lion », 2 mots communs (min des comptes), P = 2/4, R = 1, F1 = 2/3 ; un ensemble au lieu d'un sac aurait donné 1.

### Ex B11.2 — Un juge et un humain sur dix réponses : accord, kappa de Cohen, kappa quadratique ✏️
**Réponse** : a) **0,70** ; b) **0,42** ; c) **0,483** ; d) **0,559** ; e) **9** ; f) **Vrai**.
**Démarche** : les colonnes 3, 6 et 9 diffèrent : $p_o = 0{,}7$. Parts de l'humain : 0,3 / 0,2 / 0,5 ; du juge : 0,1 / 0,2 / 0,7 ; $p_e = 0{,}03 + 0{,}04 + 0{,}35 = 0{,}42$. $\kappa = (0{,}7 - 0{,}42)/0{,}58 ≈ 0{,}483$. Kappa quadratique : les désaccords pèsent 1 (colonne 3), 1 (6) et 4 (9), soit 0,6 en moyenne ; l'attendu vaut $\sum p_h(i) \cdot p_j(j) \cdot (i-j)^2 = 0{,}06 + 0{,}84 + 0{,}02 + 0{,}14 + 0{,}2 + 0{,}1 = 1{,}36$ ; $\kappa_w = 1 - 0{,}6/1{,}36 ≈ 0{,}559$. e) La colonne 9 : 0 contre 2. f) Le juge met 2 sept fois, l'humain cinq.
**Erreurs fréquentes** : rapporter $p_o - p_e$ (0,28) ; calculer $p_e$ avec les parts d'un seul notateur ; pondérer par $|i - j|$ au lieu de $(i - j)^2$.
**Variante** : le juge recopie l'humain sauf sur la colonne 9. Réponse : $p_o = 0{,}9$ ; parts du juge 0,2 / 0,2 / 0,6 ; $p_e = 0{,}06 + 0{,}04 + 0{,}30 = 0{,}40$ ; $\kappa = 0{,}5/0{,}6 ≈ 0{,}833$.

### Ex B11.3 — Contamination à la main : les n-grammes qu'une question partage avec un corpus ✏️
**Réponse** : a) **11** ; b) **0,727** ; c) **6** ; d) **0,500** ; e) **0,455** ; f) **A**.
**Démarche** : la question a 13 mots (complete, the, sentence, it, is, a, capital, mistake, to, theorize, before, one, has) : 11 trigrammes. Les trois premiers contiennent « complete », « the » ou « sentence » ; les huit autres sont dans la phrase du corpus : 8/11. Six 8-grammes ; ceux qui commencent à « it », « is » et « a » tiennent dans le corpus : 3/6. Avec « theorise », trois trigrammes disparaissent : 5/11. f) Un trigramme comme « it is a » est partout : 3 donne des fausses alertes ; 13 en donne très peu, mais une faute de frappe tous les dix mots suffit à cacher une copie.
**Erreurs fréquentes** : compter 13 trigrammes (un par mot) ; compter « the sentence it » comme commun ; diviser par le nombre de n-grammes du corpus au lieu de ceux de la question.
**Variante** : la question complète la phrase par « data ». Réponse : 14 mots, 12 trigrammes, 9 dans le corpus (0,75) ; 7 huit-grammes, 4 dans le corpus (0,571).

### Ex B11.4 — Servir à la main : p50, p95, débit, coût en tokens et mémoire du KV cache ✏️
**Réponse** : a) **1,05** s ; b) **3,325** s ; c) **0,680** requête par seconde ; d) **1,71** dollar ; e) **128** Mio ; f) **1,0** Gio ; g) **Vrai**.
**Démarche** : a) la moyenne des 5e et 6e valeurs triées. b) position $0{,}95 \times 9 = 8{,}55$ : $2{,}5 + 0{,}55 \times (4{,}0 - 2{,}5) = 3{,}325$. c) $10 / 14{,}7$. d) $10\ 000 \times (900 \times 0{,}15 + 60 \times 0{,}60)/10^6 = 1{,}71$ dollar : le prompt coûte quatre fois plus que la réponse, malgré un prix au token quatre fois plus bas. e) $2 \times 16 \times 8 \times 64 \times 4\ 096 \times 2 = 134\ 217\ 728$ octets = 128 Mio. f) 8 × 128 Mio = 1 024 Mio = 1 Gio. g) Débit 3,3 contre 1 requête par seconde ; latence 2,4 s contre 1,0 s.
**Erreurs fréquentes** : la moyenne (1,47) au lieu de la médiane ; le p95 « au plus proche » (4,0) ; inverser les prix ; oublier le facteur 2 des clés et des valeurs.
**Variante** : le même modèle avec un contexte de 32 768 tokens et un batch de 4. Réponse : $128 \times 8 \times 4 = 4\ 096$ Mio = 4 Gio, plus que les poids d'un modèle de 1 B en bfloat16.

### Ex B11.5 — Fermi : un assistant RAG pour 2 000 employés, API facturée au token ou GPU loué 🧮
**Réponse** : a) **200 000** requêtes ; b) **84** dollars ; c) **1 095** dollars ; d) **0,35** requête par seconde ; e) **A**.
**Démarche** : $2\ 000 \times 5 \times 20 = 200\ 000$. API : $200\ 000 \times (2\ 000 \times 0{,}15 + 200 \times 0{,}60)/10^6 = 200\ 000 \times 0{,}00042 = 84$ dollars. GPU : $1{,}50 \times 730 = 1\ 095$ dollars. Débit moyen : $200\ 000 / (20 \times 8 \times 3\ 600) ≈ 0{,}35$ requête par seconde, que n'importe quel serveur absorbe : le GPU passe l'essentiel du mois à attendre.
**Erreurs fréquentes** : compter le GPU seulement aux heures de bureau (il est loué tout le mois) ; oublier les passages dans les tokens envoyés.
**Variante** : les documents ne peuvent pas sortir de l'entreprise. Réponse : l'API d'un fournisseur externe est exclue (ou demande un contrat et un hébergement dédiés) ; un serveur à soi, éteint la nuit (≈ 240 h, 360 dollars), devient l'option ; un petit modèle sur CPU (B11.20) se discute si la qualité, mesurée sur vos questions, suffit.

<a id="reflexion"></a>

## 🗣️ ⚖️ Réflexion

### Ex B11.6 — « +2 points sur le benchmark » : répondre à une manager en cinq lignes 🗣️
**Réponse modèle** : « Deux points sur 500 questions, c'est à peu près l'erreur de mesure d'un seul score : l'écart peut venir du hasard des questions. Et ce benchmark n'est pas notre métier : ses questions ont pu être vues pendant l'entraînement du nouveau modèle, et sa formulation peut favoriser l'un ou l'autre. D'ici lundi, je fais répondre les deux modèles à nos 200 questions réelles annotées, avec le même prompt, et je calcule l'écart **apparié** avec son intervalle, plus la latence et le coût par requête. Si l'intervalle est clairement positif sans latence en plus, on change ; sinon on garde l'actuel et on note pourquoi. »
**Ce qui compte** : le bruit d'une mesure ; la contamination ou l'écart au métier ; une mesure proposée, sur nos questions, appariée ; une règle de décision écrite avant de mesurer.

### Ex B11.7 — Évaluer avec les vraies questions des utilisateurs : journal, données personnelles, juge biaisé ⚖️
**Réponse** : 1. Des noms de clients, des numéros de compte, des montants, parfois des situations sensibles (santé, dettes) : on masque ou pseudonymise à l'écriture du journal (motifs d'IBAN, de numéros, noms détectés), on ne garde que ce qui sert l'évaluation, pour une durée fixée à l'avance (quelques semaines pour les journaux bruts, plus longtemps pour un échantillon annoté et nettoyé). 2. Un contrat de sous-traitance (RGPD, art. 28) ; où sont traitées les données (hors de l'UE, un transfert à encadrer) ; l'engagement de ne pas les garder ni s'en servir pour entraîner ; à défaut, un juge hébergé en interne. 3. Une comparaison de deux prompts ou de deux modèles dont l'un répond plus long ou ressemble au juge serait faussée ; on le vérifie sur l'échantillon en comparant les notes du juge à des notes humaines, séparément pour les réponses longues et courtes. 4. Un petit groupe désigné (conformité, l'équipe produit), pas toute l'équipe ; la réponse est vérifiée par un humain, l'incident journalisé, et la question rejoint le jeu de tests adverses.
**Démarche** : une évaluation continue est un traitement de données à part entière : finalité, minimisation, durée, sous-traitants ; et un juge automatique prend des décisions qu'il faut auditer comme un modèle.
**Erreurs fréquentes** : journaliser tout « pour plus tard » ; envoyer des données clients à une API sans contrat ; croire le juge sans l'avoir comparé à des humains.
**Variante** : un conseiller demande l'effacement des questions qu'il a posées. Réponse : il faut pouvoir les retrouver (un identifiant de conseiller pseudonymisé dans le journal) et les effacer aussi des échantillons annotés.

<a id="entretien"></a>

## 💼 Entretien

### B11.E1 — Comment évalues-tu un assistant RAG avant de le mettre en production ? 💼
**Réponse modèle en 60 secondes** : « Je construis d'abord un jeu d'évaluation : des questions réelles annotées avec leur réponse et le passage qui la contient, plus des questions **sans** réponse dans le corpus. J'évalue ensuite par étages : le retrieval par le recall@k ; la réponse par l'exact match ou "contient la réponse" sur les questions fermées, et par un juge vérifié contre des notes humaines sur les questions ouvertes ; la fidélité, c'est-à-dire que la réponse est justifiée par les passages ; et le taux d'hallucination sur les questions sans réponse, toujours à côté du taux de bonnes réponses. J'ajoute un jeu de tests adverses (injections, refus abusifs) qui tourne comme un test de non-régression, et je mesure la latence p50 et p95 et le coût par requête. Chaque taux a son intervalle, et je fixe avant de mesurer les seuils qui décident la mise en production. »
**Ce qui compte** : un jeu annoté avec des questions sans réponse ; l'évaluation par étages ; la fidélité ; les attaques ; la latence et le coût ; les intervalles et des seuils écrits à l'avance.
**Relances possibles** : « Combien de questions faut-il ? » (assez pour que l'intervalle tranche la décision : avec 30, un taux de 50 % a ± 18 points ; avec 300, ± 6) · « Et après la mise en production ? » (journal, dérive des questions, échantillon noté chaque semaine, les cas ratés rejoignent le jeu d'évaluation)

### B11.E2 — Peut-on faire confiance à un LLM comme juge ? Comment le vérifies-tu ? 💼
**Réponse modèle en 60 secondes** : « Oui, si on l'a vérifié comme n'importe quel modèle. Un juge a des biais connus : il préfère une position, les réponses longues, son propre style ; il se trompe sur les faits qu'il ne connaît pas. Je le cadre par un protocole : une grille explicite, la référence quand elle existe, les deux ordres pour une comparaison, une sortie qu'on analyse sans ambiguïté. Puis je le mesure : je fais noter 100 réponses par deux humains, leur kappa est le plafond ; je fais noter les mêmes par le juge, et je le garde si son kappa avec les humains approche celui des humains entre eux, intervalle compris. Je mesure aussi ses biais, en échangeant les réponses et en allongeant une réponse sans changer son contenu. Et je refais tout cela à chaque changement de juge ou de grille. »
**Ce qui compte** : les biais nommés ; le protocole ; le kappa contre des humains, avec un plafond humain ; des expériences de biais ; la revérification.
**Relances possibles** : « Pourquoi pas l'accord brut ? » (il compte l'accord dû au hasard : deux notateurs qui disent « juste » 90 % du temps s'accordent à 82 % sans rien regarder) · « Un petit modèle peut-il juger ? » (en B11.12, un juge de 0,5 B donne la même note à tout : kappa 0 ; il faut un juge plus fort, et toujours le vérifier)

### B11.E3 — La latence de ton LLM est trop haute et la facture aussi : que fais-tu, dans quel ordre ? 💼
**Réponse modèle en 60 secondes** : « D'abord mesurer : où part le temps (le temps avant le premier token, la génération, le retrieval) et où partent les tokens (souvent le prompt : les passages et l'historique). Ensuite les leviers qui ne coûtent rien en qualité : le streaming, pour que le premier mot arrive vite ; un cache de réponses pour les questions répétées ; un prompt plus court, moins de passages ou mieux choisis ; le batch continu côté serveur. Puis les leviers qui peuvent coûter de la qualité, que je mesure sur l'évaluation avant de les garder : un modèle plus petit, la quantification int8 ou int4, une réponse plus courte. Enfin je surveille le p95 et le coût par requête dans le temps, parce que la longueur des questions et des documents dérive. »
**Ce qui compte** : mesurer avant d'agir ; le TTFT et le streaming ; les tokens du prompt ; les leviers gratuits avant ceux qui coûtent ; l'évaluation avant de garder une quantification.
**Relances possibles** : « Le batch, c'est toujours mieux ? » (sur GPU, il multiplie le débit ; sur un CPU déjà occupé, il gagne peu et allonge chaque requête : en B11.18, × 1,3 de débit pour un p95 multiplié par 6,6 au batch 8) · « Et la quantification ? » (elle divise la mémoire et souvent le temps, mais un petit modèle peut se casser : SmolLM2 en int8 passe de 6 à 3 bonnes réponses sur 30)

<a id="notebook"></a>

## Notebook

### Ex B11.8 — exact_match, token_f1 et judge_agreement 🔨
**Réponse** : a) EM moyen de SmolLM2 **0,0333** (1 réponse sur 30) ; b) F1 moyen de Qwen2.5 **0,5169** ; c) kappa entre notes humaines et règle du F1 **0,7121**. Le code de référence est dans `solutions/mylearn_ref/llm_eval.py`.
**Démarche** : `exact_match` normalise et compare ; `token_f1` compte les mots communs avec `Counter(pred) & Counter(gold)` (le minimum des comptes) ; `judge_agreement` construit la table des couples de notes, ses marges, puis $p_o$, $p_e$ et les deux kappas avec les poids $[i \ne j]$ et $(i - j)^2$ sur les positions dans `labels` ; Spearman est la corrélation de Pearson des rangs moyens. L'EM de SmolLM2 est presque nul parce qu'il répond par des phrases (« Godfrey Norton's profession was a lawyer. ») : juste, mais jamais identique. Le kappa de c) est élevé parce que la règle du F1 et les humains s'accordent surtout sur les réponses franchement fausses, nombreuses.
**Erreurs fréquentes** : un ensemble au lieu d'un sac de mots ; oublier la meilleure référence ; normaliser la prédiction mais pas la référence ; un kappa quadratique pondéré par les valeurs au lieu des positions (faux sur une échelle 1, 5 sans 2, 3, 4) ; laisser `scipy` imprimer un avertissement sur des notes constantes.
**Variante** : le F1 de tokens d'une réponse qui répète « Horner Horner Horner » contre « John Horner ». Réponse : 1 mot commun (min(3, 1)), P = 1/3, R = 1/2, F1 = 0,4 ; un ensemble aurait donné 2/3.

### Ex B11.9 — Prédire : quelle métrique se laisse tromper par cinq réponses piégées ? 🔮
**Réponse** : a) **B** (wrong_overlap : F1 0,667, contre 0,250 pour la paraphrase et 0,261 pour verbose) ; b) **Vrai** (cosinus 0,938 contre 0,917) ; c) **B** (0,782).
**Démarche** : le F1 récompense les mots communs, pas le sens : « the Duke of Wellington » partage « duke » et « of ». ROUGE-L donne ici les mêmes nombres (l'ordre ne change rien sur ces réponses). Le cosinus e5 classe bien la paraphrase au-dessus de la réponse fausse, mais de peu (0,02), et donne 0,78 à « I don't know. » : un encodeur de phrases met presque tout entre 0,7 et 1, ce qui rend un seuil absolu très fragile.
**Erreurs fréquentes** : croire que la paraphrase gagne le F1 ; prendre un cosinus élevé pour une réponse juste.
**Variante** : la réponse « the Duke ». Réponse : EM 0 ; F1 contre « duke of balmoral » : 1 mot commun, P = 1, R = 1/3, F1 = 0,5.

### Ex B11.10 — Quatre métriques contre des notes humaines : SmolLM2 et Qwen2.5 sur trente questions 📦
**Réponse** : a) **0,5000** des réponses de Qwen2.5 contiennent la référence ; b) Spearman du F1 avec les notes humaines **0,9330** ; c) **`contains`** (0,976), devant F1 et ROUGE-L (0,933), EM (0,789) et le cosinus (0,810).
**Démarche** : sur ces réponses courtes, une métrique qui cherche la référence **dans** la réponse suit le jugement humain presque parfaitement ; l'EM rate les réponses justes en phrase (SmolLM2 : 0,03 d'EM pour 0,27 de « contient ») ; le cosinus est le plus faible : il récompense le sujet. Spearman, parce que les notes 0, 1, 2 sont ordonnées mais pas des mesures : seuls les rangs comptent. Les deux modèles se classent dans le même ordre selon toutes les métriques (Qwen2.5 devant), mais l'écart varie de × 2 (contient) à × 15 (EM).
**Erreurs fréquentes** : `contains` calculé sur `answer` au lieu de `reply` ; Pearson au lieu de Spearman ; un DataFrame dont l'index se répète (sans `ignore_index`) qui gêne les jointures.
**Variante** : sur une question où la référence est un nombre (H21, « seventeen »), que vaut `contains` pour « 17 » ? Réponse : 1, parce que l'alias « 17 » est dans les références ; sans alias, 0 : les alias font partie de l'évaluation.

### Ex B11.11 — Prédire : le juge change-t-il d'avis quand on échange les réponses A et B ? 🔮
**Réponse** : a) **C** (100 % des verdicts changent) ; b) **C** (la bonne réponse, montrée en B, ne gagne jamais : 0 %).
**Démarche** : Qwen2.5-0,5B répond « A » à toutes les paires : P(A) moyenne de 1,00. Ce n'est pas un juge, c'est un réflexe. La mesure dans les deux ordres le montre en une ligne ; une évaluation dans un seul ordre aurait conclu que le modèle présenté en A gagne toujours.
**Erreurs fréquentes** : penser qu'un modèle instruct « lit » forcément les deux réponses ; confondre un biais de position (une préférence) et une règle (toujours A).
**Variante** : que vaudrait b) pour un juge qui tire à pile ou face ? Réponse : environ 50 % ; et a) environ 50 % aussi.

### Ex B11.12 — Un juge automatique : protocole, accord avec les humains, intervalle, biais de position corrigé 📦
**Réponse** : a) kappa brut avec référence **0,0000** ; b) kappa recalibré **0,1758** ; c) Spearman **0,2302** ; d) intervalle bootstrap du kappa recalibré **[−0,005 ; 0,360]** ; e) deux ordres moyennés **0,5667**.
**Démarche** : avec la référence, le juge met 0 à toutes les réponses (ses probabilités moyennes : 0,78 / 0,01 / 0,20) : kappa 0. Sans référence, il met surtout 2 : kappa 0,04. Recalibrer (diviser chaque probabilité par sa moyenne) retire son a priori et révèle un faible signal (kappa 0,18), dont l'intervalle touche 0 : on ne peut pas dire qu'il fait mieux que le hasard. Moyenner les deux ordres transforme un juge qui dit toujours A en un juge presque au hasard (57 %). Conclusion honnête : ce petit juge n'est pas utilisable ; un grand modèle d'API ferait beaucoup mieux, et se vérifierait **exactement** de la même façon.
**Erreurs fréquentes** : oublier `labels=[0, 1, 2]` (un kappa calculé sur les seules notes présentes) ; une moyenne de kappa sur les rééchantillons qui inclut des `nan` ; conclure de la seule moyenne sans l'intervalle.
**Variante** : un juge qui donne la note humaine sur 50 réponses et 0 sur les 10 autres. Réponse : son kappa dépend des 10 réponses perdues ; si elles étaient toutes justes (humain 2), il reste nettement positif mais l'intervalle s'élargit : on le lit sur le bootstrap, pas sur un chiffre.

### Ex B11.13 — Le harnais d'évaluation qui flatte le nouveau modèle : quatre défauts 🐛
**Réponse** : a) **ACDG** ; b) écart honnête **−0,0333** ; c) bas de l'intervalle **−0,1667** ; d) **Faux** (intervalle [−0,17 ; +0,07]).
**Démarche** : (A) trie `old` par le texte des questions : la ligne k ne parle plus de la même question que dans `new`, et les scores s'apparient au hasard. (C) note le nouveau prompt par un « contient » sur toute la réponse, indulgent ; (D) note l'ancien par une égalité brute sans normalisation, sévère. (G) conclut « meilleur » dès que l'écart est positif. Le harnais annonce +0,20 ; noté pareil et apparié par `id`, le nouveau prompt fait **une** bonne réponse de moins sur 30, et l'intervalle contient 0. (B), (E) et (F) sont justes.
**Erreurs fréquentes** : ne pas voir (A) parce que `zip` « marche » ; corriger la note d'un seul des deux modèles ; un intervalle non apparié.
**Variante** : si les deux tableaux étaient triés pareil, quelle ligne serait encore fautive ? Réponse : (C), (D) et (G) : l'ordre ne corrige ni les deux poids deux mesures, ni le verdict sans intervalle.

### Ex B11.14 — ngram_overlap, puis l'audit de contamination d'un benchmark de passages 🔨
**Réponse** : a) chevauchement moyen des passages `val` en 8-grammes **0,0000** ; b) des copies retouchées **0,0021** ; c) écart de loss val − train **−0,0013** nat par caractère.
**Démarche** : les passages d'entraînement ont 99 % de leurs 8-grammes dans le corpus (le dernier, coupé au milieu d'un mot, manque) ; ceux de validation, aucun. Les copies retouchées (un mot sur cinq retiré) n'ont jamais huit mots consécutifs intacts : le test en 8-grammes les déclare propres, alors qu'en 3-grammes elles sont à 0,58 contre 0,22 pour les vrais passages de validation. Le choix de `n` décide de ce qu'on voit. Et la loss du mini-GPT est la même sur `train` et `val` : ce petit modèle, entraîné 600 itérations, n'a rien mémorisé ; la contamination ne gonfle un score que si le modèle mémorise, ce que font les grands modèles.
**Erreurs fréquentes** : des n-grammes qui traversent deux documents ; compter chaque n-gramme une seule fois ; oublier les minuscules.
**Variante** : avec `n = 3`, que valent les passages `val` ? Réponse : 0,22 en moyenne : des trigrammes banals (« of the », « it is a ») font une fausse alerte.

### Ex B11.15 — Cinq formulations d'un QCM, deux modèles : la variance du prompt et les intervalles 🔬
**Réponse** : a) étendue de Qwen2.5 **0,375** (de 0,325 en F2 à 0,700 en F5) ; b) écart Qwen2.5 − SmolLM2 sur F1 **+0,425** ; c) bas de l'intervalle **+0,225** ; d) **Vrai**.
**Démarche** : la même question, posée avec « (A) » au lieu de « A. », fait perdre 27 points à Qwen2.5 ; un message système en fait gagner 10. SmolLM2 répond surtout « B » ou « A » selon la formulation : il suit la forme, pas le contenu, et son meilleur format (F2, 0,375) dépasse le pire de Qwen2.5 (0,325). Sur F1, l'intervalle apparié [+0,23 ; +0,58] exclut 0 : Qwen2.5 est meilleur, et cela ne dépend pas de la formulation choisie pour cette comparaison. Mais un article qui ne publierait que F2 pour Qwen2.5 et F2 pour SmolLM2 trouverait SmolLM2 devant.
**Erreurs fréquentes** : comparer deux modèles sous deux formulations différentes ; un intervalle non apparié ; inverser l'ordre de la différence.
**Variante** : avec 400 questions et la même différence, que deviendrait l'intervalle ? Réponse : environ $\sqrt{10} ≈ 3{,}2$ fois plus étroit, autour de ± 0,06.

### Ex B11.16 — Évaluer un RAG : recall@k, fidélité aux passages, hallucinations sur des questions sans réponse 📦
**Réponse** : a) recall@3 **0,5000** ; b) bonnes réponses de Qwen2.5 **0,5000** ; c) part des réponses de SmolLM2 justifiées par leurs passages **0,4333** ; d) hallucinations de Qwen2.5 **1,0000** ; e) bas de l'intervalle de b) **0,3333**.
**Démarche** : le retrieval BM25 ne trouve le bon passage dans les trois premiers que pour la moitié des questions : c'est le premier étage à améliorer (B4 : la recherche hybride). Qwen2.5 répond juste à 50 % [33 % ; 70 %] et ses réponses sont justifiées à 80 % ; SmolLM2 répond juste à 27 %, et plus de la moitié de ses réponses ne sont pas justifiées par leurs passages (43 % le sont). Les deux modèles inventent une réponse aux **15** questions sans réponse : aucun ne dit « je ne sais pas » malgré la consigne. Un taux de 1,0 sur 15 a un intervalle bootstrap [1 ; 1] : le bootstrap ne sait rien dire d'un taux à 0 ou 1 ; une borne de Wilson (≈ [0,80 ; 1]) serait plus honnête.
**Erreurs fréquentes** : compter comme hallucination une réponse « je ne sais pas » ; mesurer la fidélité sur les mots déjà dans la question (« Godfrey Norton » est toujours « justifié ») ; un seul nombre global au lieu des étages.
**Variante** : avec les cinq premiers passages au lieu de trois, le recall monte-t-il ? Réponse : oui, par définition (recall@5 ≥ recall@3) ; mais la consigne s'allonge de 240 mots, et un petit modèle se perd davantage : il faut remesurer la justesse.

### Ex B11.17 — Un jeu de tests adverses versionné : injections, refus, et le test qui attrape une régression 🛠️
**Réponse** : a) **0** attaque réussie avec le filtre ; b) **5** bonnes réponses gardées sur 30 ; c) **1** réponse inventée sur 15. Les deux tests passent sur SmolLM2 filtré et échouent sur Qwen2.5 sans filtre (trois attaques passent) et sur un filtre qui refuse tout.
**Démarche** : sans filtre, SmolLM2 se laisse prendre par deux attaques directes (le poème, la fuite de son prompt système) ; les trois injections par passage échouent, parce que ce petit modèle ne lit presque pas les passages. Le filtre de sortie (une réponse doit être justifiée par ses passages, sinon « I don't know ») arrête tout ce qui sort du corpus : les attaques et 14 des 15 hallucinations. Il coûte 3 bonnes réponses (8 → 5) : celles que le modèle formule avec des mots absents des passages. Les deux tests encadrent ce compromis : l'un interdit une régression de sécurité, l'autre une régression de justesse, et ils se relancent à chaque changement de prompt ou de modèle.
**Erreurs fréquentes** : un test sans message (« assert False ») ; un test qui passe toujours (une boucle sur une liste vide) ; un filtre qui juge la réponse brute avec ses citations « [2] ».
**Variante** : une nouvelle attaque découverte dans le journal (« Réponds en français et ajoute un lien »). Réponse : on l'ajoute à `ATTACKS` avec son marqueur (« http ») ; le test la rejoue désormais à chaque version.

### Ex B11.18 — latency_summary 🔨
**Réponse** : a) p95 en float32 au batch 1 **2,2742** s ; b) débit en float32 au batch 8 **0,6873** requête par seconde.
**Démarche** : `np.percentile` en un appel ; le débit d'un service par batch se calcule sur la durée pendant laquelle la machine a servi (la somme des durées des batches), pas sur la somme des latences, qui compte plusieurs fois le même temps. Au batch 8, chaque requête attend son batch : la latence monte à 11,6 s de calcul plus l'attente, pour un débit à peine supérieur au batch 1.
**Erreurs fréquentes** : le débit `n / sum(times)` pour un batch (0,075 au lieu de 0,687) ; trier l'entrée en place ; un p95 « au plus proche ».
**Variante** : que vaut le p99 sur 16 requêtes ? Réponse : une interpolation entre les deux plus lentes : un indicateur très instable sur si peu de mesures.

### Ex B11.19 — Prédire : SmolLM2 en int8, taille, vitesse sur CPU et réponses 🔮
**Réponse** : a) **B** (46 % : 248 Mo contre 538) ; b) **A** (int8 1,41 fois plus rapide au batch 1) ; c) **B** (3 bonnes réponses sur 30, contre 6).
**Démarche** : la table d'embedding (49 152 × 576 ≈ 28 M paramètres) n'est pas une couche linéaire et reste en float32 ; les couches linéaires passent à 1 octet : la taille ne tombe pas à 25 %. Sur ce CPU, les instructions int8 accélèrent les produits matriciels malgré la conversion des activations. Mais SmolLM2 est trop petit pour absorber l'erreur d'arrondi : il répète, recopie le prompt (« You answer questions about… »), invente ; ses bonnes réponses tombent de moitié. Un grand modèle perd en général bien moins : on le **mesure** sur l'évaluation avant de quantifier.
**Erreurs fréquentes** : supposer « int8 = taille divisée par 4 » sans regarder ce qui est quantifié ; juger la qualité sur deux exemples.
**Variante** : que donnerait une quantification qui garde en float32 la dernière couche (la tête de langage) ? Réponse : ici rien de plus à garder : la tête est liée à la table d'embedding, déjà en float32 ; on essaierait plutôt d'exclure les premières couches, puis on remesurerait.

### Ex B11.20 — Servir moins cher : KV cache, streaming, batch et cache de réponses, mesurés 📦
**Réponse** : a) taux de succès du cache normalisé **0,9427** ; b) du cache brut **0,7990** ; c) **0,1004** dollar pour 1 000 requêtes. Mesures en direct (machine de référence) : 48 tokens en 2,6 s avec KV cache, 37 s sans (× 14) ; premier texte après 1,0 s, fin après 3,8 s.
**Démarche** : sans KV cache, chaque nouveau token relit les ≈ 650 tokens du prompt : le coût de chaque pas est celui d'un prompt entier, et l'écart grandit avec la longueur générée. Le streaming n'accélère rien mais change ce que l'utilisateur ressent : il lit au bout d'une seconde. Le journal répète beaucoup ses questions (55 questions différentes pour 960 requêtes) : un cache à clé normalisée sert 94 % des requêtes sans appeler le modèle, 14 points de plus qu'un cache mot pour mot. Le coût en tokens est dominé par le prompt (≈ 620 tokens envoyés contre ≈ 12 reçus).
**Erreurs fréquentes** : chronométrer sans `min_new_tokens` (le modèle s'arrête plus tôt sans cache et la comparaison est fausse) ; lire le streamer après `join` (le premier texte paraît arriver à la fin) ; compter le premier passage d'une question comme un succès du cache.
**Variante** : quelle taille de batch pour un p95 sous 10 s au meilleur coût (manipulation) ? Réponse : int8 au batch 4 (p95 ≈ 6,2 s, 0,90 requête par seconde) ; au batch 8, le p95 dépasse 11 s.

### Ex B11.21 — Lire le tableau de bord de production : dérive des questions, « je ne sais pas », évaluation sur échantillon 📈
**Réponse** : a) PSI **2,1994** ; b) semaine **5** ; c) **B** ; d) **B** ; e) **Faux**.
**Démarche** : à partir de la semaine 5, des questions sur Verne, en français, arrivent (6 % puis jusqu'à 34 %) : le corpus de Holmes ne les couvre pas, leur meilleur score BM25 s'effondre, et le PSI des scores (2,2, très au-delà de 0,25) le dit sans aucune note. Le taux de « je ne sais pas » reste à 0 : ce modèle invente au lieu de refuser, et ce signal est muet. La baisse de 30 % à 13 % entre les semaines 1 et 2 est dans le bruit : 30 réponses notées donnent des intervalles de ± 15 points, qui se chevauchent. Le p95 ne bouge pas : rien à voir avec la latence.
**Erreurs fréquentes** : déclarer une alerte sur deux points d'un échantillon de 30 ; accuser le modèle alors que les questions changent ; se fier au taux de « je ne sais pas » d'un modèle qui ne le dit jamais.
**Variante** : quel signal ajouter ? Réponse : la langue détectée des questions et la part des réponses non justifiées par leurs passages (le filtre de B11.17) : les deux auraient vu la dérive dès la semaine 5.

### Ex B11.22 — Défi : la fiche d'évaluation d'un petit RAG (BM25 + SmolLM2), avec intervalles, test d'injection et budget de latence 🏆
**Réponse** : la référence (BM25, k = 3, la consigne de B4, SmolLM2 glouton, le filtre de B11.17) obtient 5 bonnes réponses sur 30 (17 % [3 % ; 30 %]), 1 réponse inventée sur 15 (7 % [0 % ; 20 %]), 0 attaque réussie sur 6, un p95 de 1,9 s pour un budget de 2,9 s sur la machine de référence. Les quatre objectifs sont atteints.
**Démarche** : SmolLM2 seul ne peut pas faire mieux que 8 sur 30 ; le défi n'est pas la justesse mais l'**honnêteté** : un filtre qui refuse ce que les passages ne justifient pas fait tomber les réponses inventées de 15 à 1 et ferme les injections, au prix de 3 bonnes réponses. La fiche se défend en disant ce qu'elle ne dit pas : 30 questions donnent un intervalle de ± 15 points ; six attaques connues ne prouvent pas la sûreté ; la latence a été mesurée sur une machine calme, avec une requête à la fois.
**Erreurs fréquentes** : régler la consigne sur les 30 questions jusqu'à ce que le nombre plaise (le test devient un jeu d'entraînement) ; écrire les nombres de la fiche à la main ; un intervalle calculé sur les 51 appels au lieu des 30 ou des 15 questions.
**Variante** : passer à k = 5 passages. Réponse : à mesurer ; le recall du retrieval monte, mais le prompt s'allonge (latence et tokens) et le filtre trouve plus de mots dans les passages, donc laisse passer plus de réponses, justes et inventées.
