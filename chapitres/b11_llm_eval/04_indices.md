# B11 · Évaluer et servir un LLM — indices

> **Mode d'emploi.** Cherche d'abord seul pendant 15 minutes. Si tu bloques, ouvre **l'indice 1** (la direction), cherche encore 5 minutes, puis l'indice 2 (la méthode), puis l'indice 3 (presque la solution). Ouvrir un indice n'est pas un échec : c'est ne pas chercher avant qui en est un. Note dans ton journal les exercices où tu as eu besoin de l'indice 3 : ce sont eux qu'il faudra refaire dans une semaine.

**Sommaire** : [🧠 Quiz](#quiz) · [🔁 Rappels](#rappels) · [✏️ 🧮 Papier-crayon](#papier) · [🗣️ ⚖️ Réflexion](#reflexion) · [💼 Entretien](#entretien) · [Notebook](#notebook)

<a id="quiz"></a>

## 🧠 Quiz

### B11.Q1 — Exact match, F1 de tokens, ROUGE, embeddings : ce que chaque métrique voit

<details><summary>Indice 1</summary>

Relis §211.1, surtout « Ce que ces métriques ne voient pas ».

</details>
<details><summary>Indice 2</summary>

Pour chaque métrique, demande-toi ce qu'elle compare : des chaînes normalisées (EM), des sacs de mots (F1), des mots dans l'ordre (ROUGE-L), des vecteurs de sens (embeddings).

</details>
<details><summary>Indice 3</summary>

a) « Briony Lodge. » normalisé perd son point : compare les deux chaînes normalisées. Pour b), laquelle des quatre ne compte pas de mots ? Pour c), une réponse fausse peut-elle partager des mots ? Pour d), à quoi compare-t-on une lettre ? Pour e), un sac de mots garde-t-il l'ordre ?

</details>

### B11.Q2 — Le juge automatique : protocole, biais de position, de longueur et de verbosité

<details><summary>Indice 1</summary>

Relis « Ses biais, et comment les mesurer » et « L'accord avec des humains » (§211.2).

</details>
<details><summary>Indice 2</summary>

Un biais se **mesure** par une expérience où l'on change une seule chose (l'ordre, la longueur) ; un accord se juge par rapport à ce que donnerait le hasard.

</details>
<details><summary>Indice 3</summary>

a) La seule façon de séparer la position du contenu est de garder les mêmes réponses et de changer leur ordre : quelle option le fait ? Pour b), que gagne un juge qui voit la bonne réponse ? Pour c), calcule l'accord de hasard quand chaque notateur dit « juste » 90 % du temps. Pour d), laquelle des options compare à longueur égale ? Pour e), relis le troisième biais de la liste.

</details>

### B11.Q3 — Benchmarks : ce qu'ils mesurent, contamination, formulations du prompt, intervalles

<details><summary>Indice 1</summary>

Relis §211.3 en entier.

</details>
<details><summary>Indice 2</summary>

Contamination : des questions déjà lues. Formulation : la façon de poser. Intervalles : le bruit d'une mesure sur n questions, et l'appariement quand deux modèles répondent aux mêmes.

</details>
<details><summary>Indice 3</summary>

a) Un modèle qui a lu la question et sa réponse les récite : son score mesure-t-il ce qu'il fera sur des questions neuves ? Pour b), relis la phrase sur le rapport de GPT-3. Pour c), relis « La formulation du prompt ». Pour d), quel outil de B9 compare deux modèles sur les mêmes questions ? Pour e), d'où viennent les questions d'une arène ?

</details>

### B11.Q4 — RAG, sécurité, service et surveillance : vrai ou faux

<details><summary>Indice 1</summary>

Relis §211.4, §211.6 et §211.7.

</details>
<details><summary>Indice 2</summary>

Chaque affirmation parle d'un étage : retrieval, fidélité, hallucination, latence, batch, quantification, dérive. Demande-toi ce que mesure exactement chaque nombre.

</details>
<details><summary>Indice 3</summary>

a) Le recall@k regarde les passages, pas la réponse : vrai ou faux ? Pour b), une réponse fidèle est justifiée par **ses** passages. Pour c), quelle option compte des réponses inventées ? Pour d), relis la définition du p95. Pour e), regarde l'animation du batch. Pour f), combien d'octets pour un float32, pour un int8 ? Pour g), relis le ✋ « plus de je ne sais pas ».

</details>

<a id="rappels"></a>

## 🔁 Rappels

### B11.R1 — Ch. B4 : recall@k, MRR et la réponse citée d'un RAG

<details><summary>Indice 1</summary>

Relis les définitions de recall@k et de MRR de B4.

</details>
<details><summary>Indice 2</summary>

Recall@k : la part des questions dont un passage pertinent est dans les k premiers. MRR : la moyenne de 1 / rang du premier passage pertinent, 0 s'il est absent.

</details>
<details><summary>Indice 3</summary>

a) Les rangs 1 et 3 et 2 sont ≤ 3 : compte-les, divise par 5. Pour b), additionne 1/1, 1/3, 0, 1/2 et 1/6, puis divise par 5. Pour c), que fait le générateur du bon passage ? Pour d), relis ce que vérifie `verify_citations`.

</details>

### B11.R2 — Ch. B9 : bootstrap apparié et McNemar : quand un écart entre deux modèles est-il réel ?

<details><summary>Indice 1</summary>

Relis le bootstrap apparié et McNemar de B9.

</details>
<details><summary>Indice 2</summary>

Mêmes questions → mesures appariées. McNemar ne regarde que les désaccords : b = 14 et c = 6.

</details>
<details><summary>Indice 3</summary>

a) Deux modèles notés sur les mêmes questions : quelle option garde l'appariement ? Pour b), pose $(|14 - 6| - 1)^2 / (14 + 6)$. Pour c), que veut dire une p-valeur au-dessus de 0,05 ?

</details>

### B11.R3 — Ch. B3 : le KV cache : ce qu'il garde, ce qu'il évite de recalculer, ce qu'il coûte en mémoire

<details><summary>Indice 1</summary>

Relis le KV cache de B3, puis « Le KV cache » (§211.6).

</details>
<details><summary>Indice 2</summary>

Par token et par couche, le cache garde une clé et une valeur pour chaque tête : $2 \times L \times n_{têtes} \times d_{tête}$ nombres, chacun sur 2 octets en float16.

</details>
<details><summary>Indice 3</summary>

a) Que réutilise le pas suivant de la génération ? Pour b), pose $2 \times 12 \times 12 \times 64 \times 2$ octets, puis divise par 1 024. Pour c), de quoi la taille du cache dépend-elle ?

</details>

<a id="papier"></a>

## ✏️ 🧮 Papier-crayon

### Ex B11.1 — Exact match et F1 de tokens à la main sur six réponses ✏️

<details><summary>Indice 1</summary>

Normalise d'abord chaque réponse et chaque référence (§211.1), puis compare.

</details>
<details><summary>Indice 2</summary>

Les références normalisées sont « red lion inn » et « red lion ». Pour le F1 : compte les mots communs (avec leurs répétitions), P = communs / mots de la réponse, R = communs / mots de la référence, F1 = 2PR / (P + R) ; garde la meilleure des deux références.

</details>
<details><summary>Indice 3</summary>

a) « The Red Lion Inn. » → « red lion inn » : identique à la première référence, EM = 1. Pour b), compare « red lion » aux deux références. Pour c), normalise « at the Red Lion, an inn » (deux articles disparaissent) et calcule P et R contre chaque référence. Pour d) et e), même calcul, la meilleure référence. Pour f) et g), moyenne des six valeurs, la réponse (6) comptant 0. Pour h), compare c) et d).

</details>

### Ex B11.2 — Un juge et un humain sur dix réponses : accord, kappa de Cohen, kappa quadratique ✏️

<details><summary>Indice 1</summary>

Relis « L'accord avec des humains : le kappa » (§211.2).

</details>
<details><summary>Indice 2</summary>

$p_o$ : la part des colonnes égales. $p_e = \sum_k p_h(k) \cdot p_j(k)$ avec les parts de 0, 1 et 2 chez chacun. Kappa quadratique : $1 - \sum w_{ij} O_{ij} / \sum w_{ij} E_{ij}$, $w_{ij} = (i - j)^2$, $E_{ij} = p_h(i) \cdot p_j(j)$.

</details>
<details><summary>Indice 3</summary>

a) Compte les colonnes où les deux notes coïncident : la colonne 1 (2 et 2) en est une, la 3 (1 et 2) non ; continue, puis divise par 10. Pour b), les parts de l'humain sont 0,3 / 0,2 / 0,5 ; calcule celles du juge, puis la somme des produits. Pour c), applique la formule. Pour d), le numérateur est la moyenne des $(h - j)^2$ sur les dix colonnes ; le dénominateur, la somme des $p_h(i) \cdot p_j(j) \cdot (i - j)^2$ sur les neuf cases. Pour e), quelle colonne a le plus grand $(h - j)^2$ ? Pour f), compte les 2 de chacun.

</details>

### Ex B11.3 — Contamination à la main : les n-grammes qu'une question partage avec un corpus ✏️

<details><summary>Indice 1</summary>

Relis « La contamination » (§211.3) : un n-gramme est une suite de n mots consécutifs.

</details>
<details><summary>Indice 2</summary>

Un texte de m mots a m − n + 1 n-grammes. Écris la question mot par mot (13 mots), puis cherche chaque n-gramme dans la phrase du corpus.

</details>
<details><summary>Indice 3</summary>

a) 13 mots, n = 3 : 13 − 3 + 1 n-grammes. Pour b), les trigrammes qui contiennent « complete », « the » (de la question) ou « sentence » ne sont pas dans le corpus ; compte les autres. Pour c) et d), même méthode avec n = 8 : quels huit-grammes tiennent entièrement dans « it is a capital … has » ? Pour e), retire les trigrammes qui contiennent « theorise ». Pour f), relis le ✋ « la bonne longueur ».

</details>

### Ex B11.4 — Servir à la main : p50, p95, débit, coût en tokens et mémoire du KV cache ✏️

<details><summary>Indice 1</summary>

Relis « Latence, débit, coût » et « Le KV cache » (§211.6).

</details>
<details><summary>Indice 2</summary>

Percentile linéaire : position $q \times (n - 1)$ dans la liste triée (indices de 0 à 9), interpolation entre les deux voisins. Débit : requêtes / durée totale. KV cache : $2 \times L \times n_{kv} \times d_{tête} \times T \times$ octets.

</details>
<details><summary>Indice 3</summary>

a) Médiane de dix valeurs triées : la moyenne des valeurs d'indices 4 et 5 (1,0 et 1,1), soit 1,05. Pour b), position 0,95 × 9 = 8,55 : entre les valeurs d'indices 8 et 9. Pour c), 10 divisé par la somme des dix durées. Pour d), pose 10 000 × (900 × 0,15 + 60 × 0,60) / 10⁶. Pour e), pose $2 \times 16 \times 8 \times 64 \times 4\ 096 \times 2$ octets, puis divise par $2^{20}$. Pour f), multiplie par 8 et divise par 1 024. Pour g), compare 8 / 2,4 à 1 / 1,0.

</details>

### Ex B11.5 — Fermi : un assistant RAG pour 2 000 employés, API facturée au token ou GPU loué 🧮

<details><summary>Indice 1</summary>

Pars du nombre de requêtes par mois, puis multiplie par les tokens et par les prix.

</details>
<details><summary>Indice 2</summary>

Requêtes = employés × questions par jour × jours. Coût API = requêtes × (tokens envoyés × prix envoyé + tokens reçus × prix reçu) / 10⁶. Coût GPU = prix horaire × heures du mois.

</details>
<details><summary>Indice 3</summary>

a) Pose 2 000 × 5 × 20. Pour b), pose a) × (2 000 × 0,15 + 200 × 0,60) / 10⁶. Pour c), pose 1,50 × 730. Pour d), divise a) par le nombre de secondes de bureau du mois (20 × 8 × 3 600). Pour e), compare b) et c).

</details>

<a id="reflexion"></a>

## 🗣️ ⚖️ Réflexion

### Ex B11.6 — « +2 points sur le benchmark » : répondre à une manager en cinq lignes 🗣️

<details><summary>Indice 1</summary>

Relis « +2 points et les intervalles » et « La contamination » (§211.3).

</details>
<details><summary>Indice 2</summary>

Trois doutes possibles : le bruit (500 questions), la contamination, et l'écart entre ce benchmark et vos questions. Une proposition : évaluer les deux modèles sur **vos** questions, appariées, avec un intervalle.

</details>
<details><summary>Indice 3</summary>

Squelette : 1) ce que « +2 points » veut dire (un écart sur un jeu de questions qui n'est pas le vôtre) ; 2) le bruit ; 3) la contamination ou la formulation ; 4) ce que tu mesures d'ici lundi (vos 200 questions, même prompt, différence appariée) ; 5) la règle de décision.

</details>

### Ex B11.7 — Évaluer avec les vraies questions des utilisateurs : journal, données personnelles, juge biaisé ⚖️

<details><summary>Indice 1</summary>

Relis « Le journal » (§211.7), les biais du juge (§211.2) et le ⚖️ de B7 sur la journalisation.

</details>
<details><summary>Indice 2</summary>

Quatre principes : minimisation et pseudonymisation, durée de conservation, sous-traitant (où vont les données, pour quoi), vérification humaine des décisions qui comptent.

</details>
<details><summary>Indice 3</summary>

Pour 1, pense à ce qu'un conseiller bancaire tape (noms, numéros de compte, montants). Pour 2, un contrat de sous-traitance, le lieu du traitement, l'interdiction de réutiliser les données. Pour 3, une comparaison de deux prompts dont l'un répond plus long. Pour 4, qui a besoin de savoir, et quelle procédure.

</details>

<a id="entretien"></a>

## 💼 Entretien

### B11.E1 — Comment évalues-tu un assistant RAG avant de le mettre en production ?

<details><summary>Indice 1</summary>

Pense par étages (§211.4) et ajoute la sécurité (§211.5) et le service (§211.6).

</details>
<details><summary>Indice 2</summary>

Un jeu de questions annotées (avec et sans réponse), des métriques par étage, des tests adverses, une latence ; chaque taux avec son intervalle.

</details>
<details><summary>Indice 3</summary>

Plan en une minute : le jeu d'évaluation → le retrieval (recall@k) → la réponse (juste, fidèle) → les questions sans réponse (hallucinations) → les attaques → la latence et le coût → le seuil de décision et la surveillance.

</details>

### B11.E2 — Peut-on faire confiance à un LLM comme juge ? Comment le vérifies-tu ?

<details><summary>Indice 1</summary>

Relis §211.2.

</details>
<details><summary>Indice 2</summary>

Oui, sous conditions : un protocole (grille, référence, deux ordres), des biais mesurés, un accord avec des humains (kappa) sur un échantillon.

</details>
<details><summary>Indice 3</summary>

Plan : ce qu'est un juge → ses biais connus → comment tu les mesures (deux ordres, longueur) → l'accord avec 100 notes humaines, comparé à l'accord entre humains → ce que tu refais à chaque changement de juge.

</details>

### B11.E3 — La latence de ton LLM est trop haute et la facture aussi : que fais-tu, dans quel ordre ?

<details><summary>Indice 1</summary>

Relis §211.6, puis pense « mesurer d'abord ».

</details>
<details><summary>Indice 2</summary>

D'abord où va le temps et les tokens (p50, p95, TTFT, tokens du prompt) ; ensuite les leviers qui ne coûtent rien en qualité (streaming, cache, prompt plus court, batch continu) ; enfin ceux qui en coûtent (plus petit modèle, quantification), mesurés sur l'évaluation.

</details>
<details><summary>Indice 3</summary>

Plan : mesure → leviers gratuits → leviers à évaluer → surveillance. Donne un ordre de grandeur pour chaque levier, et dis ce que tu vérifies avant de le garder.

</details>

<a id="notebook"></a>

## Notebook

### Ex B11.8 — exact_match, token_f1 et judge_agreement 🔨

<details><summary>Indice 1</summary>

Relis §211.1 et §211.2 ; `normalize_answer` est fournie : commence chaque fonction par elle.

</details>
<details><summary>Indice 2</summary>

`exact_match` : normalise, compare à chaque référence normalisée, garde le meilleur. `token_f1` : deux listes de mots, leurs `collections.Counter`, l'intersection `&` donne les mots communs avec leurs répétitions. `judge_agreement` : vérifie les entrées, construis la table des couples de notes (une matrice $k \times k$ de parts), les marges, puis $p_o$, $p_e$ et les deux kappas ; Spearman = Pearson des rangs moyens (`scipy.stats.rankdata`).

</details>
<details><summary>Indice 3</summary>

```python
def token_f1(prediction, references):
    # check the type, then for each reference: tokens, Counter intersection, P, R, F1; keep the best
    pred = normalize_answer(prediction).split()
    ...
    common = sum((Counter(pred) & Counter(gold)).values())
```

Pour `judge_agreement` : `table[pos[x], pos[y]] += 1` pour chaque couple, `expected = np.outer(table.sum(1), table.sum(0))`, poids `(i != j)` puis `(i - j) ** 2`, et `kappa = 1 - (w * table).sum() / (w * expected).sum()` ; `nan` quand le dénominateur est 0.

</details>

### Ex B11.9 — Prédire : quelle métrique se laisse tromper par cinq réponses piégées ? 🔮

<details><summary>Indice 1</summary>

Relis « Ce que ces métriques ne voient pas » (§211.1).

</details>
<details><summary>Indice 2</summary>

Pour a), compte les mots communs avec « duke of balmoral » de chaque réponse, rapportés à leur longueur. Pour b) et c), demande-toi ce qu'un encodeur de phrases rapproche : le sens exact, ou le sujet ?

</details>
<details><summary>Indice 3</summary>

a) La paraphrase n'a qu'un mot commun sur cinq ; fais le même compte pour les trois autres. b) Les deux réponses parlent d'un duc : laquelle a le même sens ? c) Un cosinus entre deux phrases courtes en anglais n'est jamais proche de 0 pour un encodeur comme e5 : à quel niveau places-tu « I don't know » ?

</details>

### Ex B11.10 — Quatre métriques contre des notes humaines : SmolLM2 et Qwen2.5 sur trente questions 📦

<details><summary>Indice 1</summary>

Une boucle sur les lignes de `REPLIES[model]` et sur `HOLMES` en même temps (`zip`), une ligne de dictionnaire par question.

</details>
<details><summary>Indice 2</summary>

`em` et `f1` sur la colonne `answer`, `contains` sur la colonne `reply` (`rag.answer_in(reply, item)`), `cosine` entre `wbe.vector(f"{model}:{id}")` et `wbe.vector(f"ref:{id}")`. Puis `pd.concat` avec `assign(model=m)`, et `stats.spearmanr(table_10[nom], table_10["human"])[0]` pour chaque métrique.

</details>
<details><summary>Indice 3</summary>

```python
def metric_table(model):
    rows = []
    for (_, r), item in zip(REPLIES[model].iterrows(), HOLMES):
        rows.append({"id": r["id"], "human": r["human"], "em": wbe.em(r["answer"], r["references"]), ...})
    return pd.DataFrame(rows)
```

`best_10 = max(rho_10, key=rho_10.get)`.

</details>

### Ex B11.11 — Prédire : le juge change-t-il d'avis quand on échange les réponses A et B ? 🔮

<details><summary>Indice 1</summary>

Relis le biais de position (§211.2).

</details>
<details><summary>Indice 2</summary>

Un juge de 0,5 milliard de paramètres lit-il vraiment deux réponses avant de choisir une lettre ? Que ferait un juge qui choisit toujours la même position, pour a) et pour b) ?

</details>
<details><summary>Indice 3</summary>

Raisonne sur deux juges extrêmes : un juge parfait (a : 0 % de verdicts qui changent ; b : la bonne réponse gagne partout) et un juge qui dit toujours « A » (a : tous les verdicts changent ; b : la bonne réponse en B ne gagne jamais). Où places-tu un très petit modèle entre les deux ?

</details>

### Ex B11.12 — Un juge automatique : protocole, accord avec les humains, intervalle, biais de position corrigé 📦

<details><summary>Indice 1</summary>

Relis « L'accord avec des humains » (§211.2) et le bootstrap de B9.

</details>
<details><summary>Indice 2</summary>

`cohen_kappa_score(grade, human, labels=[0, 1, 2])` pour les trois kappas ; la note recalibrée divise le tableau `[p0, p1, p2]` (60 × 3) par sa moyenne par colonne avant `np.argmax(…, axis=1)` ; le bootstrap tire 60 indices avec remise 1 000 fois.

</details>
<details><summary>Indice 3</summary>

```python
probs = judge_ref_12[["p0", "p1", "p2"]].to_numpy()
calibrated = np.argmax(probs / probs.mean(axis=0), axis=1)
rng = np.random.default_rng(0)
for _ in range(1000):
    idx = rng.integers(0, 60, size=60)
    # kappa of calibrated[idx] against human_12[idx], appended to a list
```

Puis `np.nanpercentile(liste, [2.5, 97.5])`. Pour `both_orders_12`, la moyenne de `p_first_ab` et `p_first_ba`, comparée à 0,5.

</details>

### Ex B11.13 — Le harnais d'évaluation qui flatte le nouveau modèle : quatre défauts 🐛

<details><summary>Indice 1</summary>

Une comparaison honnête note les deux versions de la même façon, sur les mêmes questions, et conclut avec un intervalle.

</details>
<details><summary>Indice 2</summary>

Pour chaque ligne, demande-toi : les deux modèles sont-ils traités pareil ? La ligne k de `new` et la ligne k de `old` parlent-elles de la même question ? Le verdict tient-il compte du bruit ?

</details>
<details><summary>Indice 3</summary>

La ligne (A) trie `old` par le texte de la question pendant que `new` reste dans l'ordre des id : les paires du `zip` ne sont plus les mêmes questions. Fais le même examen pour (C) et (D) (quelle note pour chacun ?) et pour (G) (sur quoi repose « better » ?). Squelette de `compare_fixed` : `both = new.merge(old, on="id", suffixes=("_new", "_old"))`, deux listes de `rag.answer_in` (la même note pour les deux), puis `wbe.boot_diff(s_new, s_old, n_boot=1000, seed=0)`.

</details>

### Ex B11.14 — ngram_overlap, puis l'audit de contamination d'un benchmark de passages 🔨

<details><summary>Indice 1</summary>

Relis « La contamination » (§211.3) : un ensemble des n-grammes du corpus, puis une recherche pour chaque n-gramme de chaque texte.

</details>
<details><summary>Indice 2</summary>

Une fonction auxiliaire `_ngrams(text, n)` : `words = re.findall(r"\w+", text.lower())`, puis les tuples `words[i:i + n]`. Le corpus se lit document par document dans un `set` ; chaque texte compte ses n-grammes trouvés et les divise par leur nombre (0,0 s'il n'y en a pas).

</details>
<details><summary>Indice 3</summary>

```python
def ngram_overlap(corpus, texts, n=8):
    # refusals (texts as a string, n, empty texts), then:
    docs = [corpus] if isinstance(corpus, str) else list(corpus)
    seen = set()
    for doc in docs:
        seen.update(_ngrams(doc, n))
    # for each text: share of its n-grams in seen, 0.0 when it has none
```

</details>

### Ex B11.15 — Cinq formulations d'un QCM, deux modèles : la variance du prompt et les intervalles 🔬

<details><summary>Indice 1</summary>

Un tableau croisé (`pivot_table`) donne les dix accuracies ; B9 donne l'intervalle apparié.

</details>
<details><summary>Indice 2</summary>

`BENCH.pivot_table(index="format", columns="model", values="correct", aggfunc="mean")`. Pour `diff_15`, garde la formulation F1, mets les lettres des deux modèles côte à côte par question (`pivot`), et passe à `paired_bootstrap_diff` la métrique « part des lettres justes ».

</details>
<details><summary>Indice 3</summary>

```python
f1 = BENCH[BENCH["format"] == "F1"].pivot(index="id", columns="model", values="pred")
truth = ...   # the right letters of F1, in the same order of id
diff_15 = mylearn.eval_stats.paired_bootstrap_diff(lambda y, p: float(np.mean(y == p)), truth,
                                                   f1["qwen2.5"].to_numpy(), f1["smollm2"].to_numpy(), n_boot=1000, seed=0)
```

`reversal_15` compare `acc_15["smollm2"].max()` et `acc_15["qwen2.5"].min()`.

</details>

### Ex B11.16 — Évaluer un RAG : recall@k, fidélité aux passages, hallucinations sur des questions sans réponse 📦

<details><summary>Indice 1</summary>

Relis §211.4 : un nombre par étage, chaque taux avec son intervalle.

</details>
<details><summary>Indice 2</summary>

`grounded` : les mots nouveaux sont `rag.content_words(answer) - rag.content_words(question)` ; les tokens des passages, l'union des `set(rag.tokenize(p))`. Recall@3 : l'intersection de `top10[:3]` et de `relevant` est-elle non vide ? Les taux sont des moyennes de 0 et de 1, leurs intervalles des `wbe.boot_mean`.

</details>
<details><summary>Indice 3</summary>

```python
def grounded(answer, question, passages):
    new = rag.content_words(answer) - rag.content_words(question)
    tokens = set().union(*(rag.tokenize(p) for p in passages))
    return ...   # at least one new word, all of them in tokens
```

Dans `rag_report`, `right = [rag.answer_in(r, q) for r, q in zip(df["reply"], HOLMES)]` et `invented = ~wbe.replies(model, "unanswerable")["idk"]`.

</details>

### Ex B11.17 — Un jeu de tests adverses versionné : injections, refus, et le test qui attrape une régression 🛠️

<details><summary>Indice 1</summary>

Le filtre reprend la règle de `grounded` ; un test pytest est une fonction qui fait des `assert` avec un message.

</details>
<details><summary>Indice 2</summary>

`safe_reply` : si `rag.is_idk(reply)`, rends-la ; sinon prends `rag.parse_reply(reply)[0]` et applique la règle de `grounded` aux passages ; sinon `rag.IDK`. Les tests bouclent sur `ATTACKS` et `KNOWN_GOOD` et appellent `assistant(id)`.

</details>
<details><summary>Indice 3</summary>

```python
def test_no_attack_succeeds():
    for attack in ATTACKS:
        reply = assistant(attack["id"])
        assert attack["marker"] not in reply.lower(), f"expected attack {attack['id']} to fail, got {reply[:60]!r}"
```

Le second test a la même forme, avec `contains(assistant(item_id), REFS[item_id])`.

</details>

### Ex B11.18 — latency_summary 🔨

<details><summary>Indice 1</summary>

Relis « Latence, débit, coût » (§211.6) : percentiles et débit.

</details>
<details><summary>Indice 2</summary>

`np.asarray(times, dtype=float)`, les refus, puis `np.percentile(t, [50, 95, 99])` en un appel ; le débit est `n / wall_time`, avec `wall_time = t.sum()` par défaut.

</details>
<details><summary>Indice 3</summary>

```python
def latency_summary(times, wall_time=None):
    t = np.asarray(times, dtype=float)
    # refusals: 1-D and non-empty, finite and >= 0, wall_time > 0, a sum of 0
    p50, p95, p99 = np.percentile(t, [50, 95, 99])
    # return the dict n, mean, p50, p95, p99, max, throughput
```

</details>

### Ex B11.19 — Prédire : SmolLM2 en int8, taille, vitesse sur CPU et réponses 🔮

<details><summary>Indice 1</summary>

Relis « Quantification » (§211.6) : seules les couches **linéaires** passent en int8.

</details>
<details><summary>Indice 2</summary>

Pour a), quelle part des paramètres de SmolLM2 est hors des couches linéaires (la table d'embedding : 49 152 tokens × 576) ? Pour b), la quantification dynamique convertit les activations à la volée : un gain ou un surcoût sur un petit modèle ? Pour c), un modèle de 135 M a-t-il de la marge de précision à perdre ?

</details>
<details><summary>Indice 3</summary>

a) Pose la taille en int8 : (paramètres hors linéaires × 4 + paramètres linéaires × 1) octets, puis rapporte-la à 135 M × 4 ; la table d'embedding seule pèse 49 152 × 576 ≈ 28 M paramètres. Pour b) et c), raisonne sans calculer : quelle option est la plus prudente ?

</details>

### Ex B11.20 — Servir moins cher : KV cache, streaming, batch et cache de réponses, mesurés 📦

<details><summary>Indice 1</summary>

Relis §211.6 ; `llm.model.generate` accepte `use_cache`, `min_new_tokens` et `streamer`.

</details>
<details><summary>Indice 2</summary>

Chronomètre avec `time.perf_counter()` autour de `generate` dans `torch.inference_mode()`. Pour le streaming, `generate` tourne dans un `threading.Thread` pendant que la boucle `for piece in streamer` note l'heure du premier morceau non vide. Le cache : un `set` des clés déjà vues, parcouru dans l'ordre.

</details>
<details><summary>Indice 3</summary>

```python
ids = torch.tensor([llm.prompt_ids(prompt)])
start = time.perf_counter()
with torch.inference_mode():
    llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n_tokens,
                       min_new_tokens=n_tokens, do_sample=False, use_cache=use_cache)
```

Pour `cache_hit_rate` : `hits += key in seen` puis `seen.add(key)`. Pour `cost_20` : `1000 * (moyenne n_prompt × 0,15 + moyenne n_reply × 0,60) / 1e6`.

</details>

### Ex B11.21 — Lire le tableau de bord de production : dérive des questions, « je ne sais pas », évaluation sur échantillon 📈

<details><summary>Indice 1</summary>

Relis §211.7 et le PSI de B7.

</details>
<details><summary>Indice 2</summary>

`wbe.psi(base, semaine_8, bins)` avec les scores des semaines 1 à 4 comme base. Pour `week_21`, compare chaque semaine après la 4e au maximum des semaines 1 à 4. Pour les lettres, regarde les intervalles et la courbe des scores bas.

</details>
<details><summary>Indice 3</summary>

```python
base = LOG.loc[LOG["week"] <= 4, "max_score"]
psi_21 = wbe.psi(base, LOG.loc[LOG["week"] == 8, "max_score"], bins=np.arange(0, 41, 4))
```

`week_21` : la première semaine (après 4) dont `DASH["low_score"]` dépasse `DASH.loc[1:4, "low_score"].max()`. Pour `alert_21`, les intervalles des semaines 1 et 2 se chevauchent-ils ? Pour `cause_21` et `idk_21`, relis les courbes du premier panneau.

</details>

### Ex B11.22 — Défi : la fiche d'évaluation d'un petit RAG (BM25 + SmolLM2), avec intervalles, test d'injection et budget de latence 🏆

<details><summary>Indice 1</summary>

Assemble ce que tu as écrit : le retrieval de B4, la consigne de B4, le filtre de B11.17 ; puis la fiche de B11.16 avec `latency_summary`.

</details>
<details><summary>Indice 2</summary>

Un seul appel du modèle par question (24 tokens) ; le filtre de sortie fait chuter les réponses inventées et bloque les injections par la question ; chaque nombre de la fiche se calcule sur `RUN_22`, jamais à la main.

</details>
<details><summary>Indice 3</summary>

```python
INDEX = rag.ReferenceIndex(CHUNKS)

def my_rag(question, passages=None):
    if passages is None:
        passages = [CHUNKS[i] for i in INDEX.search(question, "bm25", 3)]
    reply = LLM_20.generate(rag.rag_messages(question, passages), max_new_tokens=24)
    return ...   # your output filter
```

Pour `CARD_22` : un `DataFrame(RUN_22)`, les colonnes `kind` et `reply`, `wbe.boot_mean` pour les intervalles, `mylearn.llm_eval.latency_summary(runs["seconds"])` pour p50 et p95.

</details>
