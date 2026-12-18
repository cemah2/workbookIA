# B3 · Attention et Transformers : un mini-GPT from scratch — fiche de schémas

[🏠 Accueil](../../README.md) · [📘 Fiche](01_fiche.md) · **🖼️ Schémas** · [📝 Exercices](02_exercices.md) · [💡 Indices](04_indices.md) · [✅ Solutions](05_solutions.md)

> **Le chapitre en images.** 12 images, section par section : les 12 figures et animations de la [fiche](01_fiche.md), et 0 schémas en plus.
>
> À parcourir **après** la fiche, pour fixer les idées, puis pour réviser : devant chaque image, dis ce qu'elle montre avant de lire sa légende. Les figures repliées de la fiche (celles qui répondent à un exercice) restent dans la fiche.
>
> Un schéma ne donne jamais la réponse d'un exercice, d'un ✋ ni l'issue d'un 🔮 : ses nombres, quand il en a, sont ceux de la fiche, ou un exemple que la légende annonce comme choisi.

**Sections** : [203.1](#2031--des-rnn-à-lattention--goulot-de-lencodeur-décodeur-et-alignement-) · [203.2](#2032--attention-par-produit-scalaire--requêtes-clés-valeurs-mise-à-léchelle-softmax-) · [203.3](#2033--masques--causal-padding--auto-attention-et-attention-croisée-) · [203.4](#2034--attention-multi-têtes--projections-découpage-en-têtes-concaténation-) · [203.5](#2035--positions--encodage-sinusoïdal-positions-apprises-rope-) · [203.6](#2036--le-bloc-transformer--résiduel-layer-norm-pré-ou-post-mlp-gelu-) · [203.7](#2037--familles--encodeur-bert-décodeur-gpt-encodeur-décodeur-t5--objectifs-causal-et-masqué-) · [203.8](#2038--mini-gpt-from-scratch--données-entraînement-loss-perplexité-) · [203.9](#2039--génération--kv-cache-et-échantillonnage-température-top-k-top-p-) · [203.10](#20310--coût-et-passage-à-léchelle--complexité-quadratique-flashattention-lois-déchelle-vit-)

## 203.1 · Des RNN à l'attention : goulot de l'encodeur-décodeur et alignement ⏩

→ Dans la fiche : [203.1](01_fiche.md#2031--des-rnn-à-lattention--goulot-de-lencodeur-décodeur-et-alignement-)

![Une phrase française de 12 mots tassée dans un seul vecteur c de 8 cases, puis chaque mot anglais de la traduction qui tire un arc vers sa source ; les arcs se croisent où l'ordre s'inverse](figures/anim_goulot.gif)

*Regarde la taille de c, qui ne change jamais, puis les arcs qui se croisent sous « European Economic Area » : avec l'attention, chaque mot traduit va chercher sa source, même quand l'ordre s'inverse. — [version fixe](figures/anim_goulot.png) · [pas à pas](figures/anim_goulot_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 203.2 · Attention par produit scalaire : requêtes, clés, valeurs, mise à l'échelle, softmax ⏩

→ Dans la fiche : [203.2](01_fiche.md#2032--attention-par-produit-scalaire--requêtes-clés-valeurs-mise-à-léchelle-softmax-)

![La phrase « le chat que Marie a adopté dort » : chaque mot devient la requête, tire des arcs d'épaisseur égale à ses poids, et remplit sa ligne de la carte 7 × 7 ; « dort » regarde surtout « chat »](figures/anim_attention.gif)

*Suis la ligne orange de la carte : chaque mot distribue un poids total de 1 sur les mots qu'il voit, et « dort » en met 0,60 sur « chat ». — [version fixe](figures/anim_attention.png) · [pas à pas](figures/anim_attention_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

![Une requête face à quatre clés : scores divisés par √d_k, poids de la softmax, et sortie égale à la moyenne pondérée des valeurs](figures/qkv.png)

*À regarder : la barre du token 2 domine les poids, et la sortie (à droite) tombe près de sa valeur.*

## 203.3 · Masques : causal, padding ; auto-attention et attention croisée ⏩

→ Dans la fiche : [203.3](01_fiche.md#2033--masques--causal-padding--auto-attention-et-attention-croisée-)

![Masques booléens en grilles requêtes × clés : causal, padding, leur combinaison, et pour 2 requêtes face à 6 clés l'alignement en bas à droite contre celui de is_causal](figures/masques.png)

*À regarder : en bas à droite, avec 2 requêtes et 6 clés, seul l'alignement en bas à droite laisse la dernière requête voir toutes les clés.*

## 203.4 · Attention multi-têtes : projections, découpage en têtes, concaténation ⏩

→ Dans la fiche : [203.4](01_fiche.md#2034--attention-multi-têtes--projections-découpage-en-têtes-concaténation-)

![Le découpage en têtes : (N, T, d) devient (N, T, H, d_h) par un reshape, puis (N, H, T, d_h) par un échange d'axes ; merge_heads fait le chemin inverse](figures/tetes.png)

*À regarder : chaque couleur est un bloc de* $d_h$ *features ; après l'échange d'axes, une tête contient sa couleur pour **tous** les tokens.*

## 203.5 · Positions : encodage sinusoïdal, positions apprises, RoPE ⏩

→ Dans la fiche : [203.5](01_fiche.md#2035--positions--encodage-sinusoïdal-positions-apprises-rope-)

![À gauche, l'encodage sinusoïdal de 64 positions en dimension 64, rapide à gauche, lent à droite ; à droite, une paire de coordonnées tournée selon sa position](figures/positions.png)

*À regarder : à gauche, les rayures fines des premières colonnes distinguent deux positions voisines, les larges bandes des dernières deux positions lointaines.*

![Une requête q et une clé k tournées de m·θ et n·θ ; la paire glisse avec un écart de 3, leur angle et leur produit scalaire restent fixes ; un écart de 5 donne un autre score](figures/anim_rope.gif)

*Regarde le produit q · k pendant que la paire glisse : les deux flèches tournent, le nombre ne bouge pas tant que l'écart vaut 3. — [version fixe](figures/anim_rope.png) · [pas à pas](figures/anim_rope_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 203.6 · Le bloc Transformer : résiduel, layer norm (pré ou post), MLP GELU ⏩

→ Dans la fiche : [203.6](01_fiche.md#2036--le-bloc-transformer--résiduel-layer-norm-pré-ou-post-mlp-gelu-)

![Un bloc post-LN (layer norm après chaque addition résiduelle) à côté d'un bloc pré-LN (layer norm au début de chaque branche, chemin résiduel direct)](figures/bloc.png)

*À regarder : à droite (pré-LN), la flèche verticale de l'entrée à la sortie ne traverse aucune layer norm.*

## 203.7 · Familles : encodeur (BERT), décodeur (GPT), encodeur-décodeur (T5) ; objectifs causal et masqué ⏩

→ Dans la fiche : [203.7](01_fiche.md#2037--familles--encodeur-bert-décodeur-gpt-encodeur-décodeur-t5--objectifs-causal-et-masqué-)

![Trois schémas de qui lit qui : dans l'encodeur, chaque position lit toutes les autres et retrouve un token masqué ; dans le décodeur, chaque position ne lit que sa gauche et prédit le token suivant ; dans l'encodeur-décodeur, le décodeur lit aussi la sortie de l'encodeur](figures/familles.png)

*À regarder : le nombre de traits. Tout relié à gauche, un triangle au milieu ; à droite, la flèche verte est l'attention croisée. Phrases inventées.*

## 203.8 · Mini-GPT from scratch : données, entraînement, loss, perplexité ⏩

→ Dans la fiche : [203.8](01_fiche.md#2038--mini-gpt-from-scratch--données-entraînement-loss-perplexité-)

![Les paramètres en aires : dans GPT-2 small, les tables d'embedding pèsent près d'un tiers ; dans le mini-GPT, presque rien ; dans les deux, le MLP pèse deux fois l'attention](figures/params_gpt.png)

*À regarder : dans les deux modèles, le MLP pèse deux fois l'attention ; seule la table des tokens change d'échelle, énorme avec 50 257 tokens, minuscule avec 88 caractères.*

## 203.9 · Génération : KV cache et échantillonnage (température, top-k, top-p) ⏩

→ Dans la fiche : [203.9](01_fiche.md#2039--génération--kv-cache-et-échantillonnage-température-top-k-top-p-)

![Six tokens générés un à un : les caches K et V grandissent d'une ligne par pas, seule la dernière ligne du masque est calculée, et un compteur compare n et 1 + … + n](figures/anim_kv_cache.gif)

*Suis le compteur du bas : au sixième token, 6 clés et valeurs calculées avec le cache contre 21 sans ; et dans le masque, seule la dernière ligne s'allume à chaque pas. — [version fixe](figures/anim_kv_cache.png) · [pas à pas](figures/anim_kv_cache_pas.png) · à ton rythme dans le notebook (cellule 🎞️)*

## 203.10 · Coût et passage à l'échelle : complexité quadratique, FlashAttention, lois d'échelle, ViT ⏩

→ Dans la fiche : [203.10](01_fiche.md#20310--coût-et-passage-à-léchelle--complexité-quadratique-flashattention-lois-déchelle-vit-)

![À gauche, la mémoire de la matrice d'attention d'une couche croît comme T² ; à droite, la part de l'attention dans le calcul d'une couche franchit la moitié à T = 12 d](figures/cout.png)

*À regarder : à droite, chaque courbe franchit 50 % à* $T = 12d$ *; plus le modèle est large, plus tard l'attention domine.*

---

**Et maintenant ?** Les [📝 exercices](02_exercices.md), puis ta copie du notebook. ↩ Retour à la [📘 fiche](01_fiche.md).
