# Sonde de rendu GitHub (V12)

Fichier de test, à pousser puis à lire rendu par GitHub :
`gh api -H "Accept: application/vnd.github.html+json" repos/cemah2/workbookia/contents/docs/audit_s80/rapports/V12/github_probe.md`.
Chaque ligne « attendu » doit sortir dans un `<math-renderer>` avec le contenu indiqué (les antislashs gardés).

1. Produit : $\hat{y} = w \cdot x + b$ et $\eta \cdot (y - \hat{y}) \cdot x$ ; attendu : `\cdot` intact.
2. Milliers : $3\ 800$ et $1\ 000\ 000$ ; attendu : `3\ 800` (espace de contrôle gardée).
3. KL : $\mathrm{KL}(p \parallel q)$, norme $\Vert\mathbf{w}\Vert_2$, ensemble $\lbrace 1, 2\rbrace$.
4. Indices : $\mathbf x_i$, $\hat y_i$ et $(\mathbf{X}^\top\boldsymbol{\Delta})_ {jk}$ sur la même ligne que $\mathbf k_j$.
5. Étoile : $Q^\ast(s, a)$ puis $w^\ast$ sur la même ligne.
6. Différentielle : $\int_0^1 f(x)\thinspace dx$ ; fonction : $\log p(x)$ et $\mathbb{E}[X]$.
7. Pourcentage : $4/5 = 80$ % ; dollars : 0,15 dollar le million.
8. Matrice en ligne (hypothèse : `&` la casse) : $\begin{pmatrix} 1 & 2 \cr 3 & 4 \end{pmatrix}$.
9. Vecteur colonne en ligne, sans `&` : $\begin{pmatrix} 1 \cr 2 \end{pmatrix}$.

10. Matrice seule sur sa ligne :

$$\mathbf{A} = \begin{pmatrix} 1 & 2 \cr 3 & 4 \end{pmatrix}$$

*Italique interrompue :* $p = 0$ *puis la suite en italique.*

| Tableau | Formule |
|---|---|
| valeur absolue | $\vert x\vert$ et $\mathrm{KL}(p \parallel q)$ |
