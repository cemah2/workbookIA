# Base SQLite du bonus B10 (`data/sql/workbook.sqlite`)

## Provenance

Construite sans réseau par `python tools/build_datasets.py sql` (la fonction `wb.sqldata.build`), à partir des fichiers déjà versionnés du dépôt et d'une simulation à graine fixe. Le contenu est déterministe : deux constructions donnent les mêmes lignes (`iterdump`) ; les octets du fichier peuvent différer d'une version de SQLite à l'autre. Taille : 1,8 Mo.

## Contenu

| Table | Lignes | Origine |
|---|---|---|
| `penguins` | 344 | `data/penguins.csv`, avec `penguin_id` (1 à 344) ; `NULL` là où une mesure manque |
| `california` | 4 000 | California Housing (`data/california_housing.csv`), districts tirés une fois avec la graine 0 ; `district_id` = la ligne du CSV |
| `lines` | 8 548 | les lignes non vides de Verne (*Le Tour du monde en quatre-vingts jours*, 37 chapitres) et des deux premières nouvelles de Holmes (*A Scandal in Bohemia*, *The Red-Headed League*), avec `book`, `chapter`, `line_no` |
| `customers` | 600 | boutique simulée : inscription de janvier 2025 à avril 2026, pays (`NULL` ≈ 4 %), canal, année de naissance (`NULL` ≈ 15 %) |
| `products` | 26 | une papeterie : nom, catégorie (`NULL` pour deux produits), prix |
| `orders` | 4 968 | une ligne par commande, de janvier 2025 à juin 2026 : statut `'paid'`, `'cancelled'` ou `'refunded'`, coupon (`NULL` ≈ 87 %) ; 111 commandes en double (même contenu, autre `order_id`) |
| `events` | 10 776 | visites, paniers et tickets du support ; appareil (`NULL` ≈ 6 %) ; 216 visites en double |

La boutique est simulée (graine 2026) : chaque client a un rythme d'achat ; un client qui va partir achète moins, visite moins et ouvre des tickets dans les 45 jours qui précèdent son départ. C'est ce que mesurent les features du chapitre (un modèle honnête à cinq features atteint une AUC de 0,77 environ).

## Licence

Penguins (CC0), California Housing (domaine public, recensement de 1990), Verne et Holmes (domaine public, Project Gutenberg) : voir leurs fiches. La boutique est inventée : aucune personne réelle.

## Usage prévu

Le bonus B10 (SQL et la donnée avant le modèle) : requêtes de lecture, jointures, fenêtres, features à une date, défi de churn. `wb.sqldata.connect()` ouvre une **copie en mémoire** : le fichier versionné ne change jamais.

## Limites et biais

Les comportements de la boutique sont simples (un rythme d'achat par client, un signal de départ net) : un modèle de churn y est plus facile qu'en vrai, et ses chiffres ne se transposent pas. Holmes est tronqué à deux nouvelles et California à 4 000 districts pour que le fichier reste sous 2 Mo.

## Chapitres

Bonus B10 (tout le notebook) ; utilisable pour le projet final.
