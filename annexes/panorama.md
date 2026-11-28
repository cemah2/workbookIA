# Panorama 2026 : où en est l'IA ?

*Annexe de la fiche du chapitre 1 (`chapitres/ch01_introduction/01_fiche.md`, section « Panorama 2026 »), qui n'en garde que la frise. Ce texte vieillira vite : il est daté de la session de génération (2026) et ses sources sont en bas de chaque encadré.*

![Frise de 2012 à 2026 : AlexNet, les GAN, le Transformer, l'année du livre, GPT-3, la diffusion et ChatGPT, les modèles de fondation](../chapitres/ch01_introduction/figures/frise_2012_2026.png)

En 2018, le deep learning, c'était surtout des réseaux convolutifs pour les images et des réseaux récurrents pour les séquences ; les générateurs, notamment les GAN (ch. 27), étaient un sujet de recherche en plein essor, encore loin des usages grand public d'aujourd'hui. Tout ce que le chapitre 1 enseigne reste vrai, mais le paysage a changé d'échelle.

## Les architectures et les modèles génératifs

> 🕰️ **Mise à jour (2026) — les architectures et les modèles génératifs** — **En 2018 :** réseaux convolutifs de type VGG pour les images (un réseau à 16 couches), réseaux récurrents pour les séquences, Keras ; les générateurs (les GAN, ch. 27), un sujet de recherche en plein essor. · **Aujourd'hui :**
> - l'architecture **Transformer** (2017, une architecture de réseau fondée sur un mécanisme d'« attention », bonus B3) s'est imposée partout ;
> - les **grands modèles de langage** (*large language models*, LLM) comme GPT, Claude, Gemini, Llama ou Mistral sont **pré-entraînés** à prédire le **token** (*jeton*) suivant (un morceau de texte : un mot, un bout de mot, une ponctuation) sur d'immenses quantités de texte (auto-supervisé), puis **alignés** sur des préférences humaines ; depuis 2024, des modèles « de raisonnement » sont en plus entraînés par **renforcement** sur des tâches dont la réponse se vérifie automatiquement (mathématiques, code), ch. 11 ; ChatGPT, lancé le 30 novembre 2022, les a fait connaître du grand public ;
> - les **modèles de diffusion** génèrent images, vidéos et sons (Stable Diffusion, 2022) ;
> - on appelle **modèles de fondation** (*foundation models*) ces modèles géants entraînés une fois sur des données très variées, puis réutilisés pour mille tâches : par simple **prompting** (en leur écrivant une consigne, le *prompt*), en leur donnant des documents à consulter (**RAG**, *retrieval-augmented generation*), ou par un **fine-tuning** (*réglage fin*) léger, qui réentraîne un peu le modèle sur une nouvelle tâche (par exemple avec la méthode **LoRA**) ;
> - selon l'AI Index 2026 de Stanford, l'industrie a produit plus de 90 % des modèles d'IA marquants de 2025.
>
> **Faut-il quand même l'apprendre ?** Oui : un LLM est un réseau de neurones profond, entraîné par une boucle « prédire, mesurer l'erreur, corriger » sur des échantillons, avec une loss et un learning rate, et on vérifie qu'il généralise. Le socle du chapitre 1 est exactement le sien ; les chapitres bonus B2 à B5 y mènent. · *Sources :* A. Vaswani et coll., « [Attention Is All You Need](https://arxiv.org/abs/1706.03762) », 2017 ; R. Bommasani et coll., « [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258) », 2021 ; OpenAI, « [Introducing ChatGPT](https://openai.com/index/chatgpt/) », 2022 ; R. Rombach et coll., « [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752) », CVPR 2022 ; [Stanford HAI, AI Index Report 2026](https://hai.stanford.edu/ai-index/2026-ai-index-report).

Où ranger ces systèmes sur la carte du chapitre 1 ? Un LLM est un **modèle génératif** (§1.5) construit par **deep learning** (§1.7), pré-entraîné de façon **auto-supervisée**, puis ajusté avec du supervisé et du **renforcement** ; un modèle de diffusion est lui aussi un générateur profond (1.Q11, 1.E4).

## Les familles d'apprentissage

> 🕰️ **Mise à jour (2026) — les familles d'apprentissage** — **En 2018 :** trois familles (supervisé, non supervisé, renforcement), et les générateurs rangés dans un entre-deux baptisé « semi-supervisé ». · **Aujourd'hui :**
> - la case majeure est l'**apprentissage auto-supervisé** (*self-supervised learning*) : les données fournissent elles-mêmes les réponses, en masquant un morceau de l'entrée (un mot, une zone d'image) ou en prédisant la suite d'un texte ; c'est ainsi que sont **pré-entraînés** (un premier entraînement, long et général) tous les grands modèles de langage ;
> - « semi-supervisé » désigne en général autre chose, et c'était déjà le cas en 2018 : apprendre avec **peu** d'exemples étiquetés et **beaucoup** d'exemples non étiquetés ;
> - le renforcement sert aussi à **aligner** les modèles de langage sur des préférences humaines (RLHF, *reinforcement learning from human feedback* : apprendre à partir de réponses notées par des humains ; puis des variantes plus simples comme DPO).
>
> **Faut-il quand même l'apprendre ?** Oui : les trois familles de 2018 restent la base ; ajoute simplement la case « auto-supervisé ». · *Sources :* Y. LeCun et I. Misra, « [Self-supervised learning: The dark matter of intelligence](https://ai.meta.com/blog/self-supervised-learning-the-dark-matter-of-intelligence/) », Meta AI, 2021 ; L. Ouyang et coll., « [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) », 2022 ; R. Rafailov et coll., « [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) », 2023.

## MNIST, le matériel, les bibliothèques

> 🕰️ **Mise à jour (2026) — MNIST aujourd'hui** — **En 2018 :** plus de 99 % d'accuracy sur MNIST, 9 905 chiffres sur 10 000 pour un petit réseau. · **Aujourd'hui :**
> - MNIST est considéré comme **résolu** : dès 2012, un ensemble de réseaux convolutifs y faisait 0,23 % d'erreur (99,77 %), proche des humains ;
> - les créateurs de Fashion-MNIST l'ont jugé trop facile et trop utilisé pour comparer des méthodes ; on compare aujourd'hui les modèles sur des **benchmarks** (*jeux de test de référence*) plus durs : Fashion-MNIST, CIFAR, ImageNet et au-delà ;
> - la page d'origine de MNIST n'est plus accessible de façon fiable : on le charge par des copies (torchvision, Hugging Face, ou `data/mnist.npz` dans le workbook).
>
> **Faut-il quand même l'apprendre ?** Oui : c'est le terrain d'apprentissage idéal (petit, rapide, visuel) ; mais un bon score sur MNIST ne prouve presque rien. · *Sources :* D. Cireşan, U. Meier, J. Schmidhuber, « [Multi-column Deep Neural Networks for Image Classification](https://arxiv.org/abs/1202.2745) », CVPR 2012 ; H. Xiao, K. Rasul, R. Vollgraf, « [Fashion-MNIST](https://arxiv.org/abs/1708.07747) », 2017, et [la section « Why we made Fashion-MNIST »](https://github.com/zalandoresearch/fashion-mnist) ; data card `data/cards/mnist.md`.

> 🕰️ **Mise à jour (2026) — le matériel** — **En 2018 :** le GPU accélère l'entraînement, et des puces dédiées au deep learning « commencent à apparaître ». · **Aujourd'hui :**
> - elles sont partout : GPU de centres de données, **TPU** de Google (dans le cloud), **NPU** (*Neural Processing Unit*) dans les ordinateurs portables et les téléphones, pour faire tourner des modèles localement ; Microsoft exige par exemple un NPU d'au moins 40 000 milliards d'opérations par seconde pour ses PC « Copilot+ » ;
> - côté workbook : Colab offre un GPU gratuit, mais **ni garanti ni illimité** ; tous les notebooks tournent donc aussi sur CPU en `FAST_MODE`, et les cellules qui gagnent vraiment à avoir un GPU sont marquées 🚀.
>
> **Faut-il quand même l'apprendre ?** Oui : comprendre pourquoi le deep learning a besoin d'accélérateurs aide à estimer coûts et temps de calcul (🧮, dès le ch. 16). · *Sources :* [FAQ de Google Colab](https://research.google.com/colaboratory/faq.html) ; [Google Cloud TPU](https://cloud.google.com/tpu) ; [Microsoft Learn, « NPU devices »](https://learn.microsoft.com/en-us/windows/ai/npu-devices/).

> 🕰️ **Mise à jour (2026) — les bibliothèques** — **En 2018 :** scikit-learn pour le ML classique, puis Keras (dans sa version de 2018, adossée à TensorFlow 1) pour le deep learning. · **Aujourd'hui :** scikit-learn reste la référence du ML classique ; en deep learning, le workbook utilise **PyTorch**, très répandu en recherche comme en entreprise. Keras existe toujours : Keras 3 est une réécriture **multi-backend** qui tourne au-dessus de JAX, TensorFlow ou PyTorch (et d'OpenVINO pour l'inférence) ; le code Keras de 2018 ne tourne plus tel quel. · **Faut-il quand même l'apprendre ?** scikit-learn, oui, dès le chapitre 1 en boîte noire ; Keras, pas besoin : les ch. 23 et 24 donnent les équivalents PyTorch. · *Sources :* [keras.io, « Introducing Keras 3.0 »](https://keras.io/keras_3/) ; BIBLE §4 et §21.

## La reconnaissance faciale, une application encadrée

En 2018, la reconnaissance des visages sur les réseaux sociaux se citait comme une application parmi d'autres. En Europe, c'est aujourd'hui l'un des usages les plus encadrés :

> 🕰️ **Mise à jour (2026) — la reconnaissance faciale encadrée** — **En 2018 :** une application comme une autre. · **Aujourd'hui :**
> - le RGPD range les **données biométriques** qui servent à identifier une personne parmi les données sensibles, dont le traitement est interdit sauf exceptions, comme un consentement explicite (article 9) ;
> - l'**AI Act** européen (règlement (UE) 2024/1689) interdit depuis le **2 février 2025** plusieurs pratiques (article 5) : constituer des bases de reconnaissance faciale en **moissonnant** sans cible des visages sur Internet ou dans des vidéos de surveillance ; reconnaître les **émotions** au travail ou à l'école (sauf raisons médicales ou de sécurité) ; déduire d'une donnée biométrique l'origine, les opinions, la religion ou l'orientation sexuelle ; et, sauf exceptions strictes, l'**identification biométrique à distance en temps réel** dans l'espace public par les forces de l'ordre ; en 2026, un règlement « omnibus » a repoussé au 2 décembre 2027 les obligations des systèmes à haut risque (dont l'identification biométrique à distance hors cas interdits), sans toucher à ces interdictions ;
> - la société Clearview AI, qui avait constitué une base de visages moissonnés sur le web, a été sanctionnée de 20 millions d'euros par la CNIL (2022) et de 30,5 millions par l'autorité néerlandaise de protection des données (2024).
>
> **Faut-il quand même l'apprendre ?** Oui : un professionnel du ML doit savoir si ce qu'on lui demande de construire est légal, pas seulement si c'est faisable (⚖️ 1.7). Le texte évolue : consulte toujours sa version consolidée. · *Sources :* [règlement (UE) 2024/1689 sur EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) ; [« EU Digital Omnibus on AI enters into force », National Law Review, 2026](https://natlawreview.com/article/eu-digital-omnibus-ai-enters-force) ; [RGPD, EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng) ; CNIL, « [Biométrie](https://www.cnil.fr/fr/biometrie) » ; [délibération CNIL SAN-2022-019 (Clearview AI), Légifrance](https://www.legifrance.gouv.fr/cnil/id/CNILTEXT000046444859) ; [Autoriteit Persoonsgegevens, 2024](https://www.autoriteitpersoonsgegevens.nl/en/current/dutch-dpa-imposes-a-fine-on-clearview-because-of-illegal-data-collection-for-facial-recognition).

## Pour suivre le panorama au-delà de 2026

- Stanford HAI, [*AI Index Report 2026*](https://hai.stanford.edu/ai-index/2026-ai-index-report) : l'état des lieux annuel de l'IA (modèles, coûts, usages, réglementation).
- Les chapitres bonus du workbook : B2 (tokens et embeddings), B3 (Transformers), B4 (LLM), B5 (diffusion), B6 (équité et IA responsable).
