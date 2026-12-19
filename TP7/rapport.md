# TP7 Représentations contrastives

Nassim EL HADDAD

## Exercice 0

![Sortie de check_env.py](figures/ex0_check_env.png)

Sortie de `check_env.py` :

- python 3.10.21
- torch 2.14.1+cu130 | CUDA 13.0
- torchvision 0.29.2+cu132
- tensorboard 2.20.0
- GPU NVIDIA H100 NVL | 180.0 Go | bf16 : True
- CPU du job : 4

CIFAR-10, CUB-200 et les checkpoints de l'enseignant sont accessibles. Les poids ImageNet du ResNet-18 ont bien été téléchargés pour l'exercice 4.

## Exercice 1

### 1) Test de la perte NT-Xent

![Test NT-Xent](figures/ex1_ntxent.png)

| Cas | Valeur |
| --- | --- |
| Deux vues identiques | 1.5699 |
| Vues indépendantes | 6.3559 |
| Toutes égales | 6.2364 |
| log(2N-1) = log(511) | 6.2364 |

Quand les deux vues sont identiques, le positif est bien reconnu et la perte reste basse (1,57). Quand les vues sont indépendantes, le positif ne se démarque pas des négatifs et la perte reste haute (6,36). Si tous les embeddings sont identiques, le Softmax donne la même proba à tout le monde, donc la perte vaut $\log (511)\approx 6,236$.

### 2) Perte à la première itération

![Journal de ex1.sh](figures/ex1_log.png)

![Fichiers produits par ex1.sh](figures/ex1_ls.png)

Dans le journal de `ex1.sh`, la perte initiale vaut 6,900 pour N = 512. C'est proche de $\log (1023)=6,930$. Au début, l'encodeur ne sépare pas encore le positif des négatifs. L'écart vient du fait que les projections ne sont pas parfaitement indépendantes dès l'initialisation.

### 3) Matrice des logits pour N = 512

La matrice fait 1024 x 1024, car on concatène les deux vues. Pour chaque ancre, il y a 1022 négatifs. En fp32, ça fait environ 4 Mo. Le pic mémoire mesuré est de 2,64 Go, donc cette matrice n'est pas le vrai coût. La mémoire part surtout dans les activations du ResNet-18, le batch de 1024 vues en bf16 et les buffers cuDNN.

### 4) Courbes TensorBoard

![TensorBoard SimCLR e30](figures/ex1_tensorboard.png)

Sur 30 époques, la perte passe de 6,900 à 3,0804. Le k-NN monte :

- Époque 5 : 0,6206
- Époque 10 : 0,6786
- Époque 15 : 0,7081
- Époque 20 : 0,7409
- Époque 25 : 0,7687
- Époque 30 : 0,7804

Les deux courbes bougent encore à la fin. 30 époques ne suffisent pas pour SimCLR, d'où les checkpoints enseignant jusqu'à 500 époques.

Temps total : 10,7 minutes. Alignement 0,2962. Uniformité -3,7672.

### 5) Faux négatifs

CIFAR-10 a 10 classes assez équilibrées. Avec un batch de 512, chaque ancre a 1022 négatifs, dont environ 10 % de la même classe. InfoNCE peut donc éloigner des images qui se ressemblent. Ça reste gérable : il y a encore beaucoup de vrais négatifs, et les augmentations fortes aident quand même le réseau à apprendre.

### 6) Oubli du masque de la diagonale

Après normalisation L2, une image a une similarité de 1 avec elle-même. Si on ne masque pas la diagonale, le Softmax prend presque uniquement cette case. La perte tombe vers 0 sans rapprocher les deux vues. Le masque est donc obligatoire.

## Exercice 2

### 1) Tableau, 100 % des étiquettes, espace h

![Évaluations k-NN et sonde](figures/ex2_eval.png)

![Tableaux summarize.py](figures/ex2_summarize.png)

| Encodeur | k-NN | Sonde | Tête supervisée |
| --- | --- | --- | --- |
| Aléatoire | 0.3901 | 0.4264 |  |
| SimCLR e30 (moi) | 0.78 | 0.811 |  |
| teacher-ep10 | 0.6687 | 0.7315 |  |
| teacher-ep25 | 0.7034 | 0.7593 |  |
| teacher-ep50 | 0.7264 | 0.77 |  |
| teacher-ep100 | 0.714 | 0.7751 |  |
| teacher-ep200 | 0.7503 | 0.7957 |  |
| teacher-ep500 | 0.8753 | 0.8887 |  |
| supervisé e30 gelé | 0.9271 | 0.927 | 0.926 |

Pour le supervisé, la précision de sa propre tête, dans `results_sup.csv`, vaut 0.926.

### 2) Courbe des checkpoints enseignant

![Courbe teacher SimCLR et run e30](figures/ex2_teacher_curve.png)

Les checkpoints 10, 25, 50, 100, 200 et 500 viennent du même entraînement de 500 époques. Le learning rate fait un warmup puis une décroissance cosinus.

La précision monte vite au début, puis continue :

- Époque 50 : k-NN = 0,7264 ; sonde = 0,77
- Époque 100 : k-NN = 0,714 ; sonde = 0,7751
- Époque 500 : k-NN = 0,8753 ; sonde = 0,8887

À l'époque 100, le k-NN baisse un peu alors que la sonde continue de monter. C'est le même run, pas un nouvel entraînement.

Mon e30 est meilleur que le teacher e25 :

- Mon run (e30) : k-NN = 0,78 ; sonde = 0,811
- Teacher (e25) : k-NN = 0,7034 ; sonde = 0,7593

Mon scheduler est déjà fini à 30 époques. Le e25 est encore au début d'un run prévu pour 500 époques, avec un lr encore haut.

SimCLR a besoin d'un entraînement long. Le e500 est clairement meilleur que mon e30.

### 3) Sonde linéaire sur h et sur z

![Sonde h/z de mon encodeur e30](figures/ex2_e30_grep.png)

Pour mon encodeur e30, 100 % des étiquettes :

| Espace | k-NN | Sonde |
| --- | --- | --- |
| h | 0.78 | 0.811 |
| z | 0.7693 | 0.7612 |

La sonde est meilleure sur h que sur z (0,811 contre 0,7612). Comme dans l'article SimCLR, la tête g sert surtout à InfoNCE et peut jeter de l'info utile pour classer. On évalue donc plutôt h, avant la projection.

### 4) Budget égal entre SimCLR et le supervisé

On peut comparer le budget de trois façons :

- a) Même nombre d'époques : 30 contre 30.
- b) Même nombre d'images vues : SimCLR prend 2 vues par image, batch 512. Le supervisé prend 1 vue, batch 256. À époques égales, SimCLR fait passer plus de vues.
- c) Même temps GPU : SimCLR e30 a duré 10,7 min, le supervisé e30 3,9 min. SimCLR est environ 2,7 fois plus long.

À 30 époques, le supervisé reste meilleur : test_acc 0.926 contre sonde SimCLR 0.811. Il voit les étiquettes pendant tout l'entraînement, SimCLR n'en voit aucune.

### 5) Peu d'étiquettes

| Méthode | 10 % labels | 1 % labels |
| --- | --- | --- |
| teacher-ep500, sonde | 0.8733 | 0.807 |
| mon e30, sonde | 0.7744 | 0.689 |
| supervisé entraîné sur 10 % | test 0.6456 |  |

Avec 10 % des labels, la sonde sur le SimCLR enseignant (0.8733) bat le supervisé entraîné sur ces 10 % (0.6456). Avec 1 %, la sonde enseignant fait encore 0.807. Le pré-entraînement sans labels aide surtout quand on a beaucoup d'images et peu d'annotations.

### 6) Encodeur aléatoire

L'encodeur aléatoire fait 0.3901 en k-NN et 0.4264 en sonde, donc bien au-dessus du hasard (10 %). Un ResNet non entraîné n'est pas uniforme. Ses filtres sortent déjà des couleurs, des contours et des textures. Le voisinage reste un peu utile, même sans apprentissage.

## Exercice 3

### 1) Tableau des six runs, 10 époques, N = 256

![Ablations température et augmentations](figures/ex3_ablations.png)

| tag | k-NN | align | uniform | loss_final | epoch_s |
| --- | --- | --- | --- | --- | --- |
| abl-ref | 0.7019 | 0.3566 | -3.6965 | 2.6971 | 19.6 |
| abl-tau005 | 0.6763 | 0.3767 | -3.4433 | 0.713 | 18.4 |
| abl-tau05 | 0.6697 | 0.2796 | -3.2921 | 4.6796 | 23.8 |
| abl-tau1 | 0.6225 | 0.2391 | -2.7925 | 5.4327 | 23.2 |
| abl-nocolor | 0.459 | 0.1596 | -3.843 | 2.0166 | 12.0 |
| abl-nocrop | 0.4332 | 0.0202 | -3.9248 | 1.6042 | 19.2 |

La référence `abl-ref` a le meilleur k-NN (0.7019).

### 2) Effet de la température

Par rapport à tau = 0,2 (k-NN = 0,7019), les autres températures font moins bien. Avec tau = 0,05, le k-NN descend à 0,6763. Le Softmax devient trop pointu et donne trop de poids aux négatifs durs, parfois de la même classe. Avec tau = 0,5 et tau = 1,0, le k-NN descend à 0,6697 et 0,6225. Le Softmax devient trop plat et sépare moins bien le positif.

La perte finale ne se compare pas d'une température à l'autre, car on divise les logits par tau. Je regarde donc le k-NN, l'alignement et l'uniformité.

### 3) Effet des augmentations

Sans couleur, le k-NN tombe à 0,459. Le réseau peut alors rapprocher les deux vues juste avec la couleur dominante. ColorJitter et le passage en gris évitent ce raccourci.

Sans crop, le k-NN tombe à 0,4332. Les deux vues gardent presque le même cadrage, la tâche devient trop facile, et le réseau apprend moins l'invariance spatiale.

### 4) Conclusions à 10 époques et entraînement de 500 époques

Ces chiffres sont après 10 époques seulement. Ça donne une tendance, pas une conclusion pour 500 époques. Certains écarts pourraient se réduire ou s'inverser.

Pour vérifier, il faudrait relancer les 6 configs sur 500 époques, même graine. Un run de 10 époques prend 3 à 4 minutes, donc 2 h 30 à 3 h par config, environ 15 heures GPU pour les 6.

### 5) Batch et accumulation

![Batch et accumulation](figures/ex3bis_batch.png)

| tag | batch | accum | k-NN | peak_gb |
| --- | --- | --- | --- | --- |
| abl-b64 | 64 | 1 | 0.6974 | 0.82 |
| abl-b64-acc4 | 64 | 4 | 0.694 | 0.87 |
| abl-ref | 256 | 1 | 0.7019 | 1.42 |

`abl-b64` et `abl-b64-acc4` sont très proches (0,6974 contre 0,694). Avec l'accumulation, le batch effectif passe à 256 pour l'optimiseur, mais InfoNCE voit toujours le micro-batch de 64, donc 126 négatifs. Un vrai batch de 256 en a 510 et fait un peu mieux (0,7019).

L'accumulation ne remplace pas un grand batch pour InfoNCE. Elle baisse surtout la mémoire (0,82 à 0,87 Go contre 1,42 Go).

### 6) Durée d'une époque

`abl-nocolor` est plus rapide : 12 s par époque contre 19,6 s pour la référence. On enlève ColorJitter et le gris, donc moins de travail CPU.

`abl-nocrop` reste à 19,2 s, presque comme la référence. Le crop n'est pas le principal ralentissement.

Comme en séance 6, le GPU n'est pas le seul facteur. Le chargement et les augmentations CPU comptent, surtout la couleur.

## Exercice 4

### 1) Test des pertes

![Tests des pertes triplet et ArcFace](figures/ex4_loss_test.png)

| Test | Valeur | Détail |
| --- | --- | --- |
| triplet aléatoire | 0.3534 | ancres actives 1.0 |
| triplet classes séparées | 0.0 |  |
| ArcFace | 13.4201 | gradient fini True |

Avec des embeddings aléatoires, la triplet loss est positive et toutes les ancres comptent. Quand les classes sont parfaitement séparées, la distance au positif le plus loin est proche de 0, et celle du négatif le plus proche est proche de $\sqrt{2}$. Ça dépasse la marge 0,2, donc la perte vaut 0.

### 2) Tableau Recall@k sur le test, classes jamais vues

![Résultats CUB](figures/ex4_csv.png)

| méthode | R@1 | R@2 | R@4 | R@8 | R1_val | R1_train | best_epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| imagenet | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.8641 | 0.6098 |  |
| triplet | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8607 | 0.8048 | 10 |
| arcface | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8691 | 0.8771 | 5 |

ImageNet fait déjà 0,4784 en R@1. Le triplet n'améliore pas (0,4659). ArcFace gagne un peu (0,4954). L'écart avec ImageNet reste petit.

### 3) Courbes de validation, de perte et d'ancres actives

![TensorBoard CUB](figures/ex4_tensorboard.png)

Le meilleur modèle est pris sur le Recall@1 de validation :

- triplet : best_epoch = 10, R1_val = 0.8607
- arcface : best_epoch = 5, R1_val = 0.8691

Sur la capture TensorBoard, les courbes de validation sont repliées. `best_epoch` et `R1_val` viennent donc de `results_cub.csv`.

Pour le triplet, `active_frac` reste à 1,0 jusqu'à l'époque 8, puis baisse : 0,9735 à l'époque 10 et 0,7134 à l'époque 15. Au début, presque tous les triplets ratent la marge. Quand les classes d'entraînement se séparent, les négatifs deviennent plus faciles et moins d'ancres restent actives.

À l'époque 15, la perte ArcFace vaut 1,6144 et la triplet 0,1318. Les deux baissent, mais on ne peut pas les comparer directement : ce ne sont pas les mêmes objectifs.

### 4) Train, validation et test

| | imagenet | triplet | arcface |
| --- | --- | --- | --- |
| R1_train | 0.6098 | 0.8048 | 0.8771 |
| R1_val | 0.8641 | 0.8607 | 0.8691 |
| R@1 test | 0.4784 | 0.4659 | 0.4954 |

Pour Triplet et ArcFace, le Recall@1 est bien plus haut sur les classes d'entraînement que sur le test. Le modèle mémorise les espèces vues pendant le fine-tuning.

La validation porte sur les classes 81 à 100, jamais vues à l'entraînement, et reste autour de 0,86. Le test porte sur les classes 101 à 200, aussi jamais vues, mais les scores tombent autour de 0,47 à 0,50. Les deux mesurent la généralisation à de nouvelles espèces, avec des classes différentes.

La perte d'entraînement ne suffit pas pour choisir l'époque : elle continue de baisser alors que le Recall@1 de validation a déjà pu atteindre son max. On prend l'époque du meilleur `R1_val`, puis on évalue le test une seule fois.

### 5) Recouvrement CUB / ImageNet

ImageNet contient déjà des oiseaux, parfois proches de CUB. Ça touche surtout la baseline ImageNet, mais aussi Triplet et ArcFace, qui partent de ces poids.

Pour une comparaison plus propre, il faudrait un pré-entraînement sans oiseaux, ou au moins sans les espèces proches de CUB, puis réévaluer ImageNet, Triplet et ArcFace.

### 6) À la maison : seconde graine, marge, taux d'apprentissage

| run | R@1 test | R1_val | best_epoch |
| --- | --- | --- | --- |
| triplet seed 0 | 0.4659 | 0.8607 | 10 |
| triplet seed 1 | 0.4683 | 0.8708 | 5 |
| arcface seed 0 | 0.4954 | 0.8691 | 5 |
| arcface seed 1 | 0.4831 | 0.875 | 3 |
| arcface m = 0.5 | 0.4728 | 0.8607 | 3 |
| triplet lr 3e-5 | 0.4772 | 0.8624 | 10 |
| arcface lr 3e-5 | 0.5039 | 0.8758 | 15 |

Écart |R@1 triplet - R@1 ArcFace| :

- seed 0 : |0.4659 - 0.4954| = 0.0295
- seed 1 : |0.4683 - 0.4831| = 0.0148

Écart entre deux graines d'une même méthode :

- triplet : |0.4659 - 0.4683| = 0.0024
- ArcFace : |0.4954 - 0.4831| = 0.0123

Sur la seed 0, l'écart Triplet / ArcFace est plus grand que l'écart entre graines. Sur la seed 1, l'écart (0,0148) est proche de la variation d'ArcFace entre les deux graines (0,0123). ArcFace reste devant dans les deux cas, mais avec deux graines seulement, on ne peut pas dire qu'il bat vraiment le triplet.

Pour la marge ArcFace, je prends la validation :

- m = 0,3 : R1_val = 0,8691
- m = 0,5 : R1_val = 0,8607

Je garde m = 0,3. Le test est aussi meilleur (0,4954 contre 0,4728).

Avec un lr encodeur plus bas (3e-5 au lieu de 1e-4) :

- Triplet : R@1 = 0,4772, presque comme ImageNet (0,4784).
- ArcFace : R@1 = 0,5039, un peu mieux que le réglage de départ (0,4954).

Le triplet n'est donc pas seulement limité par le learning rate. ImageNet donne déjà une bonne base, l'entraînement est court (15 époques), la tête est une simple projection linéaire, et CUB est petit. Le recouvrement ImageNet / CUB peut aussi aider la baseline.

Pour aller plus loin : entraînement plus long, backbone plus fort, pré-entraînement sans oiseaux, et plus de graines.

## Exercice 5

![Journal de ex5.sh](figures/ex5_log.png)

Le job a sorti les projecteurs CIFAR pour `random`, `simclr-e30`, `teacher-ep500` et `sup-e30`.

Sur CUB, en Recall@1 :

- Triplet : 3 171 erreurs sur 5 924 requêtes.
- ArcFace : 2 997 erreurs sur 5 924 requêtes.

### 1) Projector CIFAR-10

![CIFAR aléatoire](figures/proj_cifar_random.png)

![CIFAR SimCLR e30](figures/proj_cifar_simclr_e30.png)

![CIFAR teacher-ep500](figures/proj_cifar_teacher500.png)

![CIFAR supervisé e30](figures/proj_cifar_sup.png)

Avec l'encodeur aléatoire, les classes sont mélangées, sans groupes visibles.

- Avec SimCLR e30, les premiers groupes apparaissent, mais les classes restent assez mélangées.
- Avec Teacher-ep500, les groupes sont plus nets, ce qui colle avec le k-NN de l'exercice 2.
- Pour le supervisé e30, les couleurs restent mélangées sur le t-SNE à l'itération 197. Les métriques parlent plus : k-NN 0,9271 et sonde 0,927.

Certaines classes restent dures à séparer : chat/chien, automobile/camion, oiseau/avion. Le projector montre ces confusions. Les métriques donnent le score global.

### 2) Projector CUB, triplet et ArcFace

![CUB triplet](figures/proj_cub_triplet.png)

![CUB ArcFace](figures/proj_cub_arcface.png)

Je regarde surtout les voisins, pas la taille des amas. Les deux méthodes rapprochent déjà des oiseaux de forme proche.

ArcFace fait un peu moins d'erreurs en Recall@1 (2 997 contre 3 171), comme son R@1 (0,4954 contre 0,4659). La taille des amas ne suffit pas pour juger, car t-SNE déforme les distances.

### 3) Grilles d'échecs

![Échecs triplet](failures_triplet.png)

![Échecs ArcFace](failures_arcface.png)

Cadre bleu : requête. Cadre vert : même espèce. Cadre rouge : autre espèce.

Je range les erreurs en cinq cas.

#### 1. Espèces très proches

Exemples :

- Sage Thrasher pris pour Rock Wren ou Cactus Wren.
- Rock Wren pris pour Winter Wren.
- Canada Warbler pris pour Kentucky Warbler.
- Caspian Tern pris pour Forster's Tern, Arctic Tern ou Common Tern.

Le plumage et la silhouette se ressemblent parfois beaucoup. Un ResNet-18 fine-tuné sur 15 époques a du mal à les séparer.

Pistes :

- Ajouter des hard negatives entre espèces proches.
- Entraîner plus longtemps.
- Recadrer plus autour de l'oiseau.

#### 2. Pose et cadrage

Sur les grilles, certaines requêtes montrent un oiseau en vol ou un cadrage très serré, alors que les voisins sont dans une pose plus classique.

Un oiseau en vol n'a pas la même silhouette qu'un oiseau posé. Le modèle s'appuie parfois trop sur la pose.

Pistes :

- Renforcer RandomResizedCrop.
- Tester plusieurs vues d'une même image à l'évaluation.

#### 3. Arrière-plan et occultation

Sur la grille ArcFace, un oiseau est presque caché par le feuillage, et ses cinq voisins sont tous faux.

Le modèle s'appuie parfois plus sur le fond que sur l'oiseau.

Pistes :

- Varier davantage les arrière-plans.
- Détecter l'oiseau pour recadrer.

#### 4. Différences entre mâles et femelles

Chez certains warblers, le plumage change selon le sexe ou la saison. Ça complique le regroupement d'une même espèce.

Pistes :

- Ajouter des exemples des différents plumages.
- Tester une marge moins stricte.

#### 5. Autres confusions

Quelques erreurs sont plus dures à expliquer :

- Triplet : American Redstart pris pour Green-tailed Towhee.
- ArcFace : Red-eyed Vireo pris pour Black-throated Sparrow.

Ça peut venir d'un voisinage local peu fiable, ou d'une représentation trop faible.

Pistes :

- Plus de données.
- Un backbone plus fort.
- Regarder le Recall@k pour voir si la bonne espèce arrive juste après.

### 4) Limites de t-SNE et UMAP

t-SNE et UMAP déforment les distances. Deux groupes loin sur le dessin ne sont pas forcément loin dans l'espace d'origine.

Le résultat dépend aussi de la perplexité, du nombre de voisins et du nombre d'itérations. Certains groupes peuvent être des artefacts.

Ces captures servent à explorer. Pour conclure, je m'appuie sur le k-NN, le Recall@k et les grilles d'échec.

## Rapport final

### 1) Tableaux comparatifs

Encodeurs CIFAR-10

| Encodeur | Fraction | k-NN | Sonde | Temps GPU |
| --- | --- | --- | --- | --- |
| aléatoire | 1.0 | 0.3901 | 0.4264 |  |
| aléatoire | 0.1 | 0.3227 | 0.3774 |  |
| aléatoire | 0.01 | 0.2489 | 0.2645 |  |
| SimCLR e30 | 1.0 | 0.78 | 0.811 | 10.7 min |
| SimCLR e30 | 0.1 | 0.7405 | 0.7744 | 10.7 min |
| SimCLR e30 | 0.01 | 0.6791 | 0.689 | 10.7 min |
| teacher-ep10 | 1.0 | 0.6687 | 0.7315 | enseignant |
| teacher-ep25 | 1.0 | 0.7034 | 0.7593 | enseignant |
| teacher-ep50 | 1.0 | 0.7264 | 0.77 | enseignant |
| teacher-ep100 | 1.0 | 0.714 | 0.7751 | enseignant |
| teacher-ep200 | 1.0 | 0.7503 | 0.7957 | enseignant |
| teacher-ep500 | 1.0 | 0.8753 | 0.8887 | enseignant |
| teacher-ep500 | 0.1 | 0.8576 | 0.8733 | enseignant |
| teacher-ep500 | 0.01 | 0.8088 | 0.807 | enseignant |
| supervisé e30 | 1.0 | 0.9271 | 0.927 | 3.9 min |
| supervisé 10 % | 0.1 | 0.6382 | 0.6526 | 0.7 min |

Tête supervisée e30 : test_acc = 0.926.  
Tête supervisée 10 % : test_acc = 0.6456.

Configurations CUB

| run | seed | R@1 | R@2 | R@4 | R@8 | R1_val |
| --- | --- | --- | --- | --- | --- | --- |
| imagenet | 0 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.8641 |
| triplet | 0 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8607 |
| arcface | 0 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8691 |
| triplet-s1 | 1 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.8708 |
| arcface-s1 | 1 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.875 |
| arcface-m05 | 0 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8607 |
| triplet-lr3e5 | 0 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.8624 |
| arcface-lr3e5 | 0 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8758 |

### 2) Analyse des courbes et des visualisations

Convergence de SimCLR. Après 30 époques, la perte vaut encore 3,0804 et le k-NN 0,7804. Les deux courbes montent encore. Le teacher à 500 époques fait 0,8753 / 0,8887. SimCLR a besoin d'un budget long.

Température et augmentations. À 10 époques, tau = 0,2 est le meilleur réglage testé. Sans couleur, le k-NN tombe à 0,459. Sans crop, à 0,4332. Les augmentations sont indispensables.

Triplets actifs. `active_frac` reste à 1,0 au début, puis descend à 0,7134 à l'époque 15. Les classes d'entraînement se séparent, donc moins de triplets ratent la marge. Ça ne suffit pas pour le test : le triplet reste à R@1 0,4659.

Organisation des espaces. Sur CIFAR, l'encodeur aléatoire mélange les classes. SimCLR et surtout le teacher forment des voisinages plus cohérents. Sur CUB, triplet et ArcFace regroupent déjà des oiseaux proches. ArcFace a un peu moins d'échecs Recall@1. Les erreurs restantes sont surtout des espèces très proches.

### 3) Recommandation pour l'entreprise

L'entreprise a un million d'images non annotées et 5 000 images annotées. Je ferais un pré-entraînement SimCLR sur le million, puis une sonde linéaire ou un fine-tune léger sur les 5 000 labels. C'est le cas où mes mesures sont les plus nettes : avec peu d'étiquettes, la sonde sur un encodeur SimCLR bat le supervisé entraîné seulement sur les labels dispo.

Pour un moteur de recherche de produits similaires, je prendrais ArcFace sur un backbone déjà pré-entraîné. Dans mes runs CUB, ArcFace est un peu meilleur que le triplet, et il reste devant quand on change de graine. Le coût serait quelques époques de fine-tuning GPU, ici 1 à 2 minutes par run sur CUB, puis un index de plus proches voisins, par exemple FAISS, sur les embeddings des produits.

### 4) Tableaux complets (summarize.py)

#### results_simclr.csv

| tag | epochs | batch | accum | tau | aug | seed | loss_init | loss_final | knn | align | uniform | epoch_s | total_min | peak_gb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e30 | 30 | 512 | 1 | 0.2 | full | 0 | 6.8997 | 3.0804 | 0.7804 | 0.2962 | -3.7672 | 16.3 | 10.7 | 2.64 |
| abl-ref | 10 | 256 | 1 | 0.2 | full | 0 | 6.217 | 2.6971 | 0.7019 | 0.3566 | -3.6965 | 19.6 | 3.2 | 1.42 |
| abl-tau005 | 10 | 256 | 1 | 0.05 | full | 0 | 8.1834 | 0.713 | 0.6763 | 0.3767 | -3.4433 | 18.4 | 3.7 | 1.42 |
| abl-tau05 | 10 | 256 | 1 | 0.5 | full | 0 | 6.1509 | 4.6796 | 0.6697 | 0.2796 | -3.2921 | 23.8 | 3.7 | 1.42 |
| abl-tau1 | 10 | 256 | 1 | 1.0 | full | 0 | 6.1792 | 5.4327 | 0.6225 | 0.2391 | -2.7925 | 23.2 | 3.6 | 1.42 |
| abl-nocolor | 10 | 256 | 1 | 0.2 | no-color | 0 | 5.505 | 2.0166 | 0.459 | 0.1596 | -3.843 | 12.0 | 1.9 | 1.42 |
| abl-nocrop | 10 | 256 | 1 | 0.2 | no-crop | 0 | 6.0211 | 1.6042 | 0.4332 | 0.0202 | -3.9248 | 19.2 | 3.2 | 1.42 |
| abl-b64 | 10 | 64 | 1 | 0.2 | full | 0 | 4.8386 | 1.4962 | 0.6974 | 0.3501 | -3.6699 | 24.3 | 3.9 | 0.82 |
| abl-b64-acc4 | 10 | 64 | 4 | 0.2 | full | 0 | 4.8386 | 1.5188 | 0.694 | 0.3523 | -3.6556 | 24.4 | 3.9 | 0.87 |

#### results_eval.csv

| tag | kind | ckpt_epoch | space | label_frac | knn | probe |
| --- | --- | --- | --- | --- | --- | --- |
| random | random | - | h | 1.0 | 0.3901 | 0.4264 |
| random | random | - | h | 0.1 | 0.3227 | 0.3774 |
| random | random | - | h | 0.01 | 0.2489 | 0.2645 |
| teacher-ep10 | simclr | 10 | h | 1.0 | 0.6687 | 0.7315 |
| teacher-ep25 | simclr | 25 | h | 1.0 | 0.7034 | 0.7593 |
| teacher-ep50 | simclr | 50 | h | 1.0 | 0.7264 | 0.77 |
| teacher-ep100 | simclr | 100 | h | 1.0 | 0.714 | 0.7751 |
| teacher-ep200 | simclr | 200 | h | 1.0 | 0.7503 | 0.7957 |
| teacher-ep500 | simclr | 500 | h | 1.0 | 0.8753 | 0.8887 |
| teacher-ep500 | simclr | 500 | h | 0.1 | 0.8576 | 0.8733 |
| teacher-ep500 | simclr | 500 | h | 0.01 | 0.8088 | 0.807 |
| teacher-ep500 | simclr | 500 | z | 0.1 | 0.8581 | 0.8638 |
| teacher-ep500 | simclr | 500 | z | 0.01 | 0.8109 | 0.7957 |
| sup-e30 | sup | 30 | h | 1.0 | 0.9271 | 0.927 |
| sup-e30-frac10 | sup | 30 | h | 0.1 | 0.6382 | 0.6526 |
| e30 | simclr | 30 | h | 1.0 | 0.78 | 0.811 |
| e30 | simclr | 30 | h | 0.1 | 0.7405 | 0.7744 |
| e30 | simclr | 30 | h | 0.01 | 0.6791 | 0.689 |
| e30 | simclr | 30 | z | 1.0 | 0.7693 | 0.7612 |
| e30 | simclr | 30 | z | 0.1 | 0.7367 | 0.7423 |
| e30 | simclr | 30 | z | 0.01 | 0.6876 | 0.6531 |

#### results_sup.csv

| tag | epochs | label_frac | seed | test_acc | total_min |
| --- | --- | --- | --- | --- | --- |
| e30 | 30 | 1.0 | 0 | 0.926 | 3.9 |
| e30-frac10 | 30 | 0.1 | 0 | 0.6456 | 0.7 |

#### results_cub.csv

| tag | loss | epochs | best_epoch | seed | margin | arc_s | arc_m | R1_val | R@1 | R@2 | R@4 | R@8 | R1_train_classes | total_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| imagenet | none | 0 | 0 | 0 | 0.2 | 30.0 | 0.3 | 0.8641 | 0.4784 | 0.6055 | 0.7326 | 0.8385 | 0.6098 | 0.3 |
| triplet | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8607 | 0.4659 | 0.5908 | 0.711 | 0.8194 | 0.8048 | 1.6 |
| arcface | arcface | 15 | 5 | 0 | 0.2 | 30.0 | 0.3 | 0.8691 | 0.4954 | 0.6193 | 0.7301 | 0.8309 | 0.8771 | 1.7 |
| triplet-s1 | triplet | 15 | 5 | 1 | 0.2 | 30.0 | 0.3 | 0.8708 | 0.4683 | 0.5955 | 0.7223 | 0.8133 | 0.7429 | 1.5 |
| arcface-s1 | arcface | 15 | 3 | 1 | 0.2 | 30.0 | 0.3 | 0.875 | 0.4831 | 0.6067 | 0.7232 | 0.8207 | 0.8046 | 1.6 |
| arcface-m05 | arcface | 15 | 3 | 0 | 0.2 | 30.0 | 0.5 | 0.8607 | 0.4728 | 0.6004 | 0.7215 | 0.8209 | 0.8029 | 1.6 |
| triplet-lr3e5 | triplet | 15 | 10 | 0 | 0.2 | 30.0 | 0.3 | 0.8624 | 0.4772 | 0.608 | 0.7338 | 0.8366 | 0.7436 | 1.6 |
| arcface-lr3e5 | arcface | 15 | 15 | 0 | 0.2 | 30.0 | 0.3 | 0.8758 | 0.5039 | 0.6364 | 0.7473 | 0.8418 | 0.8735 | 1.6 |
