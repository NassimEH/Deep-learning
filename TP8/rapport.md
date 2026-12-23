# TP8 Recommandation de films

Nassim EL HADDAD

## Exercice 0

![Journal de ex0.sh](figures/ex0_log.png)

```
python       3.10.21
torch        2.14.1+cu130 | CUDA 13.0
numpy        2.2.6
faiss        1.14.3 | GPU : False
tensorboard  2.20.0
GPU          NVIDIA L4 | 23.7 Go
CPU du job   4 | OMP_NUM_THREADS = 4
ratings.dat  OK (/mnt/hdd/homes/jromero/tp8/ml-1m/ratings.dat)
movies.dat   OK (/mnt/hdd/homes/jromero/tp8/ml-1m/movies.dat)
users.dat    OK (/mnt/hdd/homes/jromero/tp8/ml-1m/users.dat)
FAISS : top-10 identique à torch.topk pour 1.000 des requêtes (43.3 ms pour 1 000 requêtes)
```

L'environnement est correct : PyTorch 2.14.1, FAISS 1.14.3, NumPy 2.2.6, GPU L4 de 23,7 Go. Les trois fichiers MovieLens sont accessibles.

Sur 1 000 requêtes, FAISS et PyTorch donnent le même top-10, en 43,3 ms.

## Exercice 1

![Journal de ex1.sh](figures/ex1_log.png)

### 1) Statistiques, toutes les notes

Avec toutes les notes, en leave-last-out :

- 6 040 utilisateurs, 3 706 films, 1 000 209 interactions, densité 0.0447
- interactions par utilisateur : min 20, médiane 96, max 2 314
- les 20 % de films les plus vus captent 0.652 des interactions

La matrice est très creuse. La moitié des utilisateurs a au plus 96 notes. Les 20 % de films les plus vus prennent déjà 65,2 % des interactions.

### 2) Dates identiques

- interactions consécutives d'un même utilisateur à la même seconde : 0.532
- utilisateurs dont les deux derniers films ont la même date : 0.421

- plusieurs films d'une même session ont souvent la même date, donc l'ordre réel n'est pas connu
- le tri par identifiant de film donne un ordre stable, même s'il ne suit pas le visionnage
- SASRec apprend quand même cet ordre

### 3) Seuil de note ≥ 4

En gardant seulement les notes ≥ 4 :

- 6 038 utilisateurs, 3 533 films, 575 281 interactions, densité 0.0270
- interactions par utilisateur : min 1, médiane 58, max 1 435
- les 20 % de films les plus vus captent 0.728 des interactions

Le seuil retire beaucoup de notes, et les films les plus vus pèsent encore plus. Le protocole principal garde toutes les notes. Le seuil ≥ 4 reste une variante.

### Coupure globale

- T_val = 975768738, T_test = 978133376
- validation : 523 utilisateurs
- test : 1 180 utilisateurs
- utilisateurs de test sans interaction d'entraînement : 171

Beaucoup moins d'utilisateurs sont évalués qu'en leave-last-out. 171 utilisateurs de test n'ont aucun historique d'entraînement. Cette coupure est plus dure.

## Exercice 2

![Journal de ex2.sh](figures/ex2_log.png)

```
pop  R@10 0.0353  NDCG@10 0.0173  R@20 0.0636  NDCG@20 0.0244  HR@10_s100 0.4363
     avg_pop 0.4163  coverage 0.0534  pct_popular 1.0
     dGAP_N 2.8355  dGAP_D 1.6637  dGAP_B 1.0338  R@20_tail 0.0
pop-nofilter       R@10 0.0164  NDCG@10 0.0085  R@20 0.0363  NDCG@20 0.0135
const              R@10 0.0     NDCG@10 0.0     R@20 0.0     NDCG@20 0.0
const-optimistic   R@10 1.0     NDCG@10 1.0     R@20 1.0     NDCG@20 1.0
```

### 1) Popularité sur tout le catalogue

| modèle | R@10 | NDCG@10 | R@20 | NDCG@20 |
| --- | --- | --- | --- | --- |
| popularité | 0.0353 | 0.0173 | 0.0636 | 0.0244 |

Sur tout le catalogue, la popularité reste faible. La cible n'est dans le top-10 que pour 3,5 % des utilisateurs.

### 2) 100 négatifs échantillonnés

HR@10_s100 = 0.4363.

- hit rate 0,4363, contre un Recall@10 de 0,0353 sur tout le catalogue
- les négatifs tirés au hasard sont souvent peu vus, donc la cible passe trop facilement
- ce chiffre est trop optimiste

### 3) Sans retirer les films déjà vus

Sans filtre, le Recall@10 tombe de 0,0353 à 0,0164. Les films déjà notés prennent des places dans le top-k, et la cible descend. Il faut donc retirer l'historique avant le classement.

### 4) Modèle constant et ex aequo

- const, ex aequo comptés contre le modèle : R@10 0.0, NDCG@10 0.0, R@20 0.0, NDCG@20 0.0
- const-optimistic : R@10 1.0, NDCG@10 1.0, R@20 1.0, NDCG@20 1.0

- le modèle donne le même score à tous les films
- en pessimiste, tout vaut 0 ; en optimiste, tout vaut 1
- on garde le mode pessimiste, sinon les égalités peuvent faire paraître bon un modèle qui sépare mal les films
- un modèle réel produit beaucoup d’ex aequo s’il donne le même score à de nombreux films, par exemple s’il est presque constant

### 5) Popularité des recommandations

Pour la popularité : avg_pop 0.4163, coverage 0.0534, pct_popular 1.0, dGAP_N 2.8355, dGAP_D 1.6637, dGAP_B 1.0338, R@20_tail 0.0.

- couverture 0,0534
- tous les films recommandés sont dans les 20 % les plus vus
- la longue traîne n'apparaît jamais dans le top-20
- ΔGAP positifs pour les trois groupes, surtout pour les utilisateurs niche

## Exercice 3

### 1) Test de la perte

![Test de softmax_in_batch](figures/ex3_loss_test.png)

| Cas | Valeur |
| --- | --- |
| utilisateur = film | 0.04915113002061844 |
| vecteurs indépendants | 6.931485176086426 |
| tous égaux | 6.238326072692871 |
| log(B) = log(512) | 6.238324625039508 |
| un film deux fois | 0.0 |
| logQ uniforme | 0.049151137471199036 |

- utilisateur = film : perte basse, 0.049
- vecteurs indépendants : 6.931, au-dessus de log(B)
- tous égaux : environ 6.238, égal à log(B)
- film en double : 0, la copie est masquée
- logQ uniforme : la perte ne change pas

### 2) Quatre runs Two-Tower

![Journal de ex3.sh](figures/ex3_log.png)

![results_tt.csv](figures/ex3_results_tt.png)

ex3 a été relancé, donc le CSV contient plusieurs lignes par tag. Les scores sont les mêmes. Le tableau garde une ligne par modèle.

| tag | R@10 | NDCG@10 | HR@10_s100 | avg_pop | coverage | dGAP_N | dGAP_D | dGAP_B | best_epoch | train_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pop | 0.0353 | 0.0173 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | — | 0.6 s |
| sm | 0.0434 | 0.0204 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 5 | 0.50 |
| sm-logq | 0.0790 | 0.0394 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 16 | 0.51 |
| sm-logq-feat | 0.0823 | 0.0409 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 20 | 0.66 |
| sm-logq-t05 | 0.0775 | 0.0375 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 18 | 0.41 |

Les quatre Two-Tower battent la popularité. Le meilleur est sm-logq-feat, avec un NDCG@10 de 0,0409. logQ aide beaucoup, les features un peu. Avec τ = 0,05, le score reste un peu sous sm-logq.

![TensorBoard des quatre runs Two-Tower](figures/ex3_tensorboard.png)

sm plafonne dès l'époque 5, puis redescend. Les runs avec logQ montent plus longtemps. sm-logq-feat est encore à son meilleur point à l'époque 20, donc 20 époques restent un peu justes pour ce run.

### 3) Correction logQ

| tag | R@10 | NDCG@10 | avg_pop | coverage | R@20_tail |
| --- | --- | --- | --- | --- | --- |
| sm | 0.0434 | 0.0204 | 0.0493 | 0.9957 | 0.1050 |
| sm-logq | 0.0790 | 0.0394 | 0.1948 | 0.5626 | 0.0533 |

- NDCG@10 : 0,0204 sans logQ, 0,0394 avec logQ
- sans correction, les films populaires reviennent trop souvent comme négatifs, et le modèle les évite
- sm a alors des listes très peu populaires, une couverture presque totale, et un NDCG à peine au-dessus de la baseline
- avec logQ, la couverture baisse, et la longue traîne est moins bien retrouvée

### 4) Features et longue traîne

| tag | R@10 | NDCG@10 | R@20_tail |
| --- | --- | --- | --- |
| sm-logq | 0.0790 | 0.0394 | 0.0533 |
| sm-logq-feat | 0.0823 | 0.0409 | 0.0570 |

Les genres et l'année font un peu monter le NDCG@10, de 0,0394 à 0,0409. Le rappel sur la longue traîne passe de 0,0533 à 0,0570. Le gain est petit, surtout pour les films peu vus.

### 5) FAISS

![Journal de ex3b.sh](figures/ex3b_log.png)

- 3 706 films, dimension 64, 6 040 requêtes
- films déjà vus au maximum : 2 313
- k demandé à FAISS : 2 323
- listes identiques à torch.topk : 1.0000 des utilisateurs
- Recall@10 FAISS : 0.0790
- latence : 1758.0 ms pour 6 040 requêtes en un lot, soit 291.1 µs par requête
- une requête seule : 0.298 ms, avec 4 fils

- mêmes listes que PyTorch, Recall@10 de sm-logq, 0,0790
- k = 10 + 2313 = 2323, car l'index ne connaît pas l'historique
- on retire les films déjà vus, et il faut encore en garder 10
- sur 3 706 films, l'index exact suffit

### Bonus IVF

| nprobe | rappel de l'index | µs par requête |
| --- | --- | --- |
| 1 | 0.4183 | 2.7 |
| 2 | 0.6316 | 2.9 |
| 4 | 0.8217 | 2.8 |
| 8 | 0.9315 | 2.4 |
| 16 | 0.9835 | 2.5 |
| 64 | 1.0000 | 6.6 |

Le réglage retenu est nprobe = 16. Le rappel est déjà à 0,9835, pour environ 2,5 µs. nprobe = 64 retrouve tout, mais le calcul est un peu plus lent.

## Exercice 4

### 1) Trois graines

![results_tt.csv après les graines](figures/ex4_results_tt.png)

Moyenne et écart-type sur les graines 0, 1 et 2 :

| perte | NDCG@10 | R@10 | avg_pop |
| --- | --- | --- | --- |
| BCE | 0.0317 ± 0.0017 | 0.0662 ± 0.0035 | 0.2227 ± 0.0014 |
| BPR | 0.0312 ± 0.0006 | 0.0630 ± 0.0008 | 0.1697 ± 0.0003 |
| softmax | 0.0206 ± 0.0002 | 0.0437 ± 0.0020 | 0.0480 ± 0.0012 |
| softmax + logQ | 0.0396 ± 0.0002 | 0.0810 ± 0.0017 | 0.1949 ± 0.0002 |

Valeurs par graine, NDCG@10 puis R@10 :

- BCE : 0.0334 / 0.0695, 0.0317 / 0.0664, 0.0300 / 0.0626
- BPR : 0.0307 / 0.0632, 0.0310 / 0.0637, 0.0318 / 0.0621
- softmax : 0.0204 / 0.0434, 0.0208 / 0.0459, 0.0206 / 0.0419
- softmax + logQ : 0.0394 / 0.0790, 0.0397 / 0.0823, 0.0397 / 0.0816

Sur les trois graines, softmax + logQ est devant, puis BCE, BPR, et softmax sans logQ. L'écart entre BCE et BPR est plus petit que la variation entre graines. logQ fait clairement monter le score.

### 2) Nombre de négatifs

- BCE et BPR : un négatif par positif
- softmax in-batch : 1 023 négatifs pour un batch de 1 024
- sans logQ, la softmax reste derrière BCE et BPR, car ces négatifs sont souvent des films populaires
- avec logQ, elle passe première

### 3) Paires faciles de BPR

![TensorBoard du run BPR](figures/ex4_tensorboard.png)

- easy_frac : 0.092 à l'époque 1, 0.339 à l'époque 5, 0.352 à l'époque 20
- perte BPR : 0.685 puis 0.209 ; NDCG@10 de validation : 0.011 puis 0.036
- un négatif tiré au hasard est souvent un film peu vu, donc facile à battre
- quand la paire est facile, le gradient devient presque nul
- tirer plusieurs négatifs et garder le mieux classé aiderait

### 4) Classement en HR@10_s100

Graine 0 :

| tag | NDCG@10 | HR@10_s100 |
| --- | --- | --- |
| sm-logq | 0.0394 | 0.7008 |
| bce | 0.0334 | 0.6753 |
| bpr | 0.0307 | 0.6543 |
| sm | 0.0204 | 0.5205 |

Sur ces quatre modèles, l'ordre est le même avec le NDCG@10 et avec HR@10. Les hit rates sont cependant beaucoup plus hauts que le Recall catalogue.

## Exercice 5

![Journal de ex5.sh, début de ce](figures/ex5_log_1.png)

![Journal de ex5.sh, suite de ce](figures/ex5_log_2.png)

![Journal de ex5.sh, shuffled](figures/ex5_log_3.png)

Les scores de test viennent de results_sasrec.csv.

### 1) SASRec, Two-Tower, popularité

![results_sasrec.csv](figures/ex5_results_sasrec.png)

| modèle | R@10 | NDCG@10 | R@20 | NDCG@20 | avg_pop | coverage | train_min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pop | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4163 | 0.0534 | 0.6 s |
| sm-logq-feat | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.1927 | 0.5820 | 0.66 |
| ce | 0.3240 | 0.1873 | 0.4270 | 0.2134 | 0.1288 | 0.6940 | 1.24 |

SASRec est loin devant : NDCG@10 0,1873, contre 0,0409 pour le meilleur Two-Tower et 0,0173 pour la popularité. Son Recall@10 vaut 0,3240, et la couverture monte à 0,6940.

![TensorBoard du run sasrec_ce](figures/ex5_tensorboard.png)

La validation monte vite jusqu'à l'époque 50, puis plus lentement. Le meilleur point est à l'époque 160, avec 0,2003. À l'époque 200, le NDCG@10 vaut encore 0,1994. 200 époques suffisent.

### 2) Ablation de l'ordre

NDCG@10 de ce : 0.1873. NDCG@10 de shuffled : 0.0349. Le run mélangé a été retenu à l'époque 185, avec une validation de 0.0385, en 1.17 min.

Sans l'ordre, le NDCG@10 tombe de 0,1873 à 0,0349. SASRec passe alors sous le Two-Tower. Même avec les dates à égalité, l'ordre des films compte beaucoup.

### 3) Masque de remplissage

![Fin du journal de ex5.sh](figures/ex5_log_4.png)

- ce, époque 1 : perte 7.6635
- padmask, époque 1 : perte 7.6632, 0.8 s, NDCG@10 val 0.0049

Les deux pertes restent finies. Après une seule époque, padmask a un NDCG@10 de 0.0045, sous la popularité à 0.0173.

```
cpu  train | NaN : False | positions NaN de la ligne 0 : [] | ligne 1 : False | norme de la sortie en position 0 : 4.005
cpu  eval  | NaN : True  | positions NaN de la ligne 0 : [0, 1, 2, 3, 4, 5] | ligne 1 : False | norme de la sortie en position 0 : nan
cuda train | NaN : False | positions NaN de la ligne 0 : [] | ligne 1 : False | norme de la sortie en position 0 : 4.467
cuda eval  | NaN : True  | positions NaN de la ligne 0 : [0, 1, 2, 3, 4, 5] | ligne 1 : False | norme de la sortie en position 0 : nan
```

- en entraînement, pas de NaN
- en évaluation, des NaN apparaissent sur CPU et sur GPU
- les séquences sont complétées à gauche : sur la première position, le masque causal cache le futur et le padding cache le reste
- l'attention ne voit aucune clé, d'où les NaN
- un score NaN est mis au pire rang, pour ne pas compter la cible comme trouvée

### 4) FAISS pour SASRec

- 3 706 films, dimension 64, 6 040 requêtes
- films déjà vus au maximum : 2 313
- listes identiques à torch.topk : 1.0000 des utilisateurs
- Recall@10 FAISS : 0.3240
- latence : 1101.5 ms pour 6 040 requêtes en un lot, soit 182.4 µs par requête
- une requête seule : 0.364 ms, avec k = 2 323 et 4 fils

FAISS retrouve les mêmes listes que PyTorch, avec le Recall@10 de SASRec, 0,3240. Le lot prend 1,101 s. SASRec score par produit scalaire, sans normaliser les vecteurs. FAISS doit garder ce même score.

## Rapport final

![Résultats de la coupure globale](figures/ex6_results.png)

Le tableau garde une ligne par modèle en leave-last-out, graine 0, plus les runs de la coupure globale et EASE.

| tag | split | R@10 | NDCG@10 | R@20 | NDCG@20 | HR@10_s100 | avg_pop | coverage | dGAP_N | dGAP_D | dGAP_B | train_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pop | llo | 0.0353 | 0.0173 | 0.0636 | 0.0244 | 0.4363 | 0.4163 | 0.0534 | 2.8355 | 1.6637 | 1.0338 | 0.6 s |
| sm | llo | 0.0434 | 0.0204 | 0.0808 | 0.0297 | 0.5205 | 0.0493 | 0.9957 | -0.8794 | -0.7393 | -0.4652 | 0.50 |
| sm-logq | llo | 0.0790 | 0.0394 | 0.1387 | 0.0544 | 0.7008 | 0.1948 | 0.5626 | 0.1339 | 0.2549 | 0.2732 | 0.51 |
| sm-logq-feat | llo | 0.0823 | 0.0409 | 0.1386 | 0.0551 | 0.6944 | 0.1927 | 0.5820 | 0.1411 | 0.2396 | 0.2523 | 0.66 |
| sm-logq-t05 | llo | 0.0775 | 0.0375 | 0.1358 | 0.0521 | 0.6656 | 0.1814 | 0.6603 | 0.0470 | 0.1658 | 0.1964 | 0.41 |
| bce | llo | 0.0695 | 0.0334 | 0.1174 | 0.0453 | 0.6753 | 0.2222 | 0.4895 | 0.4518 | 0.4247 | 0.3854 | 0.62 |
| bpr | llo | 0.0632 | 0.0307 | 0.1132 | 0.0432 | 0.6543 | 0.1696 | 0.5861 | -0.0544 | 0.0789 | 0.1603 | 0.58 |
| ce | llo | 0.3240 | 0.1873 | 0.4270 | 0.2134 | 0.8276 | 0.1288 | 0.6940 | -0.2045 | -0.1701 | -0.1822 | 1.24 |
| ease | llo | 0.0972 | 0.0476 | 0.1642 | 0.0644 | 0.6882 | 0.2314 | 0.3748 | 0.5938 | 0.504 | 0.3558 | 1.1 s |
| pop-global | global | 0.0568 | 0.0309 | 0.0949 | 0.0405 | 0.4805 | 0.34 | 0.0399 | 8.9161 | 1.7078 | 1.0589 | — |
| sm-logq-global | global | 0.0398 | 0.0193 | 0.0746 | 0.028 | 0.4559 | 0.1431 | 0.6082 | 0.6259 | 0.2892 | 0.2913 | 0.42 |
| ce-global | global | 0.0636 | 0.0305 | 0.1042 | 0.0407 | 0.5661 | 0.1045 | 0.4614 | 1.9265 | -0.2155 | -0.1776 | 1.02 |

### 1) Tableau général

- SASRec : NDCG@10 0,1873, largement devant
- EASE : 0,0476, devant le meilleur Two-Tower à 0,0409
- ensuite BCE, BPR et la popularité
- l'écart de SASRec vient surtout de l'ordre des films

### 2) Biais de popularité

- popularité : la plus biaisée, couverture 0,0534, ΔGAP positifs pour tous les groupes
- softmax sans logQ : pousse trop les films peu vus
- avec logQ : listes plus équilibrées
- SASRec : meilleur NDCG@10, couverture 0,6940, ΔGAP négatifs

### 3) Coupure temporelle globale

- T_val = 975768738, T_test = 978133376
- validation : 523 utilisateurs
- test : 1 180 utilisateurs
- utilisateurs de test sans historique d'entraînement : 171

| tag | R@10 | NDCG@10 | best_epoch | NDCG10_val | train_min |
| --- | --- | --- | --- | --- | --- |
| pop-global | 0.0568 | 0.0309 | — | — | — |
| sm-logq-global | 0.0398 | 0.0193 | 5 | 0.0294 | 0.42 |
| ce-global | 0.0636 | 0.0305 | 100 | 0.0609 | 1.02 |

Les mêmes modèles, en leave-last-out :

| tag | R@10 | NDCG@10 |
| --- | --- | --- |
| pop | 0.0353 | 0.0173 |
| sm-logq | 0.0790 | 0.0394 |
| ce | 0.3240 | 0.1873 |

- en NDCG@10, la popularité passe à 0,0309, juste devant SASRec à 0,0305
- le Two-Tower est derrière, à 0,0193
- en Recall@10, SASRec reste premier avec 0,0636
- le classement n’est plus le même qu’en leave-last-out
- la coupure globale reflète mieux un déploiement : tous les utilisateurs sont notés à la même date, y compris ceux sans historique
- 171 utilisateurs de test sur 1 180 n’ont aucun historique d’entraînement
- le Two-Tower à identifiants n’a pas appris l’embedding de ces utilisateurs
- SASRec ne voit qu’une séquence vide, donc pas d’ordre de films
- pour ces 171 utilisateurs, on peut se rabattre sur la popularité

### 4) Métriques échantillonnées

Leave-last-out, graine 0.

Classement par NDCG@10 catalogue :

1. ce 0.1873
2. ease 0.0476
3. sm-logq-feat 0.0409
4. sm-logq 0.0394
5. sm-logq-t05 0.0375
6. bce 0.0334
7. bpr 0.0307
8. sm 0.0204
9. pop 0.0173

Classement par HR@10_s100 :

1. ce 0.8276
2. sm-logq 0.7008
3. sm-logq-feat 0.6944
4. ease 0.6882
5. bce 0.6753
6. sm-logq-t05 0.6656
7. bpr 0.6543
8. sm 0.5205
9. pop 0.4363

Les deux classements diffèrent. EASE est deuxième en NDCG@10, mais quatrième en HR@10. sm-logq-feat et sm-logq échangent aussi leur place, et BCE passe devant sm-logq-t05.

### 5) Plateforme, 10 millions d'articles, 50 ms

Avec 10 millions d'articles et 50 ms, scorer tout le catalogue est trop lent.

- retrieval : Two-Tower, ou SASRec si l'ordre de session est fiable, avec un index FAISS approximatif, IVF ou HNSW
- on sort quelques centaines de candidats, puis un modèle plus cher en garde 10 ou 20
- logQ limite le biais des négatifs in-batch
- évaluation : coupure temporelle globale, catalogue entier, Recall@k, NDCG@k, couverture, biais de popularité, latence p95

### Bonus EASE

![Journal du bonus EASE](figures/ease_log.png)

λ est choisi sur la validation :

- λ = 100 : NDCG@10 val 0.0479
- λ = 300 : NDCG@10 val 0.0492
- λ = 1000 : NDCG@10 val 0.0471
- λ = 3000 : NDCG@10 val 0.0442

Le λ retenu est 300. Sur le test, en 1,1 s :

| modèle | R@10 | NDCG@10 | coverage |
| --- | --- | --- | --- |
| popularité | 0.0353 | 0.0173 | 0.0534 |
| sm-logq-feat | 0.0823 | 0.0409 | 0.5820 |
| ease | 0.0972 | 0.0476 | 0.3748 |
| ce | 0.3240 | 0.1873 | 0.6940 |

- NDCG@10 de 0,0476, devant le Two-Tower à 0,0409, en 1,1 s
- SASRec reste devant, à 0,1873
- couverture 0,3748 : au-dessus de la popularité, sous le Two-Tower
- sur 10 millions d'articles, la matrice film-film serait trop grande
