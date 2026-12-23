# TP9 Prévision de consommation électrique

Nassim EL HADDAD

ElectricityLoadDiagrams20112014 (Artur Trindade, UCI Machine Learning Repository, 2015, doi:10.24432/C58C86, licence CC BY 4.0)

## Exercice 0

![Journal de ex0.sh](figures/ex0_log.png)

```
python       3.10.21
torch        2.14.1+cu130 | CUDA 13.0
numpy        2.2.6
pandas       2.3.3
matplotlib   3.10.9
tensorboard  2.20.0
transformers 5.20.2
chronos      2.3.2
GPU          NVIDIA L4 | 23.7 Go
CPU du job   4 | OMP_NUM_THREADS = 4
données      OK (/mnt/hdd/homes/jromero/tp9/electricity_hourly.npz)
cache HF     /mnt/hdd/homes/jromero/tp9/hf_hub | hors ligne : 1
Chronos-2-small : quantiles (1, 24, 3), MAE de la médiane 0.017 (amplitude 1), 541 ms sur CPU
```

- environnement : Python 3.10.21, PyTorch 2.14.1, CUDA 13.0, GPU L4 de 23,7 Go
- données et cache Hugging Face accessibles hors ligne
- Chronos-2-small suit la sinusoïde de période 24 : MAE médiane 0.017, 541 ms sur CPU
- une MAE proche de 1 aurait voulu dire que le modèle restait autour de la moyenne

## Exercice 1

![Journal de ex1.sh](figures/ex1_log.png)

```
26304 heures (2012-01-01 00:00 -> 2014-12-31 23:00), 321 clients
consommation moyenne par client (kW) : min 2.46, médiane 147.5, max 50133, rapport max/min 20384
2012-03-25 01 h : 0.20 x la moyenne (00 h : 0.56, 02 h : 0.63)
2013-03-31 01 h : 0.19 x la moyenne (00 h : 0.56, 02 h : 0.64)
2014-03-30 01 h : 0.16 x la moyenne (00 h : 0.52, 02 h : 0.60)
2012-10-28 01 h : 1.07 x la moyenne (00 h : 0.86, 02 h : 0.59)
2013-10-27 01 h : 1.05 x la moyenne (00 h : 0.84, 02 h : 0.58)
2014-10-26 01 h : 1.12 x la moyenne (00 h : 0.89, 02 h : 0.62)
clients avec plus de 1 % d'heures à zéro : 8 ; plus de 10 % : 6
dernière heure non nulle de ces clients : ['2012-09-23 05:00', '2014-12-18 12:00', '2014-12-31 23:00', '2014-12-31 23:00', '2014-12-31 23:00'] ...
figures : figs/clients.png, figs/semaine_type.png, figs/changement_heure.png
```

### 1) Échelles

![Trois clients, quatre semaines de juin 2013](figs/clients.png)

- moyenne par client : 2.46 kW à 50 133 kW, médiane 147.5 kW, rapport max/min 20 384
- juin 2013 : MT_026 entre 10 et 35 kW ; MT_297 vers 80 kW la nuit et 160 à 180 kW le jour ; MT_362 avec des pics au-delà de 100 000 kW
- une MAE en kW favoriserait les gros consommateurs
- la MASE divise l’erreur de chaque client par celle de sa naïve saisonnière, donc tous les clients ont le même poids

### 2) Saisonnalités

![Semaine type, moyenne 2012-2014](figs/semaine_type.png)

- creux vers 4 h, environ 0,6 fois la moyenne ; pic vers 19 h, environ 1,3 en semaine
- le samedi ressemble aux jours ouvrés, le dimanche est plus calme
- les nuits se ressemblent d’un jour à l’autre
- `M = 24` sert à calculer la MASE
- `m = 24` reprend la veille, `m = 168` le même jour de la semaine précédente
- `m = 24` gère moins bien les week-ends : le samedi reprend le vendredi, le lundi reprend le dimanche

### 3) Changements d’heure

![Nuits de changement d’heure](figs/changement_heure.png)

| Nuit | 01 h | 00 h | 02 h |
|---|---|---|---|
| 2012-03-25 | 0.20 | 0.56 | 0.63 |
| 2013-03-31 | 0.19 | 0.56 | 0.64 |
| 2014-03-30 | 0.16 | 0.52 | 0.60 |
| 2012-10-28 | 1.07 | 0.86 | 0.59 |
| 2013-10-27 | 1.05 | 0.84 | 0.58 |
| 2014-10-26 | 1.12 | 0.89 | 0.62 |

- mars, 1 h : 0.16 à 0.20 ; octobre, 1 h : 1.05 à 1.12
- en mars, 1 h n’est pas une mesure ordinaire : la valeur est basse, mais elle n’est pas nulle
- en octobre, 1 h est plus haute que les heures voisines, les deux passages de cette heure étant regroupés
- la notice UCI garde 96 quarts d’heure par jour, en heure locale, quoi qu’il arrive
- sans l’heure UTC ou un drapeau de changement d’heure, corriger ces cases risquerait de fausser les consommations
- ces valeurs sont gardées pour le backtesting

### 4) Zéros

- 8 clients ont plus de 1 % d’heures à zéro, dont 6 plus de 10 %
- certains s’arrêtent avant la fin, d’autres ont des zéros ponctuels
- si la série est constante, l’erreur de la naïve est nulle
- avec `eps = 1e-3`, la MASE peut quand même devenir très élevée et fausser la moyenne

## Exercice 2

![Journal de ex2.sh](figures/ex2_log.png)

```
série : 26304 h x 321 clients (2012-01-01 00:00 -> 2014-12-31 23:00), L = 336, H = 24
pli 1 : entraînement 2012-01-01 00:00 -> 2014-03-09 23:00 (19176 h), validation -> 2014-04-06 23:00, test -> 2014-05-04 23:00 | 8988 fenêtres de validation, 8988 de test | sha 079a44a0eed12fb4
pli 2 : entraînement 2012-01-01 00:00 -> 2014-07-06 23:00 (22032 h), validation -> 2014-08-03 23:00, test -> 2014-08-31 23:00 | 8988 fenêtres de validation, 8988 de test | sha 7a9a691a76f9b503
pli 3 : entraînement 2012-01-01 00:00 -> 2014-11-02 23:00 (24888 h), validation -> 2014-11-30 23:00, test -> 2014-12-28 23:00 | 8988 fenêtres de validation, 8988 de test | sha 50c49821067a0891
TOUS LES TESTS PASSENT
```

### 1) Fenêtres figées

| Pli | Entraînement | Validation | Test | Fenêtres val. / test | sha |
|---|---|---|---|---|---|
| 1 | 2012-01-01 00:00 → 2014-03-09 23:00 (19 176 h) | → 2014-04-06 23:00 | → 2014-05-04 23:00 | 8 988 / 8 988 | `079a44a0eed12fb4` |
| 2 | 2012-01-01 00:00 → 2014-07-06 23:00 (22 032 h) | → 2014-08-03 23:00 | → 2014-08-31 23:00 | 8 988 / 8 988 | `7a9a691a76f9b503` |
| 3 | 2012-01-01 00:00 → 2014-11-02 23:00 (24 888 h) | → 2014-11-30 23:00 | → 2014-12-28 23:00 | 8 988 / 8 988 | `50c49821067a0891` |

Chaque pli a 28 jours de validation et 28 jours de test, soit `28 × 321 = 8 988` fenêtres. Les tests anti-fuite passent.

`evaluate.py` vérifie l’empreinte des fenêtres de test. Une prévision faite sur d’autres origines est refusée.

### 2) Normalisation

(a) Une moyenne sur toute la série utilise la validation et le test. Pour un client qui s’arrête, cette moyenne est plus basse que celle de l’entraînement. Le modèle voit déjà cette baisse.

(b) En production, les heures du test n’existent pas encore. Moyenne et écart-type se calculent sur le passé.

(c) RevIN normalise chaque fenêtre avec son contexte, déjà connu à l’origine. La cible n’entre pas dans le calcul. `train.py` centre encore chaque client avec `mu` et `sd` du pli. RevIN ne remplace pas ce scaler.

- fuite du scaler : peu d’effet attendu sur la MASE de DLinear, car RevIN renormalise chaque fenêtre
- fuite des fenêtres : la MASE pouvait baisser un peu, car l’entraînement voit des heures de validation et de test
- DLinear a peu de paramètres, et le test pèse peu dans la série

### 3) Contexte du test

- le contexte commence deux semaines avant l’origine
- pour le 7 avril, ces semaines sont dans la validation
- pour le 8 avril, le contexte contient le 7 avril, déjà dans le test
- à l’origine, ces heures sont déjà passées, et le contexte s’arrête à `t-1`
- les tests vérifient `contexte = y[t-L:t]` et `cible = y[t:t+H]`

### 4) Tirage aléatoire

- un tirage au hasard mélangerait le passé et le futur
- une fenêtre de test pourrait alors avoir, juste à côté, des heures plus récentes du même client
- pour une série, on garde l’ordre : entraînement, validation, puis test

## Exercice 3

![Journal de ex3.sh](figures/ex3_log.png)

![results.csv des baselines](figures/ex3_results.png)

### 1) Tableau des baselines

| Modèle | Pli | MASE | CRPS |
|---|---|---|---|
| naive | 1 | 3.0573 | 0.2541 |
| snaive24 | 1 | 0.9191 | 0.0639 |
| snaive168 | 1 | 1.1015 | 0.0905 |
| naive | 2 | 3.7418 | 0.2803 |
| snaive24 | 2 | 0.9923 | 0.0590 |
| snaive168 | 2 | 1.2998 | 0.0784 |
| naive | 3 | 3.4188 | 0.2339 |
| snaive24 | 3 | 1.2648 | 0.0891 |
| snaive168 | 3 | 1.1633 | 0.0768 |

La naïve plate est loin derrière, avec une MASE au-dessus de 3. `snaive24` gagne les plis 1 et 2. `snaive168` gagne le pli 3, en décembre.

`m = 24` se trompe le samedi, le lundi et les jours fériés, car elle reprend la veille. `m = 168` se trompe quand la semaine précédente ne ressemble pas à la semaine en cours. En avril et août, la veille suffit mieux. En décembre, la semaine précédente gagne.

### 2) MASE de la naïve journalière

- l’échelle de la MASE est l’erreur de `m = 24` sur l’entraînement, heure par heure
- le test moyenne 28 origines, à horizon 24 h, donc `snaive24` n’a pas une MASE de 1
- on obtient 0.9191, 0.9923 et 1.2648
- une MASE de 0,8 veut dire 80 % de l’erreur de la naïve d’entraînement
- la MASE donne le même poids à chaque fenêtre ; le WQL pondère par `|y|`, donc un gros client pèse plus
- sur chaque pli, les deux métriques classent quand même les trois baselines dans le même ordre

### 3) Naïve, dernière valeur

À minuit, répéter 23 h sur 24 heures ignore le creux de la nuit et le pic du jour. L’horizon couvre un cycle entier. Les naïves saisonnières recopient ce cycle. La MASE de `naive` vaut 3.0573, 3.7418 et 3.4188.

### 4) Couverture des baselines

| Modèle | Pli | Couverture 80 % | Largeur |
|---|---|---|---|
| naive | 1 | 76.6 % | 0.7983 |
| snaive24 | 1 | 77.8 % | 0.1907 |
| snaive168 | 1 | 73.0 % | 0.2066 |
| naive | 2 | 80.6 % | 1.0861 |
| snaive24 | 2 | 82.1 % | 0.2346 |
| snaive168 | 2 | 79.2 % | 0.3661 |
| naive | 3 | 70.7 % | 0.8907 |
| snaive24 | 3 | 75.3 % | 0.2747 |
| snaive168 | 3 | 76.5 % | 0.3383 |

Seul le pli 2 approche 80 %. Sur les plis 1 et 3, la couverture reste sous 80 %, jusqu’à 70.7 % pour `naive`. Les intervalles de `naive` sont aussi beaucoup plus larges.

Les quantiles viennent des résidus de validation, sur 28 jours. Le test tombe sur une autre saison, donc ces résidus ne collent plus forcément. Un intervalle calibré en novembre peut être trop étroit en décembre.

## Exercice 4

![Journaux DLinear, tâches 0 à 2](figures/ex4_dlinear_log.png)

![Journaux LSTM, tâches 3 à 5](figures/ex4_lstm_log.png)

![Journaux TCN, tâches 6 à 8](figures/ex4_tcn_log.png)

![Journaux PatchTST, tâches 9 à 11](figures/ex4_patchtst_log.png)

### 1) Du CI 4 au CI 9

| | CI 4, texte | CI 9, série |
|---|---|---|
| Entrée | un indice de caractère, `nn.Embedding(vocab_size, embedding_dim)` | une valeur réelle, `nn.Linear(1, embedding_dim)` |
| Sortie | à chaque pas, des logits sur le vocabulaire, `self.fc(out)` | au dernier pas, `H × K` quantiles, `self.fc(out[:, -1])` |
| Perte | entropie croisée | pinball, dans `train.py` |
| Génération | le caractère prédit est réinjecté, pas à pas | les 24 heures et les 9 quantiles sortent d’un coup |

Réinjecter la prévision heure par heure accumulerait l’erreur sur 24 pas. Ici, la tête lit le dernier état du LSTM et sort les 24 × 9 quantiles d’un coup.

Paramètres de `LSTMForecaster` avec RevIN :

| Couche | Calcul | Paramètres |
|---|---|---|
| `embedding`, `Linear(1, 64)` | 64 × 1 + 64 | 128 |
| LSTM, `weight_ih` | 4 × 256 × 64 | 65 536 |
| LSTM, `weight_hh` | 4 × 256 × 256 | 262 144 |
| LSTM, `bias_ih` et `bias_hh` | 2 × 4 × 256 | 2 048 |
| `fc`, `Linear(256, 216)` | 256 × 216 + 216 | 55 512 |
| RevIN, `gamma` et `beta` | 1 + 1 | 2 |
| Total | | 385 370 |

Le journal `lstm` affiche 385 370 paramètres. DLinear en a 145 586. Les six entraînements ont tourné sur NVIDIA H100 NVL.

### 2) TCN

Avec `k = 3` et les dilatations 1, 2, 4, 8, 16, 32, 64, la somme vaut 127 et `R = 1 + 4 × 127 = 509`. Le contexte a 336 pas, donc le champ réceptif le couvre.

Pour une semaine de 168 pas, cinq blocs donnent `R = 125`, sous 168. Six blocs donnent `R = 253`. Il faut au moins 6 blocs.

### 3) PatchTST

Pour `L = 336`, `P = 16` et `S = 8`, le nombre de patchs vaut `(336 - 16) // 8 + 1 = 41`.

Un token par heure en verrait 336. L’attention coûte l’ordre du carré du nombre de tokens, et `336² / 41²` vaut environ 67. Les patchs réduisent ce coût d’un facteur d’environ 67.

Sans RevIN, l’encodeur a 397 440 paramètres, la tête 1 133 784, le réseau 1 538 648. La plupart des paramètres sont dans la tête. Le journal affiche 1 538 650, soit ce total plus RevIN. Le TCN en a 175 002.

### 4) Indépendance par canal

Le pli 1 a 19 176 heures d’entraînement. Une fenêtre occupe 360 heures. Chaque client offre `19 176 - 360 + 1 = 18 817` fenêtres, soit `18 817 × 321 = 6 040 257` fenêtres.

- un seul modèle voit les 321 clients et apprend les cycles journalier et hebdomadaire
- chaque fenêtre est traitée seule
- un pic commun, un jour férié ou une vague de froid n’est donc pas partagé entre séries
- le bonus `--cross-learning` regarde aussi les autres clients

### 5) Résultats

![Évaluation après les entraînements](figures/ex4_evaluate.png)

| Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS moyen | bat snaive24 ? |
|---|---|---|---|---|---|
| snaive24 | 0.9191 | 0.9923 | 1.2648 | 0.0707 | référence |
| dlinear | 0.8159 | 0.8924 | 1.0548 | 0.0633 | oui, les trois plis |
| lstm | 0.9630 | 1.0459 | 1.1786 | 0.0697 | non, seulement le pli 3 |
| tcn | 0.8590 | 0.9371 | 1.0946 | 0.0643 | oui, les trois plis |
| patchtst | 0.7891 | 0.8550 | 0.9985 | 0.0580 | oui, les trois plis |

- PatchTST a la MASE la plus basse sur chaque pli, et le CRPS moyen le plus bas
- DLinear passe devant le LSTM sur les trois plis, et devant le TCN en MASE
- au pli 3, le CRPS du TCN, 0.0722, est un peu meilleur que celui de DLinear, 0.0727
- le LSTM ne bat `snaive24` que sur le pli 3

| Modèle | Couverture pli 1 | Couverture pli 2 | Couverture pli 3 | Meilleur pas, plis 1 / 2 / 3 |
|---|---|---|---|---|
| dlinear | 77.6 % | 78.4 % | 75.7 % | 2 000 / 1 800 / 2 000 |
| lstm | 80.5 % | 74.5 % | 73.7 % | 2 000 / 2 000 / 2 000 |
| tcn | 79.6 % | 81.9 % | 76.5 % | 2 000 / 2 000 / 2 000 |
| patchtst | 78.6 % | 74.8 % | 78.8 % | 2 000 / 1 400 / 2 000 |

Pour DLinear et PatchTST au pli 2, le meilleur pas arrive avant 2 000. Pour les autres runs, le pas 2 000 est encore le meilleur, donc le budget est un peu court.

DLinear, avec 145 586 paramètres, bat le LSTM et le TCN en MASE. Au pli 2, le CRPS de PatchTST vaut 0.0509, contre 0.0568 pour DLinear.

### 6) Fuite, retour sur la question 2.2

![Journal de ex4b.sh](figures/ex4b_log.png)

Les trois runs du pli 1 ont tourné sur NVIDIA L4. La perte de validation vaut 0.07662 pour `dlinear-ref`, 0.07733 pour `dlinear-leakscaler` et 0.0773 pour `dlinear-leakwindows`. Le meilleur pas est 2 000 dans les trois cas.

| Modèle | MASE | CRPS |
|---|---|---|
| dlinear-ref | 0.8164 | 0.0603 |
| dlinear-leakscaler | 0.8168 | 0.0604 |
| dlinear-leakwindows | 0.8131 | 0.0607 |

- fuite du scaler : MASE 0.8168 contre 0.8164, presque inchangée
- fuite des fenêtres : MASE 0.8131, CRPS 0.0607 contre 0.0603
- l’effet reste petit, et les deux métriques ne bougent pas dans le même sens
- le DLinear du pli 1, sur H100, a une MASE de 0.8159, proche de `dlinear-ref`

### 7) Une fuite peu visible

Même si les chiffres bougent peu, le scaler et les fenêtres d’entraînement s’arrêtent à `train_end`. Sinon le même code pourrait servir plus tard à un modèle plus capable, ou à un réglage sur le test.

## Exercice 5

![Journal de ex5.sh, lignes utiles](figures/ex5_log.png)

### 1) Protocole

- mêmes fichiers `windows_fold{k}.pt` que les autres modèles
- contexte 336 heures, horizon 24, 9 quantiles
- notation par `evaluate.py`, sans réglage sur le test

Le contexte est limité à 336 heures pour donner la même information à tous les modèles. Chronos-2 accepte jusqu’à 8 192 pas, donc cette limite lui retire un avantage possible en production.

### 2) Résultats

![Évaluation après Chronos-2](figures/ex5_evaluate.png)

![results.csv avec Chronos-2](figures/ex5_results.png)

| Modèle | MASE moyenne | CRPS moyen | Couverture 80 % |
|---|---|---|---|
| snaive24 | 1.0587 | 0.0707 | 78.4 % |
| patchtst | 0.8809 | 0.0580 | 77.4 % |
| chronos-2-small | 0.8388 | 0.0550 | 74.8 % |
| chronos-2 | 0.7840 | 0.0514 | 76.7 % |
| chronos-2-synth | 0.8847 | 0.0581 | 74.4 % |

| Modèle | MASE pli 1 | MASE pli 2 | MASE pli 3 | CRPS pli 1 | CRPS pli 2 | CRPS pli 3 |
|---|---|---|---|---|---|---|
| chronos-2-small | 0.7313 | 0.7982 | 0.9868 | 0.0516 | 0.0490 | 0.0644 |
| chronos-2 | 0.7160 | 0.7578 | 0.8781 | 0.0507 | 0.0460 | 0.0574 |
| chronos-2-synth | 0.8022 | 0.8412 | 1.0106 | 0.0576 | 0.0519 | 0.0647 |
| patchtst | 0.7891 | 0.8550 | 0.9985 | 0.0572 | 0.0509 | 0.0658 |
| snaive24 | 0.9191 | 0.9923 | 1.2648 | 0.0639 | 0.0590 | 0.0891 |

- `chronos-2` a la MASE et le CRPS les plus bas sur chaque pli
- `chronos-2-small` passe devant PatchTST
- `chronos-2-synth` reste derrière les deux autres Chronos, et derrière PatchTST en MASE moyenne
- sur le pli 1, CPU et GPU donnent le même score à `chronos-2-small`
- aucun de ces modèles n’atteint 80 % de couverture en moyenne

### 3) Contamination

- la table 6 de Ansari et al., 2025, arXiv:2510.15821, liste Electricity : 370 séries, source Godahewa et al., 2021
- la série du TP vient de la même source, donc `chronos-2` et `chronos-2-small` ont pu la voir
- l’article retire le test de GIFT-Eval, et ne dit pas que les plis de 2014 ont été retirés
- `chronos-2-synth` a 118 985 888 paramètres, contre 119 477 664 pour `chronos-2`, et n’a vu que des données synthétiques
- sur chaque pli, `chronos-2` bat `chronos-2-synth` ; l’écart moyen de CRPS vaut 0.0067
- ça peut venir de la contamination, ou du fait d’avoir vu beaucoup de séries réelles ; avec trois plis, on ne peut pas trancher

### 4) Coût

| Modèle | Paramètres | Pli 1 | Pli 2 | Pli 3 |
|---|---|---|---|---|
| chronos-2-small, CPU | 27 934 624 | 32.8 s, 3.6 s / 1 000 | | |
| chronos-2-small, GPU | 27 934 624 | 11.4 s, 1.3 s / 1 000 | 4.3 s, 0.5 s / 1 000 | 4.4 s, 0.5 s / 1 000 |
| chronos-2, GPU | 119 477 664 | 10.9 s, 1.2 s / 1 000 | 10.8 s, 1.2 s / 1 000 | 10.8 s, 1.2 s / 1 000 |
| chronos-2-synth, GPU | 118 985 888 | 10.7 s, 1.2 s / 1 000 | 10.9 s, 1.2 s / 1 000 | 10.8 s, 1.2 s / 1 000 |

- GPU : NVIDIA L4
- premier appel de `chronos-2-small` : 11.4 s, puis environ 4.3 s
- les deux modèles à environ 120 millions de paramètres : vers 1.2 s pour 1 000 fenêtres
- croisements sous 0.18 %

Temps d’entraînement, somme des trois plis : DLinear 16.0 s, LSTM 76.6 s, TCN 54.2 s, PatchTST 41.2 s, sur NVIDIA H100 NVL.

- Chronos-2 n’est pas entraîné ici : le coût est l’inférence, à refaire chaque jour
- PatchTST : 41.2 s d’entraînement, puis 0.0031 s pour 1 000 fenêtres
- `chronos-2` : environ 1.2 s pour 1 000 fenêtres, à chaque prévision

## Exercice 6

![Journal de ex6.sh](figures/ex6_log.png)

![Fin du journal de ex6.sh](figures/ex6_leak.png)

### 1) Calibration

| Modèle | Couverture 80 % | Largeur 80 % |
|---|---|---|
| chronos-2 | 76.7 % | 0.170 |
| chronos-2-small | 74.8 % | 0.174 |
| patchtst | 77.4 % | 0.201 |
| chronos-2-synth | 74.4 % | 0.193 |
| dlinear | 77.2 % | 0.290 |
| tcn | 79.3 % | 0.250 |
| lstm | 76.2 % | 0.258 |
| snaive24 | 78.4 % | 0.233 |
| snaive168 | 76.3 % | 0.304 |
| naive | 76.0 % | 0.925 |

- aucun modèle n’atteint 80 % en moyenne
- le TCN est le plus proche, à 79.3 %, largeur 0.250 ; `snaive24` couvre 78.4 %
- les Chronos ont les intervalles les plus étroits, 0.170 à 0.193, et les couvertures les plus basses
- la naïve plate a un intervalle de 0.925, et couvre 76.0 %
- sur un pli isolé, quelques couvertures dépassent 80 % : LSTM au pli 1, puis au pli 2 `naive`, `snaive24` et TCN
- entre 77 % et 79 %, PatchTST a l’intervalle le plus étroit, 0.201

### 2) Croisements

| Modèle | Croisements |
|---|---|
| chronos-2 | 0.14 % |
| chronos-2-small | 0.11 % |
| patchtst | 4.24 % |
| chronos-2-synth | 0.13 % |
| dlinear | 9.08 % |
| tcn | 0.64 % |
| lstm | 2.71 % |
| snaive24 | 0.00 % |
| snaive168 | 0.00 % |
| naive | 0.00 % |

Les baselines ne croisent pas. DLinear croise le plus, 9.08 %, puis PatchTST, 4.24 %, et le LSTM, 2.71 %. Les trois Chronos restent sous 0.15 %.

Les modèles entraînés prédisent 9 quantiles par une couche linéaire, sans contrainte d’ordre. Chronos-2 est pré-entraîné à produire des quantiles ordonnés. `save_preds` trie les quantiles avant l’enregistrement.

Sur 20 000 tirages locaux, le tri n’a augmenté la pinball dans aucun cas : la moyenne passe de 0.564 à 0.339. Sur un cas croisé construit, elle passe de 0.194 à 0.183. Le taux écrit dans le fichier reste celui d’avant le tri.

### 3) CRPS d’une prévision ponctuelle

Si tous les quantiles valent la même prévision `ŷ`, `u = y - ŷ` est le même pour chaque niveau. Les neuf niveaux vont de 0,1 à 0,9, de somme 4,5.

Si `u ≥ 0`, la moyenne des pinball vaut `0,5 u`, et le CRPS vaut `u`. Si `u < 0`, le CRPS vaut `|u|`. Dans les deux cas, le CRPS égale `|y - ŷ|`. Un contrôle local avec `y = (1, 2)` et `ŷ = (1,5, 2,5)` donne un CRPS de 0,5 à chaque pas.

Comparer un modèle ponctuel et un modèle probabiliste avec ce CRPS revient à comparer une MAE et un CRPS. On regarde donc la MASE de la médiane et le CRPS.

### 4) Figure

![Prévision de MT_297 le 15 décembre 2014, pli 3](figs/prevision_2014-12-15_MT_297.png)

- une seule fenêtre : MT_297, pli 3, le 15 décembre 2014 à minuit
- CRPS en kWh, pour cette fenêtre seulement : `snaive24` 4.7, `chronos-2` 4.8, `chronos-2-synth` 5.3, PatchTST 5.6, DLinear 6.4
- sur cette journée, le classement moyen ne se retrouve pas
- `snaive24` garde une bande à peu près constante ; les autres modèles serrent la nuit et élargissent le jour
- chez `chronos-2`, le second pic observé dépasse le haut de l’intervalle
- les baselines ajoutent les mêmes quantiles de résidus à toutes les heures ; un modèle entraîné, ou Chronos-2, prédit ses quantiles à chaque heure

## Rapport final

### 1) Tableau général

- trois plis en 2014 : avril, août et décembre
- contexte `L = 336`, horizon `H = 24`, une origine par jour à minuit
- normalisation de chaque client sur l’entraînement du pli seulement
- modèles entraînés : 2 000 pas, lot de 256, meilleur pas choisi sur la validation
- tous notés par `evaluate.py` sur les mêmes fenêtres
- H100 NVL pour les entraînements, L4 pour Chronos-2, CPU pour les baselines

### Précision (moyenne sur les plis, ± écart-type entre plis)

| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |
|---|---|---|---|---|---|---|---|
| chronos-2 | 3 | 0.784 ± 0.069 | +25.4 % | 0.0514 ± 0.0047 | 76.7 % | 0.170 | 0.14 % |
| chronos-2-small | 3 | 0.839 ± 0.108 | +20.7 % | 0.0550 ± 0.0067 | 74.8 % | 0.174 | 0.11 % |
| patchtst | 3 | 0.881 ± 0.087 | +16.3 % | 0.0580 ± 0.0061 | 77.4 % | 0.201 | 4.24 % |
| chronos-2-synth | 3 | 0.885 ± 0.090 | +16.0 % | 0.0581 ± 0.0052 | 74.4 % | 0.193 | 0.13 % |
| dlinear | 3 | 0.921 ± 0.100 | +12.6 % | 0.0633 ± 0.0068 | 77.2 % | 0.290 | 9.08 % |
| tcn | 3 | 0.964 ± 0.098 | +8.5 % | 0.0643 ± 0.0059 | 79.3 % | 0.250 | 0.64 % |
| lstm | 3 | 1.062 ± 0.089 | -1.1 % | 0.0697 ± 0.0045 | 76.2 % | 0.258 | 2.71 % |
| snaive24 | 3 | 1.059 ± 0.149 | +0.0 % | 0.0707 ± 0.0132 | 78.4 % | 0.233 | 0.00 % |
| snaive168 | 3 | 1.188 ± 0.083 | -14.3 % | 0.0819 ± 0.0061 | 76.3 % | 0.304 | 0.00 % |
| naive | 3 | 3.406 ± 0.280 | -226.7 % | 0.2561 ± 0.0190 | 76.0 % | 0.925 | 0.00 % |

### 2) Coût et précision

### Coût

| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |
|---|---|---|---|---|
| chronos-2 | 119 477 664 | 0 | 1.2043 | NVIDIA L4 |
| chronos-2-small-cpu | 27 934 624 | 0 | 3.6491 | cpu |
| chronos-2-small | 27 934 624 | 0 | 0.7450 | NVIDIA L4 |
| patchtst | 1 538 650 | 41 | 0.0031 | NVIDIA H100 NVL |
| chronos-2-synth | 118 985 888 | 0 | 1.2010 | NVIDIA L4 |
| dlinear | 145 586 | 16 | 0.0004 | NVIDIA H100 NVL |
| tcn | 175 002 | 54 | 0.0105 | NVIDIA H100 NVL |
| lstm | 385 370 | 77 | 0.0062 | NVIDIA H100 NVL |
| snaive24 | 0 | 0 | 0.0035 | cpu |
| snaive168 | 0 | 0 | 0.0034 | cpu |
| naive | 0 | 0 | 0.0043 | cpu |

### Expérience de fuite (exercice 4)

| Modèle | Pli | MASE | CRPS (WQL) |
|---|---|---|---|
| dlinear-leakscaler | 1 | 0.817 | 0.0604 |
| dlinear-leakwindows | 1 | 0.813 | 0.0607 |
| dlinear-ref | 1 | 0.816 | 0.0603 |

Le coût total additionne l’entraînement des trois plis et l’inférence des `3 × 8 988` fenêtres de test. Les secondes ne sont pas mesurées sur le même matériel. Le gain de CRPS est la moyenne, pli par pli, de `1 - CRPS / CRPS(snaive24)`.

| Modèle | Gain de CRPS | Coût total | Entraînement | Inférence |
|---|---|---|---|---|
| chronos-2 | +26.1 % | 32.5 s | 0 s | 1.2043 s / 1 000 |
| chronos-2-small | +21.3 % | 20.1 s | 0 s | 0.7450 s / 1 000 |
| patchtst | +16.8 % | 41.3 s | 41 s | 0.0031 s / 1 000 |
| chronos-2-synth | +16.4 % | 32.4 s | 0 s | 1.2010 s / 1 000 |
| dlinear | +9.2 % | 16.0 s | 16 s | 0.0004 s / 1 000 |
| tcn | +7.6 % | 54.5 s | 54 s | 0.0105 s / 1 000 |
| lstm | -0.7 % | 76.8 s | 77 s | 0.0062 s / 1 000 |
| snaive24 | +0.0 % | 0.09 s | 0 s | 0.0035 s / 1 000 |
| snaive168 | -20.2 % | 0.09 s | 0 s | 0.0034 s / 1 000 |
| naive | -278.4 % | 0.12 s | 0 s | 0.0043 s / 1 000 |

![Coût total et CRPS moyen](figs/cout_crps.png)

- baselines : moins de 0,2 s
- DLinear : 16 s, gain de CRPS 9.2 %
- `chronos-2-small` : 20 s, gain 21.3 % ; `chronos-2` : 32.5 s, gain 26.1 %
- PatchTST : 41 s, gain 16.8 %
- TCN et LSTM : plus chers, CRPS moins bon ; gain du LSTM -0.7 %
- `chronos-2` a le CRPS le plus bas, 0.0514
- l’écart avec `chronos-2-small`, 0.0036, est plus petit que l’écart-type 0.0047 ; PatchTST et `chronos-2-synth` sont à 0.0001
- avec trois plis, ces petits écarts ne permettent pas de départager ces modèles
- l’écart entre `chronos-2` et `snaive24`, 0.0193, dépasse l’écart-type de `snaive24`, 0.0132
- DLinear et le TCN battent `snaive24` sur chaque pli, mais l’écart moyen de MASE reste sous l’écart-type 0.149

### 3) Recommandation

- `snaive24` reste la référence pour prévoir le lendemain des 300 000 clients
- DLinear est le premier modèle à tester : rapide, et meilleur que cette baseline en MASE et en CRPS sur les trois plis
- PatchTST a de meilleurs scores, mais son avance reste à confirmer
- Chronos-2 a le meilleur CRPS, 0.0514, et pourrait traiter 300 000 clients en environ 6 minutes sur L4
- sa couverture de 76.7 % reste trop basse, et le pré-entraînement a peut-être déjà vu des données proches
- avant la production, il faut recalibrer les intervalles, suivre MASE, CRPS et couverture, et vérifier la licence de Chronos-2
- le réentraînement se ferait chaque nuit, sur les heures déjà observées, et plus tôt si la dérive dépasse un seuil
- si les données de ces clients étaient dans le corpus, le score de Chronos-2 ne serait plus un vrai zéro-shot, et il faudrait le comparer à un modèle entraîné ici
- si la licence interdisait l’usage commercial, Chronos-2 ne serait pas déployé, et le choix resterait DLinear ou PatchTST

### 4) Limites

- trois plis, une seule graine, aucun réglage d’hyperparamètres
- un petit écart entre deux modèles peut venir du pli
- Electricity a pu être vue pendant le pré-entraînement, donc le score de Chronos-2 n’est pas un vrai zéro-shot
- le classement entre `chronos-2`, `chronos-2-small`, PatchTST et `chronos-2-synth` reste provisoire
- DLinear, le TCN et ces quatre modèles battent `snaive24` ; le LSTM ne le bat pas

### Bonus

Le bonus retenu est `chronos-2` avec `--cross-learning`, sur le pli 1 seulement. Le job `63587` a tourné sur NVIDIA L4. Le modèle enregistré s’appelle `chronos-2-xl`.

![Journal du bonus](figures/bonus_log.png)

![results.csv après le bonus](figures/bonus_results.png)

| Modèle | Pli | MASE | CRPS | Couverture 80 % | Largeur 80 % | Croisements | Inférence |
|---|---|---|---|---|---|---|---|
| chronos-2 | 1 | 0.7160 | 0.0507 | 77.5 % | 0.1825 | 0.13 % | 1.2094 s / 1 000 |
| chronos-2-xl | 1 | 0.7438 | 0.0516 | 80.3 % | 0.2049 | 0.09 % | 1.2078 s / 1 000 |

- sur ce pli, le cross-learning n’améliore pas la prévision
- MASE : 0.7160 puis 0.7438 ; CRPS : 0.0507 puis 0.0516
- l’intervalle s’élargit, et la couverture passe de 77.5 % à 80.3 %
- l’inférence reste vers 1.2 s pour 1 000 fenêtres
- le test ne porte que sur le pli 1 ; les clients ont des échelles très différentes
