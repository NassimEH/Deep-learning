# Deep Learning - CSC 8607

Travaux pratiques du cours [CSC 8607 - Introduction au deep learning](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/) (Télécom SudParis).

**Auteur :** Nassim El Haddad  
**Dépôt :** [github.com/NassimEH/Deep-learning](https://github.com/NassimEH/Deep-learning)

## Consignes des TP

| TP | Thème | Consignes |
|----|--------|-----------|
| **TP1** | Premiers pas (Slurm, Mamba, MLP, TensorBoard) | [CI1 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci1&wrap=true) |
| **TP2** | Régularisation, optimiseurs, métriques (Cardio) | [CI2 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci2&wrap=true) |
| **TP3** | Réseaux convolutifs (ImageNet, MLP vs AlexNet) | [CI3 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci3&wrap=true) |
| **TP4** | Réseaux récurrents (génération musique ABC) | [CI4 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci4&wrap=true) |
| **TP5** | Transfer learning et légendage d’images (Flickr30k) | [CI5 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci5&wrap=true) |
| **TP6** | Accélérer un ResNet (AMP, compile, DDP, quantification) | [CI6 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci6&wrap=true) |
| **TP7** | Représentations contrastives (SimCLR, CUB-200) | [CI7 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci7&wrap=true) |
| **TP8** | Recommandation de films (MovieLens-1M) | [CI8 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci8&wrap=true) |
| **TP9** | Prévision de consommation électrique | [CI9 - Exercices](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/?page=exercices%2Fci9&wrap=true) |

Index du cours : [Supports CSC 8607](https://www-inf.telecom-sudparis.eu/COURS/CSC8607/Supports/)

## Structure du dépôt

```
TP1/   # Environnement, Slurm, MLP CIFAR-10
TP2/   # Dataset Cardio, L1/L2, optimiseurs, métriques
TP3/   # ImageNet, AlexNet, Early Stopping, sbatch
TP4/   # RNN/LSTM, partitions ABC, génération
TP5/   # ResNet gelé, attention, légendage Flickr30k
TP6/   # bf16, channels_last, compile, DDP, int8
TP7/   # SimCLR CIFAR-10, triplet / ArcFace CUB-200
TP8/   # MovieLens-1M, Two-Tower, FAISS, SASRec
TP9/   # Électricité, backtesting, DLinear, LSTM, TCN, PatchTST, Chronos-2
```
