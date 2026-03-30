# Projet Deep Learning — Groupe 12

## Description
Ce projet implémente deux missions de deep learning :
- **Mission 1** : Classification d'images sur CIFAR-10 avec un CNN personnalisé
- **Mission 2** : Prédiction de séries temporelles sur le dataset Jena Climate avec un LSTM

## Structure
```
projet_deep_learning/
├── models/
│   ├── cnn_model.py       # Architecture CustomCNN
│   └── rnn_model.py       # Architecture CustomLSTM
├── utils/
│   ├── data_loader.py     # Chargement et prétraitement des données
│   └── visualize.py       # Visualisations
├── train.py               # Script d'entraînement
├── evaluate.py            # Script d'évaluation
├── requirements.txt       # Dépendances
└── README.md
```

## Installation
```bash
pip install -r requirements.txt
```

## Utilisation

### Entraînement CNN
```bash
python train.py --task cnn --epochs 100 --batch 64
```

### Entraînement LSTM
```bash
python train.py --task lstm --csv data/jena_climate/jena_climate_2009_2016.csv --target "T (degC)" --epochs 100 --batch 64
```

### Évaluation CNN
```bash
python evaluate.py --task cnn
```

### Évaluation LSTM
```bash
python evaluate.py --task lstm --csv data/jena_climate/jena_climate_2009_2016.csv --target "T (degC)"
```

## Résultats
| Modèle | Métrique | Résultat |
|--------|----------|----------|
| CNN (CIFAR-10) | Accuracy | 80.1% |
| LSTM (Jena Climate) | Val MSE | 0.001 |

## Membres du groupe 7
- Shin Dawn Santana
