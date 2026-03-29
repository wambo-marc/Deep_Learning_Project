# Projet — Deep Learning (TensorFlow / Keras)

> Dr. Noulapeu N. A. | ENSPD Douala | Niveau 3 SDIA

## Structure du projet

```
projet_deep_learning/
├── data/                    # Jeux de donnees bruts
├── models/
│   ├── cnn_model.py         # Classe CustomCNN (API Subclassing)
│   └── rnn_model.py         # Classe CustomLSTM (API Subclassing)
├── utils/
│   ├── data_loader.py       # Chargement + preprocessing (tf.data)
│   └── visualize.py         # Courbes, matrice de confusion, predictions
├── experiments/                 # Modeles sauvegardes + graphiques (genere auto)
├── train.py                 # Script d entrainement principal
├── evaluate.py              # Script d evaluation
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Mission 1 — CNN sur CIFAR-10

```bash
# Entrainement
python train.py --task cnn --epochs 50 --batch 64

# Evaluation
python evaluate.py --task cnn
```

## Mission 2 — LSTM Serie Temporelle


```bash
# Entrainement
python train.py --task lstm --csv projet_deep_learning/data/jena_climate/jena_climate_2009_2016.csv --target "T (degC)" --epochs 50

# Evaluation
python --task lstm --csv projet_deep_learning/data/jena_climate/jena_climate_2009_2016.csv --target "T (degC)" 
```

## Livrables generes automatiquement dans `projet_deep_learning/experiments`

| Fichier | Description |
|---|---|
| `best_cnn.keras` | Meilleurs poids CNN (ModelCheckpoint) |
| `best_lstm.keras` | Meilleurs poids LSTM (ModelCheckpoint) |
| `cnn_history.png` | Courbes Train/Val Loss + Accuracy |
| `lstm_history.png` | Courbes Train/Val Loss (MSE) |
| `cnn_confusion_matrix.png` | Matrice de confusion CIFAR-10 |
| `lstm_predictions.png` | Reelle vs Prediction (echelle originale) |
| `scaler.pkl` | MinMaxScaler serialise pour evaluate.py |
