"""
evaluate.py
-----------
Charge un modele sauvegarde et evalue ses performances.

Usage :
    python evaluate.py --task cnn
    python evaluate.py --task lstm --csv data/jena_climate/jena_climate_2009_2016.csv --target "T (degC)"
"""

import os
import argparse
import pickle
import numpy as np
import tensorflow as tf

from utils.data_loader import load_cifar10, load_timeseries, make_windows_dataset
from utils.visualize   import plot_confusion_matrix, plot_predictions_vs_real
from models.cnn_model import CustomCNN  
from models.rnn_model import CustomLSTM


def evaluate_cnn(model_path: str = "experiments/best_cnn.keras", batch_size: int = 1000):
    """
    Charge le meilleur CNN et calcule : accuracy, loss, matrice de confusion.
    """
    print("\n========== EVALUATION — CNN CIFAR-10 ==========")

    # 1. Donnees de test
    _, test_ds, class_names = load_cifar10(batch_size=batch_size)

    # 2. Chargement du modele sauvegarde
    model = tf.keras.models.load_model(model_path, custom_objects={"CustomCNN": CustomCNN})
    print(f"[Evaluate] Modele charge depuis : {model_path}")

    # 3. Evaluation globale
    loss, acc = model.evaluate(test_ds, verbose=1)
    print(f"\n[CNN] Test Loss     : {loss:.4f}")
    print(f"[CNN] Test Accuracy : {acc * 100:.2f}%")

    # 4. Predictions pour la matrice de confusion
    all_labels, all_preds = [], []
    for images, labels in test_ds:
        logits = model(images, training=False)
        preds  = tf.argmax(logits, axis=1).numpy()
        all_labels.extend(labels.numpy())
        all_preds.extend(preds)

    plot_confusion_matrix(
        y_true=np.array(all_labels),
        y_pred=np.array(all_preds),
        class_names=class_names,
        save_path="experiments/cnn_confusion_matrix.png",
    )


def evaluate_lstm(csv_path: str, target_col: str,
                  model_path: str = "experiments/best_lstm.keras",
                  scaler_path: str = "experiments/scaler.pkl",
                  stride: int = 50,
                  sequence_length: int = 50,
                  batch_size: int = 1000):
    """
    Charge le meilleur LSTM, predit sur le jeu de test et affiche
    la courbe reelle vs prediction (apres inverse_transform).
    """
    print("\n========== EVALUATION — LSTM Serie Temporelle ==========")

    # 1. Donnees
    data_scaled, scaler, cols, split = load_timeseries(csv_path, target_col)

    # Chargement du scaler sauvegarde (si disponible)
    if os.path.exists(scaler_path):
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        print(f"[Evaluate] Scaler charge depuis : {scaler_path}")

    test_data = data_scaled[split:]
    test_ds   = make_windows_dataset(test_data, sequence_length,
                                     batch_size=batch_size, shuffle=False)

    # 2. Chargement du modele
    model = tf.keras.models.load_model(model_path, custom_objects={"CustomLSTM": CustomLSTM})
    print(f"[Evaluate] Modele charge depuis : {model_path}")

    # 3. Predictions
    y_pred_scaled = model.predict(test_ds).flatten()

    # Reconstruction des vraies valeurs (denormalisation)
    n_features = data_scaled.shape[1]
    # y_true : valeurs reelles de la cible dans le test set
    y_true_scaled = test_data[sequence_length::stride, -1][:len(y_pred_scaled)]

    # inverse_transform sur la derniere colonne uniquement
    dummy = np.zeros((len(y_true_scaled), n_features))
    dummy[:, -1] = y_true_scaled
    y_true = scaler.inverse_transform(dummy)[:, -1]

    dummy[:, -1] = y_pred_scaled
    y_pred = scaler.inverse_transform(dummy)[:, -1]

    # 4. Visualisation
    plot_predictions_vs_real(
        y_real=y_true,
        y_pred=y_pred,
        title=f"LSTM — Prediction de '{target_col}'",
        ylabel=target_col,
        save_path="experiments/lstm_predictions.png",
    )

    mse = np.mean((y_true - y_pred) ** 2)
    print(f"\n[LSTM] MSE (echelle reelle) : {mse:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# Point d entree
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluation CNN ou LSTM")
    parser.add_argument("--task",   type=str, default="cnn",
                        choices=["cnn", "lstm"])
    parser.add_argument("--model",  type=str, default=None,
                        help="Chemin vers le modele .keras a charger")
    parser.add_argument("--csv",    type=str, default="data/jena_climate/jena_climate_2009_2016.csv")
    parser.add_argument("--target", type=str, default="target")
    parser.add_argument("--batch",  type=int, default=1000)
    args = parser.parse_args()

    if args.task == "cnn":
        model_path = args.model or "experiments/best_cnn.keras"
        evaluate_cnn(model_path=model_path, batch_size=args.batch)
    else:
        model_path = args.model or "experiments/best_lstm.keras"
        evaluate_lstm(
            csv_path=args.csv,
            target_col=args.target,
            model_path=model_path,
            batch_size=args.batch,
        )
