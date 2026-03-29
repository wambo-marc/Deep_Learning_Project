"""
train.py
--------
Script principal d'entrainement pour les deux missions.

Usage :
    python train.py --task cnn
    python train.py --task lstm --csv data/jena_climate/jena_climate_2009_2016.csv --target T (degC)
"""

import os
import argparse
import tensorflow as tf

from models.cnn_model  import build_cnn
from models.rnn_model  import build_lstm
from utils.data_loader import load_cifar10, load_timeseries, make_windows_dataset
from utils.visualize   import plot_training_history

# ─────────────────────────────────────────────────────────────────────────────
# Repertoire de sauvegarde
# ─────────────────────────────────────────────────────────────────────────────
path = os.path.join(os.getcwd(), "experiments")


def train_cnn(batch_size: int = 32, epochs: int = 100):
   
    print("\n========== MISSION 1 — CNN CIFAR-10 ==========")

    # 1. Donnees
    train_ds, test_ds, class_names = load_cifar10(batch_size=batch_size)

    # 2. Modele
    model = build_cnn(num_classes=10)
    
    # Affiche model.summary() apres build_graph
    model.build_graph(input_shape=(32, 32, 3))
    model.summary()

    # 3. Compilation
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-2),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    # 4. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath= os.path.join(path, "best_cnn.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1,
        ),
    ]

    # 5. Entrainement
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # 6. Visualisation
    plot_training_history(history,metric= "accuracy", save_path="experiments/cnn_history.png", task="cnn")
    print("\n[CNN] Modele sauvegarde -> experiments/best_cnn.keras")
    return model, history


def train_lstm(csv_path: str, target_col: str,
               sequence_length: int = 50,
               batch_size: int = 64,
               epochs: int = 100):
    
    
    
   
    print("\n========== MISSION 2 — LSTM Serie Temporelle ==========")

    # 1. Donnees
    data_scaled, scaler, cols, split = load_timeseries(csv_path, target_col)
    n_features = data_scaled.shape[1]

    train_data = data_scaled[:split]
    test_data  = data_scaled[split:]

    train_ds = make_windows_dataset(train_data,  sequence_length, batch_size, shuffle=True, stride = 6)
    test_ds  = make_windows_dataset(test_data,  sequence_length, batch_size, shuffle=False, stride = 6)

    # 2. Modele
    model = build_lstm(output_size=1)
    model.build_graph(sequence_length, n_features)
    model.summary()

    # 3. Compilation (MSE comme perte et metrique)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mse"],
    )

    # 4. Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath= os.path.join(path, "best_lstm.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1,
        ),
    ]

    # 5. Entrainement
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # 6. Visualisation
    plot_training_history(history, metric= "mse", save_path="experiments/lstm_history.png", task = "lstm")
    print("\n[LSTM] Modele sauvegarde -> experiments/best_lstm.keras")

    # Sauvegarde du scaler pour evaluate.py
    import pickle
    with open("experiments/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    return model, history, scaler, data_scaled, split, sequence_length


# ─────────────────────────────────────────────────────────────────────────────
# Point d'entree
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrainement CNN ou LSTM")
    parser.add_argument("--task",   type=str, default="cnn",
                        choices=["cnn", "lstm"], help="Mission a executer")
    parser.add_argument("--csv", type=str, default= "data/jena_climate/jena_climate_2009_2016.csv",
                        help="(LSTM) Chemin vers le fichier CSV")
    parser.add_argument("--target", type=str, default="target",
                        help="(LSTM) Nom de la colonne cible")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch",  type=int, default=32)
    args = parser.parse_args()

    if args.task == "cnn":
        train_cnn(batch_size=args.batch, epochs=args.epochs)
    else:
        train_lstm(
            csv_path=args.csv,
            target_col=args.target,
            epochs=args.epochs,
            batch_size=args.batch,
        )
