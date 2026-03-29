
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
import os


# ─────────────────────────────────────────────────────────────────────────────
# MISSION 1 — CIFAR-10
# ─────────────────────────────────────────────────────────────────────────────

def load_cifar10(batch_size: int = 1000):
    
    base = os.path.join(os.path.dirname(__file__), "..", "data", "cifar10")

    # Chargement des .npy
    x_train = np.load(os.path.join(base, "train", "x_train.npy"))
    y_train = np.load(os.path.join(base, "train", "y_train.npy"))
    x_test  = np.load(os.path.join(base, "test",  "x_test.npy"))
    y_test  = np.load(os.path.join(base, "test",  "y_test.npy"))
   
    
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]


    # Pipeline tf.data pour l entrainement : shuffle + batch + prefetch
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(buffer_size=10_000, seed=42)
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    # Pipeline tf.data pour le test : batch + prefetch (pas de shuffle)
    test_ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(batch_size)
        .prefetch(AUTOTUNE)
    )

    print(f"[CIFAR-10] Train : {x_train.shape} | Test : {x_test.shape}")
    return train_ds, test_ds, class_names


# ─────────────────────────────────────────────────────────────────────────────
# MISSION 2 — SERIES TEMPORELLES
# ─────────────────────────────────────────────────────────────────────────────

def load_timeseries(csv_path: str, target_col: str, feature_cols: list | None = None):
    """
    Charge un fichier CSV de serie temporelle et normalise les donnees.

    Args:
        csv_path     : Chemin vers le fichier CSV.
        target_col   : Nom de la colonne cible a predire.
        feature_cols : Liste des colonnes features (None = toutes sauf la cible).

    Returns:
        data_scaled : numpy array normalise, shape (N, n_features).
        scaler      : MinMaxScaler ajuste sur les donnees d entrainement.
        feature_cols: Liste des noms de colonnes utilisees.
    """
    df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
    df.dropna(inplace=True)

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]

    # On place la colonne cible en derniere position pour la retrouver facilement
    cols_ordered = feature_cols + [target_col]
    df = df[cols_ordered]

    split = int(len(df) * 0.8)
    train_data = df.values[:split]
    test_data  = df.values[split:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_data)
    test_scaled  = scaler.transform(test_data)

    data_scaled = np.concatenate([train_scaled, test_scaled], axis=0)

    print(f"[TimeSeries] Colonnes : {cols_ordered}")
    print(f"[TimeSeries] Train: {train_scaled.shape} | Test: {test_scaled.shape}")
    return data_scaled, scaler, cols_ordered, split


def make_windows_dataset(data: np.ndarray, sequence_length: int,
                         batch_size: int , shuffle: bool = True, stride= None):
    """
    Transforme un tableau numpy en fenetres glissantes (X, y) via
    tf.keras.utils.timeseries_dataset_from_array.

    Chaque fenetre :
        X -> (sequence_length, n_features)  : les sequence_length pas de temps
        y -> scalaire                        : la valeur cible T+1 (derniere colonne)

    Args:
        data            : numpy array normalise, shape (N, n_features).
        sequence_length : Longueur de chaque fenetre.
        batch_size      : Taille du batch.
        shuffle         : Melanger les fenetres ou non.

    Returns:
        dataset : tf.data.Dataset de tuples (X, y).
    """
    # La cible est la derniere colonne (target_col), valeur a T+1
    targets = data[sequence_length::stride, -1]  # y = t+1

    dataset = tf.keras.utils.timeseries_dataset_from_array(
        data=data,
        targets=targets,
        sequence_length=sequence_length,
        sequence_stride=stride,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42,
    )
    return dataset
