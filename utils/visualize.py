

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from typing import Optional


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def plot_training_history(
    history,
    metric: str | None = None,
    save_path: Optional[str] = None,
    task: str | None = None
) -> None:
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # --- Courbe de perte ---
    axes[0].plot(history.history["loss"],     label="Train Loss",      linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Validation Loss", linewidth=2,
                 linestyle="--")
    axes[0].set_title("Courbe de perte (Loss)")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Ligne verticale indiquant la meilleure époque
    best_epoch = int(np.argmin(history.history["val_loss"]))
    axes[0].axvline(x=best_epoch, color="red", linestyle=":", linewidth=1.5,
                    label=f"Meilleure époque ({best_epoch})")
    axes[0].legend()

    # --- Courbe de la métrique (accuracy ou MSE) ---
    if metric in history.history:
        axes[1].plot(history.history[metric],         label=f"Train {metric}",      linewidth=2)
        axes[1].plot(history.history[f"val_{metric}"], label=f"Validation {metric}", linewidth=2,
                     linestyle="--")
        axes[1].set_title(f"Courbe de {metric}")
        axes[1].set_xlabel("Époque")
        axes[1].set_ylabel(metric)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, f"Métrique '{metric}' non trouvée.",
                     ha="center", va="center", fontsize=12)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualisation] Graphique sauvegardé → {save_path}")

    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names=CIFAR10_CLASSES,
    save_path: Optional[str] = None,
) -> None:

    
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, colorbar=True, cmap="Blues", xticks_rotation=45)
    ax.set_title("Matrice de Confusion — CIFAR-10")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualisation] Matrice sauvegardée → {save_path}")

    plt.show()


def plot_predictions_vs_real(
    y_real: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Prédictions vs Valeurs Réelles",
    xlabel: str = "Pas de temps",
    ylabel: str = "Valeur",
    n_display: int = 200,
    save_path: Optional[str] = None,
) -> None:
  
    # Tronquer si nécessaire pour la lisibilité
    y_real = np.array(y_real).flatten()[:n_display]
    y_pred = np.array(y_pred).flatten()[:n_display]

    plt.figure(figsize=(14, 5))
    plt.plot(y_real, label="Valeurs réelles",   color="steelblue",  linewidth=2)
    plt.plot(y_pred, label="Prédictions LSTM",  color="orangered",  linewidth=1.5,
             linestyle="--")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualisation] Graphique sauvegardé → {save_path}")

    plt.show()
