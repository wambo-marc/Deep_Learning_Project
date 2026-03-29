
import sys

# ============================================================ #
#  Couleurs terminal
# ============================================================ #
OK   = "\033[92m✅\033[0m"
FAIL = "\033[91m❌\033[0m"
INFO = "\033[94mℹ️ \033[0m"

print("\n" + "="*55)
print("   VÉRIFICATION DE L'ENVIRONNEMENT — Deep Learning")
print("="*55)

errors = []

# ------------------------------------------------------------ #
#  1. Python
# ------------------------------------------------------------ #
major, minor = sys.version_info.major, sys.version_info.minor
if major == 3 and minor == 10:
    print(f"{OK}  Python {sys.version_info.major}.{sys.version_info.minor} — OK")
else:
    print(f"{FAIL}  Python {major}.{minor} — PROBLÈME (3.10 requis pour TF 2.13)")
    errors.append("python")

# ------------------------------------------------------------ #
#  2. TensorFlow
# ------------------------------------------------------------ #
try:
    import tensorflow as tf
    version = tf.__version__
    if version.startswith("2.13"):
        print(f"{OK}  TensorFlow {version} — OK")
    else:
        print(f"{INFO}  TensorFlow {version} — version différente de 2.13 (peut fonctionner)")

    # Vérifier Keras accessible
    from tensorflow import keras
    print(f"{OK}  Keras accessible via tf.keras — OK")

except ImportError as e:
    print(f"{FAIL}  TensorFlow — NON INSTALLÉ ({e})")
    errors.append("tensorflow")

# ------------------------------------------------------------ #
#  3. GPU (WSL2 + NVIDIA)
# ------------------------------------------------------------ #
try:
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"{OK}  GPU détecté ({len(gpus)}) : {[g.name for g in gpus]}")
        print(f"{OK}  Mémoire GPU dynamique activée (évite les OOM)")

        # Afficher les détails CUDA
        print(f"{INFO}  Build TF : {tf.sysconfig.get_build_info().get('cuda_version', 'N/A')}")
        print(f"{INFO}  cuDNN    : {tf.sysconfig.get_build_info().get('cudnn_version', 'N/A')}")
    else:
        print(f"{FAIL}  Aucun GPU détecté.")
        print(f"      → Vérifie que le driver NVIDIA Windows est à jour.")
        print(f"      → Dans WSL2, lance : nvidia-smi")
        print(f"      → Si nvidia-smi fonctionne mais TF ne voit pas le GPU,")
        print(f"        relance : pip install tensorflow[and-cuda]==2.13.0")
except Exception as e:
    print(f"{FAIL}  Vérification GPU échouée : {e}")

# ------------------------------------------------------------ #
#  4. NumPy
# ------------------------------------------------------------ #
try:
    import numpy as np
    version = np.__version__
    major_v = int(version.split(".")[0])
    if major_v == 1:
        print(f"{OK}  NumPy {version} — OK")
    else:
        print(f"{FAIL}  NumPy {version} — PROBLÈME (numpy 2.x incompatible avec TF 2.13)")
        errors.append("numpy")
except ImportError:
    print(f"{FAIL}  NumPy — NON INSTALLÉ")
    errors.append("numpy")

# ------------------------------------------------------------ #
#  5. Scikit-learn
# ------------------------------------------------------------ #
try:
    import sklearn
    print(f"{OK}  Scikit-learn {sklearn.__version__} — OK")
    from sklearn.preprocessing import MinMaxScaler
    print(f"{OK}  MinMaxScaler importable — OK")
except ImportError:
    print(f"{FAIL}  Scikit-learn — NON INSTALLÉ")
    errors.append("scikit-learn")

# ------------------------------------------------------------ #
#  6. Matplotlib
# ------------------------------------------------------------ #
try:
    import matplotlib
    print(f"{OK}  Matplotlib {matplotlib.__version__} — OK")
except ImportError:
    print(f"{FAIL}  Matplotlib — NON INSTALLÉ")
    errors.append("matplotlib")

# ------------------------------------------------------------ #
#  7. Pandas
# ------------------------------------------------------------ #
try:
    import pandas as pd
    print(f"{OK}  Pandas {pd.__version__} — OK")
except ImportError:
    print(f"{FAIL}  Pandas — NON INSTALLÉ")
    errors.append("pandas")

# ------------------------------------------------------------ #
#  8. Test rapide TF — passage avant sur un tenseur
# ------------------------------------------------------------ #
try:
    import tensorflow as tf
    import numpy as np

    x = tf.constant(np.random.rand(4, 10).astype("float32"))
    dense = tf.keras.layers.Dense(5)
    y = dense(x)
    assert y.shape == (4, 5)
    print(f"{OK}  Test passage avant Dense(5) sur shape (4,10) → (4,5) — OK")
except Exception as e:
    print(f"{FAIL}  Test TF échoué : {e}")
    errors.append("test_tf")

# ------------------------------------------------------------ #
#  Résumé
# ------------------------------------------------------------ #
print("\n" + "="*55)
if not errors:
    print(f"{OK}  Environnement prêt. Tu peux lancer train.py !")
else:
    print(f"{FAIL}  Problèmes détectés sur : {', '.join(errors)}")
    print("   Consulte le README ou relis environment.yml")
print("="*55 + "\n")
