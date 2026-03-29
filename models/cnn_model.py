import tensorflow as tf
import keras
from typing import cast
from keras import layers 

@keras.saving.register_keras_serializable()
class CustomCNN(keras.Model):

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.4):
        super().__init__()

        
        self.augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ], name="data_augmentation")

        # Bloc Conv 1 : 32 filtres 3×3
        self.conv1 = layers.Conv2D(32, (3, 3), padding="same", activation="relu")
        self.bn1   = layers.BatchNormalization()
        self.pool1 = layers.MaxPooling2D((2, 2))

        # Bloc Conv 2 : 64 filtres 3×3
        self.conv2 = layers.Conv2D(64, (3, 3), padding="same", activation="relu")
        self.bn2   = layers.BatchNormalization()
        self.pool2 = layers.MaxPooling2D((2, 2))

        # Bloc Conv 3 : 128 filtres 3×3
        self.conv3 = layers.Conv2D(128, (3, 3), padding="same", activation="relu")
        self.bn3   = layers.BatchNormalization()
        self.pool3 = layers.MaxPooling2D((2, 2))

        # Classificateur final (MLP)
        self.flat       = layers.Flatten()
        self.dense1     = layers.Dense(256, activation="relu")
        self.dropout    = layers.Dropout(dropout_rate)
        self.classifier = layers.Dense(num_classes) 
        
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.num_classes,
            "dropout_rate": self.dropout_rate,
        })
        return config

    @classmethod
    def from_config(cls, config, custom_objects = None):
        config.pop("trainable", None)  # ✅ retire trainable avant de passer au __init__
        config.pop("dtype", None)      # ✅ retire dtype
        return cls(**config)

    def call(self, inputs, training: bool | None = None, mask=None):
        """
        Propagation avant.

        Args:
            inputs   : Batch images (B, 32, 32, 3), valeurs dans [0, 1].
            training : True pendant model.fit(), False pendant evaluate/predict.
        Returns:
            Logits (B, num_classes).
        """
        is_training: bool = training is True

        x = self.augmentation(inputs, training=is_training)

        x = self.pool1(self.bn1(self.conv1(x), training=is_training))
        x = self.pool2(self.bn2(self.conv2(x), training=is_training))
        x = self.pool3(self.bn3(self.conv3(x), training=is_training))

        x = self.flat(x)
        x = self.dense1(x)
        x = self.dropout(x, training=is_training)
        return self.classifier(x)  

    def build_graph(self, input_shape=(32, 32, 3)) -> "CustomCNN":
        self(keras.Input(shape=input_shape), training=False)
        return self


def build_cnn(num_classes: int = 10) -> CustomCNN:
    """Instancie et retourne un CustomCNN."""
    return cast(CustomCNN, CustomCNN(num_classes=num_classes))