
import tensorflow as tf
from typing import cast
import keras
from keras import layers

@keras.saving.register_keras_serializable()
class CustomLSTM(keras.Model):

    def __init__(self, output_size: int = 1, dropout_rate: float = 0.3):
    
        super().__init__()
        self.output_size = output_size
        self.dropout_rate = dropout_rate

        # Couche LSTM 1 : retourne toute la sequence pour alimenter le LSTM 2
        self.lstm1   = layers.LSTM(128, return_sequences=True, stateful=False)

        # Couche LSTM 2 : retourne uniquement le dernier etat cache (return_sequences=False)
        self.lstm2   = layers.LSTM(64, return_sequences=False, stateful=False)

        # Couche Dense intermediaire
        self.dense1  = layers.Dense(32, activation="relu")
        self.dropout = layers.Dropout(dropout_rate)

        self.fc_out  = layers.Dense(output_size)
        
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_classes": self.output_size,
            "dropout_rate": self.dropout_rate,
        })
        return config

    @classmethod
    def from_config(cls, config, custom_objects = None):
        config.pop("trainable", None)  # ✅ retire trainable avant de passer au __init__
        config.pop("dtype", None)      # ✅ retire dtype
        return cls(**config)

    def call(self, inputs, training: bool | None = None ):
    
        is_training: bool = training is True

        x = self.lstm1(inputs)
        x = self.lstm2(x)
        x = self.dense1(x)
        x = self.dropout(x, training=is_training)
        return self.fc_out(x)

    def build_graph(self, sequence_length: int, n_features: int) -> "CustomLSTM":
        self(keras.Input(shape=(sequence_length, n_features)), training=False)
        return self


def build_lstm(output_size: int = 1, dropout_rate: float = 0.3) -> "CustomLSTM":
    return cast(CustomLSTM, CustomLSTM(output_size=output_size, dropout_rate=dropout_rate))