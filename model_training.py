import numpy as np
import h5py
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime

import os
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = 2

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# pythonda her modülün gizli ismi vardır. __name__ o an çalışan dosyanın ismini tutar.
# eğer bu kodu main içinde çalıştırırsak logger'ın adı main olur.
# böylece log kayıtlarına bakınca hatanın hangi dosyadan geldiğini anlamış oluruz.

class MusicGenreClassifier:
    def __init__(self, input_shape= None, num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.genre_names = None

    def build_model(self, dropout_rate=0.3):

        logger.info("Building model architecture...")

        """
        Bu kısmı anlatıcaz. Modeli sequential kurmadık. 5
        """

        inputs = layers.Input(shape=self.input_shape, name='mfcc_input')

        x = layers.Conv2D(32, (3,3), activation='relu', padding='same',name='conv2d-1')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2,2), name='pool_1')(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.Conv2D(64, (3,3), activation='relu', padding='same', name='conv2d-2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling((2,2), name='pool_2')(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.Conv2D(128, (3,3), activation='relu', padding='same', name='conv2d-3')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling((2,2), name='pool_3')(x)
        x = layers.Dropout(dropout_rate)(x)

        shape = x.shape
        x = layers.Reshape((shape[1]*shape[2], shape[3]))(x)

        x = layers.LSTM(128, return_sequences=True, name='LSTM_1')(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.LSTM(64, return_sequences=False, name='LSTM_2')(x)
        x = layers.Dropout(dropout_rate)(x)

        x = layers.Dense(128, activation='relu', name='dense_1')(x)
        x = layers.Dropout(dropout_rate)(x)
        x = layers.Dense(64, activation='relu', name='lstm_2')(x)

        outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)

        self.model = models.Model(inputs=inputs, outputs=outputs, name='MusicGenreClassifier')

        logger.info("Model architecture created successfully.")
        return self.model

    def compile_model(self, learning_rate=0.001):

        optimizer=keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        logger.info(f"Model compiled with learning_rate={learning_rate}")
        logger.info("\nModel Summary: ")
        self.model.summary(print_fn=lambda  x: logger.info(x))

        def load_data(self, hdf5_path='processed_data.h5',
                      test_size=0.2, val_size=0.1, random_size=42
                      ):
            logger.info(f"Loading data from {hdf5_path}...")

            if not os.path.exists(hdf5_path):
                raise FileNotFoundError(
                    f"HDF5 file not found: {hdf5_path}\n"
                    f"Please run preprocessing first!"
                )

            with h5py.File(hdf5_path, 'r') as f:
                X = f['X_mfcc'][:]
                y = f['y_labels'][:]
                self.genre_names = [m.decode() for m in f['mappings'][:]]

            X = X[..., np.newaxis]

            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_size, stratify=y
            )

            val_size_adjusted = val_size / (1 - test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_size_adjusted,
                random_state=random_state, stratify=y_temp
            )

            logger.info(f"\nDataset split:")
            logger.info(f"Training: ")






