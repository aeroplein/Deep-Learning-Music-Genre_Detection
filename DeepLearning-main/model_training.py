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
    def load_data(self,hdf5_path="processed_data.h5",
        test_size=0.2,val_size=0.1,random_state=42):

        logger.info(f'loading data from {hdf5_path}...')

        if not os.path.exists(hdf5_path):
            raise FileNotFoundError(
                f"HDF5 file not found:{hdf5_path}\n"
                f"Please run preprocessing first!"

            )

        with h5py.File(hdf5_path,'r') as f:
            X= f['X_mfcc'][:]
            y= f['y_labels'][:]
            self.genre_names = [m.decode() for m in f['mappings'][:]]

        X=X[...,np.newaxis]


        X_temp, X_test, y_temp, y_test=train_test_split(
                   X, y, test_size=test_size, random_state=random_state, stratify=y
        )


        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
                    X_temp, y_temp, test_size=val_size_adjusted,
              random_state=random_state, stratify=y_temp
        )


        logger.info(f"\nDataset split:")
        logger.info(f"   Training:    {X_train.shape[0]:>5} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"   Validation:  {X_val.shape[0]:>5} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"   Test:        {X_test.shape[0]:>5} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"\nGenres  ({len(self.genre_names)}):  {', '.join(self.genre_names)}")

        return (X_train, y_train),  (X_val, y_val), (X_test, y_test)
    def create_callbacks(self,model_name='music_genre_model'):

        timestamp= datetime.now().strftime("%Y%m%d_%H%M%S")

        checkpoint_cb= callbacks.ModelCheckpoint(
            f'{model_name}_best.h5',
            monitor='value_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1

        )

        early_stop_cb= callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        )


        reduce_lr_cb= callbacks.ReduceLR0nPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbosa=1

        )


        log_dir= f'logs/{model_name}_{timestamp}'
        os.makedirs(log_dir,exist_ok=True)
        tensorboard_cb= callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        )

        logger.info(f"TensorBoard logs: {log_dir}")
        logger.info(f"View with: tensorboard --logdir={log_dir}")

        return [checkpoint_cb, early_stop_cb, reduce_lr_cb, tensorboard_cb]

    def train(self, train_data, val_data, epochs=100, batch_size=32):

        X_train, y_train = train_data
        X_val, y_val = val_data


        logger.info=(f"\n{'='*60}")
        logger.info=(f"STARTING TRAINING")
        logger.info=(f"{'='*60}")
        logger.info=(f"Epochs: {epochs}")
        logger.info=(f"Batch size: {batch_size}")
        logger.info=(f"Training samples: {len(X_train)}")
        logger.info=(f"Steps per epoch:  {len(X_train) // batch_size}")


        callback_list= self.create_callbacks()


        self.history= self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1

        )

        logger.info=(f"\n{'='*60}")
        logger.info=("TRAINING COMPLETED")
        logger.info=(f"{'='*60}")

        return self.history

    def evaluate(self, test_data):

        X_test, y_test = test_data

        logger.info=(f"\n{'='*60}")
        logger.info=("EVALUATING ON TEST SET")
        logger.info=(f"{'='*60}")

        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)


        logger.info=(f"\nTest Results:")
        logger.info=(f"   Loss:    {test_loss:.4f}")
        logger.info=(f"   Accuracy: {test_accuracy*100:.2f}%")


        y_pred = np.argmax(self.model.predict(X_test, verbose=0), axis=1)

        return test_accuracy, y_pred, y_test

    def plot_trainig_history(self, save_path='training_history.png'):

        if self.history is None:
            logger.warning("No training history available!")
            return

        fig, axes= plt.subplots(1, 2, figsize=(14,5))

        epochs_range= range(1, len(self.history.history['accuracy'])+1)

        axes[0].plot(epochs_range, self.history.history['accuracy'],
                     label='Train', linewidth=2, marker='o', markersize=3)
        axes[0].plot(epochs_range, self.history.history['val_accuracy'],
                     label='Validation', linewidth=2, marker='s', markersize=3)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=11)
        axes[0].set_ylabel('Accuracy', fontsize=11)
        axes[0].legend(loc='lower right')
        axes[0].grid(True, alpha=0.3)


        axes[1].plot(epochs_range, self.history.history['loss'],
                     label='Train', linewidth=2, marker='o', markersize=3)
        axes[1].plot(epochs_range, self.history.history['val_loss'],
                     label='Validation', linewidth=2, marker='s', markersize=3)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=11)
        axes[1].set_ylabel('Loss', fontsize=11)
        axes[1].set_legend(loc='upper right')
        axes[1].set_grid(True, alpha=0.3)


        plt.tight_layout()
        plt.savefig(save_path,dpi=150, box_inches='tight')
        logger.info=(f"Training history saved to {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, save_path='confusion_matrix.png'):

         from sklearn.metrics import confusion_matrix, classification_report

         cm = confusion_matrix(y_true, y_pred)

         plt.figure(figsize=(12,10))
         sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=self.genre_names,
                     yticklabels=self.genre_names,
                     cbar_kws={'label': 'Count'})
         plt.title('Confusion Matrix - Music Genre Classification ' ,
                   fontsize=16, fontweight='bold', pad=20)
         plt.ylabel('True Label', fontsize=12)
         plt.xlabel('Predicted Label', fontsoze=12)
         plt.xticks(rotation=45, ha='right')
         plt.yticks(rotation=0)
         plt.tight_layout()
         plt.savefig(save_path, dpi=150, bbox_inches='tight')
         logger.info=(f"Confusion matrix saved to {save_path}")
         plt.close()


         logger.info=("\nClassification Report:")
         report = classification_report(y_true, y_pred, target_names=self.genre_names)
         logger.info=("\n" + report)


    def save_model(self,filepath='music_genre_model_final.h5'):
        self.model.save(filepath)
        logger.info=(f"Model saved to {filepath}")


    def load_model(self,filepath):
        self.model = keras.models.load_model(filepath)
        logger.info=(f"Model loaded from {filepath}")





















