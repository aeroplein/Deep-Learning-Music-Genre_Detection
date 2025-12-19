import numpy as np
import h5py
import tensorflow as tf
from tensorflow import keras

# Avoid direct 'tensorflow.keras' imports to satisfy some linters; use the already imported 'keras' object.
layers = keras.layers
models = keras.models
callbacks = keras.callbacks
# Yeni EKLEME: L2 Düzenlileştirmeyi import ediyoruz (use keras.regularizers)
l2 = keras.regularizers.l2
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import logging

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MusicGenreClassifier:

    def __init__(self, input_shape=None, num_classes=10):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        self.genre_names = None

    def build_model(self, dropout_rate=0.4): # <<< Varsayılan 0.4

        logger.info("Building model architecture...")

        # L2 Düzenlileştirmeyi kullanmak için gerekli import'un dosya başında olduğundan emin olun!
        # 'l2' linter-safe alias is defined at module level as: l2 = keras.regularizers.l2

        inputs = layers.Input(shape=self.input_shape, name='mfcc_input')

        # CONV 1 + L2
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                          kernel_regularizer=l2(0.0001),
                          name='conv2d_1')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), name='pool_1')(x)
        x = layers.Dropout(dropout_rate)(x)

        # CONV 2 + L2
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                          kernel_regularizer=l2(0.0001),
                          name='conv2d_2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), name='pool_2')(x)
        x = layers.Dropout(dropout_rate)(x)

        # CONV 3 + L2
        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same',
                          kernel_regularizer=l2(0.0001),
                          name='conv2d_3')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2), name='pool_3')(x)
        x = layers.Dropout(dropout_rate)(x)

        shape = x.shape
        x = layers.Reshape((shape[1] * shape[2], shape[3]))(x)

        # LSTM 1 (GPU Hızlandırması için dropout/recurrent_dropout KALDIRILDI)
        x = layers.LSTM(128, return_sequences=True, name='lstm_1')(x)

        # LSTM 2 (GPU Hızlandırması için dropout/recurrent_dropout KALDIRILDI)
        x = layers.LSTM(64, return_sequences=False, name='lstm_2')(x)

        # DENSE 1 + L2 + Yüksek Dropout
        x = layers.Dense(128, activation='relu',
                         kernel_regularizer=l2(0.001),
                         name='dense_1')(x)
        x = layers.Dropout(0.5)(x)

        # DENSE 2 + L2
        x = layers.Dense(64, activation='relu',
                         kernel_regularizer=l2(0.001),
                         name='dense_2')(x)

        outputs = layers.Dense(self.num_classes, activation='softmax',
                               name='output')(x)

        self.model = models.Model(inputs=inputs, outputs=outputs,
                                  name='MusicGenreClassifier')

        logger.info("Model architecture created successfully")
        return self.model

    def compile_model(self, learning_rate=0.001):

        optimizer = keras.optimizers.Adam(learning_rate=learning_rate)

        self.model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        logger.info(f"Model compiled with learning_rate={learning_rate}")
        logger.info("\nModel Summary:")
        self.model.summary(print_fn=lambda x: logger.info(x))

    def load_data(self, hdf5_path='processed_data.h5',
                  test_size=0.2, val_size=0.1, random_state=42):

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
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted,
            random_state=random_state, stratify=y_temp
        )

        logger.info(f"\nDataset split:")
        logger.info(f"  Training:   {X_train.shape[0]:>5} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"  Validation: {X_val.shape[0]:>5} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"  Test:       {X_test.shape[0]:>5} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
        logger.info(f"\nGenres ({len(self.genre_names)}): {', '.join(self.genre_names)}")

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def create_callbacks(self, model_name='music_genre_model'):

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        checkpoint_cb = callbacks.ModelCheckpoint(
            f'{model_name}_best.h5', # file name, it writes down those weigths
            monitor='val_accuracy', #
            save_best_only=True,
            mode='max',
            verbose=1
        )

        early_stop_cb = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=8, # <<< DEĞİŞİKLİK: 15 yerine 8
            restore_best_weights=True,
            verbose=1
        )

        reduce_lr_cb = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )

        log_dir = f'logs/{model_name}_{timestamp}'
        os.makedirs(log_dir, exist_ok=True)
        tensorboard_cb = callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        )

        logger.info(f"TensorBoard logs: {log_dir}")
        logger.info(f"View with: tensorboard --logdir={log_dir}")

        return [checkpoint_cb, early_stop_cb, reduce_lr_cb, tensorboard_cb]

    def train(self, train_data, val_data, epochs=100, batch_size=32):

        X_train, y_train = train_data
        X_val, y_val = val_data

        logger.info(f"\n{'='*60}")
        logger.info(f"STARTING TRAINING")
        logger.info(f"{'='*60}")
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Batch size: {batch_size}")
        logger.info(f"Training samples: {len(X_train)}")
        logger.info(f"Steps per epoch: {len(X_train) // batch_size}")

        callback_list = self.create_callbacks()

        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callback_list,
            verbose=1
        )

        """
        
        """

        logger.info(f"\n{'='*60}")
        logger.info("TRAINING COMPLETED")
        logger.info(f"{'='*60}")

        return self.history

    def evaluate(self, test_data):

        X_test, y_test = test_data

        logger.info(f"\n{'='*60}")
        logger.info("EVALUATING ON TEST SET")
        logger.info(f"{'='*60}")

        test_loss, test_accuracy = self.model.evaluate(X_test, y_test, verbose=0)

        logger.info(f"\nTest Results:")
        logger.info(f"  Loss:     {test_loss:.4f}")
        logger.info(f"  Accuracy: {test_accuracy*100:.2f}%")

        y_pred = np.argmax(self.model.predict(X_test, verbose=0), axis=1)

        return test_accuracy, y_pred, y_test

    def plot_training_history(self, save_path='training_history.png'):

        if self.history is None:
            logger.warning("No training history available!")
            return

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        epochs_range = range(1, len(self.history.history['accuracy']) + 1)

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
        axes[1].legend(loc='upper right')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Training history saved to {save_path}")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, save_path='confusion_matrix.png'):

        from sklearn.metrics import confusion_matrix, classification_report

        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.genre_names,
                    yticklabels=self.genre_names,
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix - Music Genre Classification',
                  fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
        plt.close()

        logger.info("\nClassification Report:")
        report = classification_report(y_true, y_pred, target_names=self.genre_names)
        logger.info("\n" + report)

    def save_model(self, filepath='music_genre_model_final.h5'):
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")

    def load_model(self, filepath):
        self.model = keras.models.load_model(filepath)
        logger.info(f"Model loaded from {filepath}")


def main():
    logger.info("="*60)
    logger.info("MUSIC GENRE CLASSIFICATION - CNN-LSTM MODEL")
    logger.info("="*60)


    classifier = MusicGenreClassifier(num_classes=10)


    logger.info("\nSTEP 1: Loading dataset to determine input shape...")

    train_data, val_data, test_data = classifier.load_data(
        hdf5_path='processed_data.h5',
        test_size=0.2,
        val_size=0.1
    )


    X_train, y_train = train_data

    detected_input_shape = X_train.shape[1:]

    logger.info(f"Detected input shape from data: {detected_input_shape}")


    classifier.input_shape = detected_input_shape


    logger.info("\nSTEP 2: Building model with detected shape...")
    classifier.build_model(dropout_rate=0.4) # <<< DEĞİŞİKLİK: 0.4 olarak ayarlandı
    classifier.compile_model(learning_rate=0.001)


    logger.info("\nSTEP 3: Training model...")
    classifier.train(
        train_data=train_data,
        val_data=val_data,
        epochs=100,
        batch_size=32
    )


    logger.info("\nSTEP 4: Evaluating model...")
    test_acc, y_pred, y_test = classifier.evaluate(test_data)

    logger.info("\nSTEP 5: Generating visualizations...")
    classifier.plot_training_history('training_history.png')
    classifier.plot_confusion_matrix(y_test, y_pred, 'confusion_matrix.png')

    logger.info("\nSTEP 6: Saving final model...")
    classifier.save_model('music_genre_model_final.h5')

    logger.info("\n" + "="*60)
    logger.info(f"TRAINING COMPLETED SUCCESSFULLY!")
    logger.info(f"Final Test Accuracy: {test_acc*100:.2f}%")
    logger.info("="*60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n\nTraining interrupted by user")
    except Exception as e:
        logger.error(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
        raise