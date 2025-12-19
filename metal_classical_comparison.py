import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

DATASET_PATH = Path("genres")
SAMPLE_RATE = 22050
N_MFCC = 40
HOP_LENGTH = 512

GENRE_1 = "classical"
GENRE_2 = "metal"


def get_first_audio_file(genre_path):
    files = list(genre_path.glob("*.wav"))
    if not files:
        files = list(genre_path.glob("*.au"))

    if not files:
        return None
    return files[0]


def plot_mfcc(genre_name, ax):
    genre_path = DATASET_PATH / genre_name

    if not genre_path.exists():
        print(f"ERROR: Folder '{genre_path.absolute()}' not found!")
        return False

    audio_file = get_first_audio_file(genre_path)

    if audio_file is None:
        print(f"ERROR: No .wav or .au files found in '{genre_path.absolute()}'!")
        return False

    print(f"Processing {genre_name}: {audio_file.name}...")

    try:
        y, sr = librosa.load(audio_file, sr=SAMPLE_RATE, duration=3.0)
    except Exception as e:
        print(f"File reading error: {e}")
        return False

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=HOP_LENGTH)
    mfcc_db = librosa.power_to_db(mfcc, ref=np.max)

    img = librosa.display.specshow(mfcc_db, x_axis='time', hop_length=HOP_LENGTH,
                                   cmap='magma', ax=ax)

    ax.set_title(f"{genre_name.capitalize()} MFCC Spectrogram", fontsize=14)
    ax.set_ylabel("MFCC Coefficients")
    ax.set_xlabel("Time (s)")
    return img


def main():
    print(f"Searching for dataset at: {DATASET_PATH.absolute()}")

    if not DATASET_PATH.exists():
        print("CRITICAL ERROR: 'genres' folder not found. Please place the script next to the dataset.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    result1 = plot_mfcc(GENRE_1, ax1)
    result2 = plot_mfcc(GENRE_2, ax2)

    if result1 and result2:
        fig.colorbar(result2, ax=[ax1, ax2], format="%+2.0f dB")
        plt.suptitle("Visual Comparison: MFCC Feature Extraction", fontsize=16, y=1.05)

        save_path = "mfcc_comparison.png"
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"\nSUCCESS! Plot saved as: {save_path}")
    else:
        print("\nProcess failed. Please check the error messages above.")


if __name__ == "__main__":
    main()
