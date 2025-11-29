import os

import librosa
import numpy as np
import h5py
import warnings
from pathlib import Path
from typing import Tuple, List
from tqdm import tqdm
import logging
import math

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
    # asctime logun atıldığı zaman,
    # levelname log seviyesinin adı, INFO, ERROR, WARNING
    # message bizim yazdığımız mesaj: server started gibi.
)
logger = logging.getLogger(__name__)  # bu dosyaya özel bir logger oluşur, logger'ın adı bu dosyanın adı olsun.
# böylece logların hangi dosyadan geldiğini biliriz.
# her dosya farklı logger kullanır. utils, main, handlers.auth gibi

"""
pathlib modülü ve iterdir() metodu bize belirtilen bir klasörün içindeki tğm dosyaları ve alt klasörleeri getirir.
bir liste değil, iterator döndürür. bu yüzden for ile gezmemiz gerekir. 
for item in target_file.iterdir():
    if item.is_dir():
    elif og.is_file()itera
"""

DATASET_PATH = "genres"  # HAM VERİLERİN OLDUĞU KLASÖR
HDF5_PATH = "processed_data.h5"  # BİNLERCE SES DOSYASINI TEK TEK OKUYUP İŞLEMEK ZOR. YAVAŞ. BİZ BUU İŞLEYİP TEK SEFERDE
# DEVASA BİR DOSYANIN İÇİNE .H5 ATİP DÜZENLİ BİR ŞEKİLDE PAKETLİCEZ.
SAMPLE_RATE = 22050  # sesin her saniyesinde 22050 tane nokta kaydediyoruz.
DURATION_SEC = 30  # veri setinde 30 saniyelik parçalar var.
SEGMENT_DURATION_SEC = 3  # 1000 şarkı az. 30/3 10. her şarkıdan 10 eğitim verisi çıkar. veri seti 1000*10 10000 olacak.
# BİR SES DOSYASINDAN 10 TANE SEGMENT ELDE EDERİZ.

N_MFCC = 40  # fft bize çok fazla frekans bilgisi verir. bu çok fazla.
"""
mfcc ile insan kulağının duyduğu şekli taklit ederek sesi en iyi tanımlayan 40 temel özelliği, katsayıyı çıkarır. asıl 
vereceğimiz input budur.
"""
N_FFT = 2048  # pencere boyutu. bütün şarkıya aynı anda bakamayız. küçük bir pencereden bakarız. her seferinde 2048 adet
# ses noktasını sample alıp burada hangi notalar frekanslar var diye analiz ederiz.
# Bir videoyu durdurup bir kareye bakmak gibi.
HOP_LENGTH = 512  # pencereyi sesin üzerinde ne kadar kaydıracağımız.
"""
2048e baktık, sonra pencereyi 512 sağa kaydırdık. 
512<2048. pencereler o0verlap yapar. ses akışındaki detayları kaçırmamsk için. 
"""

CHUNK_SIZE = 100  # parça boyutu yani veri işlerken pc ram şişmesin diye dosyalari 100er 100er işleyip kaydedicez.
VALID_EXTENSIONS = {'.wav', '.au'}  # set


class GTZANPreprocessor:
    def __init__(self, dataset_path: str, hdf5_path: str, sample_rate: int = 22050,
                 segment_duration: int = 3, n_mfcc: int = 40, n_fft: int = 2048, hop_length: int = 512
                 ):
        self.dataset_path = Path(dataset_path)
        self.hdf5_path = Path(hdf5_path)
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

        """
        bir segmentte kaç veri noktası var (sample) 22050*3 =66150
        bilgisayar 3 snlik sesi zaman olarak değil de sayı dizisi olarak tutuyor gibi düşün.
        """
        self.samples_per_segment = int(segment_duration * sample_rate)  # saniyede gelen sample sayısı ve
        # sampleın durationı
        self.num_segments = int(DURATION_SEC / segment_duration)
        # mfcc matrisinin genişliği ka. olacak
        # bu hdf5 dosyasında yer ayırmak için lazim
        """
        sesi matrise çevircez mfcc. matris yüksekliği 40, genişliği hop_length belirler.
        genişlik yani frame sayısı = toplam nokta sayısı 66k/adım aralığı 
        matrisin sütun sayısını hesapladık yani.
        """
        self.expected_mfcc_frames = 1 + math.floor((self.samples_per_segment - self.n_fft) / self.hop_length)

        # bunlar istatistik tutmak için sayaç
        self.stats = {
            'processed': 0,
            'skipped': 0,
            'errors': 0
        }

    def dataset_path_validation(self) -> bool:
        """

        :return:
        """
        if not self.dataset_path.exists():
            logger.error(f"Dataset path not found: {self.dataset_path}")
            return False

        genres = [d for d in self.dataset_path.iterdir() if d.is_dir()]
        if not genres:
            logger.error("No folders found for genre in dataset path.")
            return False

        logger.info(f"Found {len(genres)} genre folders.")
        return True

    def _get_audio_files(self, genre_path: Path) -> List[Path]:
        """
        gets the audio files in the given genre path.
        :param genre_path: genre paths
        :return: returns the audio files
        """
        return [f for f in genre_path.iterdir() if f.suffix.lower() in VALID_EXTENSIONS]

    def load_audio_files(self, file_path: Path) -> Tuple[np.ndarray, bool]:
        """

        :param file_path: the file path we are going to work with.
        :return: a tuple with np array and boolean. the array is the sound data, bool for whether it is successul or not.
        """
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # signal ses verimiz.
                # load bize bir tuple döner. ilk eleman ses verisi, ikincisi de sample rate. o yüzden sadece veriyi
                # almak için saöple rate'i aldığımız kısmı kesiyoıruz.
                #librosa şu şekilde döner: (ses_verisi, hız)
                signal, _ = librosa.load(file_path, sr=self.sample_rate, mono=True)  # mono ayarı tek kanaldan gelir.
                # bütün sesler tek kanaldan gelir. stereo iki kanaldan verirç 2 satırlı bir liste olarak döner. matris gibi.

            expected_samples_in_a_song = self.sample_rate * DURATION_SEC  # bir şarkıda kaç sample noktasu var
            if len(signal) < expected_samples_in_a_song * 0.95:  # we have 5% tolerance. if we somehow lost the 5% of
                # the song file, we can tolerate it. len(signal) how many points in a song.
                logger.warning(f"File too short: {file_path.name}")
                return None, False

            return signal, True

        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {str(e)}")
            return None, False

    def mfcc(self, segment: np.ndarray) -> np.ndarray:
        """

        :param segment: is the segment of the songs, 3 sec segments
        :return: returns the mfcc, the processed song.
        """
        mfcc = librosa.feature.mfcc(
            y=segment,  # which segment we are gonna process
            sr=self.sample_rate,  # which rate: 22050
            n_mfcc=self.n_mfcc,  # how many features we are going to take into account
            hop_length=self.hop_length
        )  # we are going to have an output like (40, 129) or (40, 130) matrix.
        if mfcc.shape[1] != self.expected_mfcc_frames:
            mfcc = librosa.util.fix_length(mfcc, size=self.expected_mfcc_frames,
                                           axis=1)  # padding, adds the seconds lacking
            # cropping, crops the
            # 1.eksen çünkü zaman ekseni üzerinde oynamak istiyoruz.
        return mfcc

    def process_file(self, file_path: Path, label: int) -> Tuple[List[np.ndarray], List[int]]:
        """

        :param file_path: audio file to be processed
        :param label: label of the genre
        :return: the signal and the label of the signal is return after processing
        """
        signal, success = self.load_audio_files(file_path)
        if not success:
            self.stats['errors'] += 1  # hata sayacını arttır.
            return [], []
        mfccs = []
        labels = []

        for s in range(self.num_segments):
            start = s * self.samples_per_segment
            end = start + self.samples_per_segment
            segment = signal[start:end]

            if len(segment) < self.samples_per_segment:
                self.stats['skipped'] += 1
                continue

            mfcc = self.mfcc(segment)
            mfccs.append(mfcc)
            labels.append(label)
            self.stats['processed'] += 1
        return mfccs, labels

    def write_batch_to_hdf5(self, f: h5py.File, mfccs: List[np.ndarray],
                            labels: List[int]
                            ):

        """

        :param f: hdf5 file to be written on
        :param mfccs:the processed song signal
        :param labels: labels of the songs
        :return:
        """

        if not mfccs:  # eğer gelen segment listesi boşsa fonksiyon hiçbir şey yapmaz.
            return

        """
        Datasetleri çekiyoruz.
        """
        X = f['X_mfcc']
        y = f['y_labels']

        batch_size = len(mfccs)  # ekleyeceğimiz yeni veri sayısı
        current_size = X.shape[0]  # diskte kayıtlı veri sayısı
        new_size = current_size + batch_size  # işlem sonrası toplam satır sayısı

        """
        diske yazacağımız verinin hangi indexten başlayıp hangi indekste biteceğini 
        hesaplamak için matematiksel hazırlık yapıyoruz. Her seferinde yeni veri ekleyeceğimiz için resize ile 
        büyütüyoruz. Satır sayısını büyütüyoruz. Her satır bir mfcc segmenti.
        """

        X.resize(new_size, axis=0)
        y.resize(new_size, axis=0)

        # yeni segmentleri ve etiketleri diske yazıyoruz. current_size:new_size hangi satırlara yazacağımızı belirliyor.
        # mevcuyt veriden sonra ekle.

        X[current_size:new_size] = np.array(mfccs)
        y[current_size:new_size] = np.array(labels)

    def process_dataset(self):
        """

        :return:
        """
        if not self.dataset_path_validation():
            return

        logger.info("Starting dataset preprocessing...")
        logger.info(f"Samples per segment: {self.samples_per_segment}")
        logger.info(f"Expected MFCC frames per segment: {self.expected_mfcc_frames}")
        logger.info(f"Segments per file: {self.num_segments}")

        genres = [d.name for d in self.dataset_path.iterdir() if d.is_dir()]
        mapping = genres

        with h5py.File(self.hdf5_path, mode='w') as f:
            X = f.create_dataset(
                name='X_mfcc',
                shape=(0, self.n_mfcc, self.expected_mfcc_frames),
                # başlangıçtaki shape böyle olur. sample sayısı. başlangıçta işlenmiş veri yoktur. 0 verdik.
                # self.n_mfcc ve self.expected_İmfcc_frames 130 resmin boyutlarıdır.
                # İçine hiçbir şey koymadık ama koyacağımız her şeyin boyutu (40, 130) olmalı anlamına gelir.
                maxshape=(None, self.n_mfcc, self.expected_mfcc_frames),  # unlimited bir şekilde büyüyebilir.
                # ama resim boyutları sabit kalmalı.
                chunks=(CHUNK_SIZE, self.n_mfcc, self.expected_mfcc_frames),
                # diske kaydederken verileri kaçarlı paketleyeceğimiz.
                compression='gzip',
                compression_opts=4
            )
            y = f.create_dataset(
                name='y_labels',
                shape=(0,),
                maxshape=(None,),
                chunks=(CHUNK_SIZE,),
                compression='gzip',
                compression_opts=4
            )

        # enumerate ile hem döngü döner hem de numaralandırma yapılır. olmasaydı elle counter yapıp saymamız gerekirdi.
            for label, genre in enumerate(genres):
                genre_path = self.dataset_path / genre
                audio_files = self._get_audio_files(genre_path)

                logger.info(f"\nProcessing: {genre} Label: {label}) - {len(audio_files)} files.")

                batch_mfcc = []
                batch_labels = []

                for file_path in tqdm(audio_files, desc=genre, unit="file"):
                    mfccs, labels = self.process_file(file_path, label)
                    batch_mfcc.extend(mfccs)
                    batch_labels.extend(labels)

                    if len(batch_mfcc) >= CHUNK_SIZE:
                        self.write_batch_to_hdf5(f, batch_mfcc, batch_labels)
                        batch_mfcc = []
                        batch_labels = []

                if batch_mfcc:
                    self.write_batch_to_hdf5(f, batch_mfcc, batch_labels)

            dt = h5py.special_dtype(vlen=str)
            f.create_dataset('mappings', data=np.array(mapping, dtype=dt))

            f.attrs['sample_rate'] = self.sample_rate
            f.attrs['n_mffc'] = self.n_mfcc
            f.attrs['hop_length'] = self.hop_length
            f.attrs['segment_duration'] = self.segment_duration

        self.print_summary()

    def print_summary(self):
        logger.info("\n" + "="*60)
        logger.info("PREPROCESSING COMPLETED.")
        logger.info("=" + "*60")
        logger.info(f"Output file: {self.hdf5_path}")
        logger.info(f"Segments processed: {self.stats['processed']}")
        logger.info(f"Segments skipped: {self.stats['skipped']}")
        logger.info(f"Files with errors: {self.stats['errors']}")

        with h5py.File(self.hdf5_path, 'r') as f:
            logger.info(f"Final X shape: {f['X_mfcc'].shape}")
            logger.info(f"Final y shape: {f['y_labels'].shape}")
            logger.info(f"Genres: {[m.decode() for m in f['mappings'][:]]}")
        logger.info("="*60)

def main():
    preprocessor = GTZANPreprocessor(
        dataset_path=DATASET_PATH,
        hdf5_path=HDF5_PATH,
        sample_rate=SAMPLE_RATE,
        segment_duration=SEGMENT_DURATION_SEC,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    preprocessor.process_dataset()

if __name__ == "__main__":
    main()

