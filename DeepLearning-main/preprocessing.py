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
logger = logging.getLogger(__name__) # bu dosyaya özel bir logger oluşur, logger'ın adı bu dosyanın adı olsun.
# böylece logların hangi dosyadan geldiğini biliriz.
# her dosya farklı logger kullanır. utils, main, handlers.auth gibi

"""
pathlib modülü ve iterdir() metodu bize belirtilen bir klasörün içindeki tğm dosyaları ve alt klasörleeri getirir.
bir liste değil, iterator döndürür. bu yüzden for ile gezmemiz gerekir. 
for item in target_file.iterdir():
    if item.is_dir():
    elif og.is_file()itera
"""

DATASET_PATH = "genres" # HAM VERİLERİN OLDUĞU KLASÖR
HDF5_PATH = "processed_data.h5" # BİNLERCE SES DOSYASINI TEK TEK OKUYUP İŞLEMEK ZOR. YAVAŞ. BİZ BUU İŞLEYİP TEK SEFERDE
# DEVASA BİR DOSYANIN İÇİNE .H5 ATİP DÜZENLİ BİR ŞEKİLDE PAKETLİCEZ.
SAMPLE_RATE = 22050 # sesin her saniyesinde 22050 tane nokta kaydediyoruz.
DURATION_SEC = 30 # veri setinde 30 saniyelik parçalar var.
SEGMENT_DURATION_SEC = 3 # 1000 şarkı az. 30/3 10. her şarkıdan 10 eğitim verisi çıkar. veri seti 1000*10 10000 olacak.
# BİR SES DOSYASINDAN 10 TANE SEGMENT ELDE EDERİZ.

N_MFCC = 40 # fft bize çok fazla frekans bilgisi verir. bu çok fazla.
"""
mfcc ile insan kulağının duyduğu şekli taklit ederek sesi en iyi tanımlayan 40 temel özelliği, katsayıyı çıkarır. asıl 
vereceğimiz input budur.
"""
N_FFT= 2048 # pencere boyutu. bütün şarkıya aynı anda bakamayız. küçük bir pencereden bakarız. her seferinde 2048 adet
# ses noktasını sample alıp burada hangi notalar frekanslar var diye analiz ederiz.
# Bir videoyu durdurup bir kareye bakmak gibi.
HOP_LENGTH = 512 # pencereyi sesin üzerinde ne kadar kaydıracağımız.
"""
2048e baktık, sonra pencereyi 512 sağa kaydırdık. 
512<2048. pencereler o0verlap yapar. ses akışındaki detayları kaçırmamsk için. 
"""

CHUNK_SIZE = 100 # parça boyutu yani veri işlerken pc ram şişmesin diye dosyalari 100er 100er işleyip kaydedicez.
VALID_EXTENSIONS = {'.wav', '.au'} # set

class GTZANPreprocessor:
    def __init__(self, dataset_path:str, hdf5_path:str, sample_rate: int = 22050,
                 segment_duration: int=3, n_mfcc: int=40, n_fft: int =2048, hop_length:int = 512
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
        self.samples_per_segment = int(segment_duration*sample_rate) # saniyede gelen sample sayısı ve
        # sampleın durationı
        self.num_segments= int(DURATION_SEC/segment_duration)
        # mfcc matrisinin genişliği ka. olacak
        # bu hdf5 dosyasında yer ayırmak için lazim
        """
        sesi matrise çevircez mfcc. matris yüksekliği 40, genişliği hop_length belirler.
        genişlik yani frame sayısı = toplam nokta sayısı 66k/adım aralığı 
        matrisin sütun sayısını hesapladık yani.
        """
        self.expected_mfcc_frames = 1 + math.floor((self.samples_per_segment-self.n_fft)/self.hop_length)

        # bunlar istatistik tutmak için sayaç
        self.stats = {
            'processed': 0,
            'skipped': 0,
            'errors': 0
        }

    def dataset_path_validation(self) ->bool:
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
                signal, _ = librosa.load(file_path, sr=self.sample_rate, mono=True) # mono ayarı tek kanaldan gelir.
                # bütün sesler tek kanaldan gelir. stereo iki kanaldan verirç 2 satırlı bir liste olarak döner. matris gibi.

            expected_samples_in_a_song = self.sample_rate * DURATION_SEC # bir şarkıda kaç sample noktasu var
            if len(signal) < expected_samples_in_a_song * 0.95: # we have 5% tolerance. if we somehow lost the 5% of
                # the song file, we can tolerate it. len(signal) how many points in a song.
                logger.warning(f"File too short: {file_path.name}")
                return None, False

            return signal, True

        except Exception as e:
            logger.error(f"Failed to load {file_path.name}: {str(e)}")
            return None, False

    def mfcc(self, segment: np.ndarray) -> np.ndarray:
        """

        :param segment:
        :return:
        """
        mfcc = librosa.feature.mfcc(
            y=segment, # which segment we are gonna process
            sr = self.sample_rate, # which rate: 22050
            n_mfcc=self.n_mfcc, # how many features we are going to take into account
            hop_length = self.hop_length
        ) # we are going to have an output like (40, 129) or (40, 130) matrix.
        if mfcc.shape[1] != self.expected_mfcc_frames:
            mfcc = librosa.util.fix_length(mfcc, size=self.expected_mfcc_frames, axis=1) # padding, adds the seconds lacking
            # cropping, crops the
            # 1.eksen çünkü zaman ekseni üzerinde oynamak istiyoruz.
        return mfcc

    def process_file(self, file_path: Path, label: int) -> Tuple[List[np.ndarray], List[int]]:
        """

        :param file_path:
        :param label:
        :return:
        """
        signal, success = self.load_audio_files(file_path)
        if not success:
            self.stats['errors'] +=1 # hata sayacını arttır.
            return [],[]
        mfccs = []
        labels = []

        for s in range(self.num_segments):
            start = s* self.samples_per_segment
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

    def write_batch_to_hdf5(self, f: h5py.File, mfccs : List[np.ndarray],
                            labels: List[int]
                            ):

        """

        :param f:
        :param mfccs:
        :param labels:
        :return:
        """

        if not mfccs: # eğer gelen segment listesi boşsa fonksiyon hiçbir şey yapmaz.
            return

        """
        Datasetleri çekiyoruz.
        """
        X = f['X_mfcc']
        y = f['y_labels']

        batch_size = len(mfccs) # ekleyeceğimiz yeni veri sayısı
        current_size = X.shape[0]  # diskte kayıtlı veri sayısı
        new_size = current_size + batch_size # işlem sonrası toplam satır sayısı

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
        if not self.validate_dataset_path():
            return

        logger.info("Starting dataset preprocessing...")
        logger.info(f"Samples per segment: {self.samples_per_segment}")
        logger.info(f"Expected MFCC frames per segment: {self.expected_mfcc_frames}")
        logger.info(f"Segments per file: {self.num_segments}")