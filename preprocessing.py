import os
import numpy as np
import h5py
import warnings
from pathlib import Path
from typing import Tuple, List
from tqdm import tqdm
import logging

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
        self.datapath_path = Path(dataset_path)
        self.hdf5_path = Path(hdf5_path)
        self.sample_rate = sample_rate
        self.segment_duration = segment_duration
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

        """
        bir segmentte kaç veri noktası var (sample) 22050*3 =66150
        """
        self.samples_per_segment = int(segment_duration*sample_rate) # saniyede gelen sample sayısı ve
        # sampleın durationı
        self.num_segments= int(DURATION_SEC/segment_duration)
        # mfcc matrisinin genişliği ka. olacak
        # bu hdf5 dosyasında yer ayırmak için lazim
        self.expected_mfcc_frames = 1 + (self.samples_per_segment//hop_length)


