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

