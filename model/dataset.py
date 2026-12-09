import os
import psutil
import cv2
import numpy as np
from utils.memory_checker import ram_checker


VIDEOS_DIR = 'datasets/videos'
DATA_DIR = 'datasets/data',
BATCHES_DIR = 'datasets/batches'

def get_info_dataset(filename):

    with np.load(filename) as data:
        W, H, F, C = data['rgb'].shape

    return W, H, F, C

def extract_images(filename):

    with np.load(filename) as data:
        images = data['rgb']
        masks = data['msk']

        telemetry = {
            'steer': data['steer'],
            'gas': data['gas'],
            'brakes': data['brakes'],
            'speed': data['speed'],
            'gear': data['gear'],
            'shifter': data['shifter']
        }

    return images, masks, telemetry

class Dataset():

    def __init__(self, data_dir):

        process = psutil.Process(os.getpid())
        dataset_path = os.path.join(BATCHES_DIR, data_dir)
        self.ids = os.listdir(dataset_path)

        F, H, W, C = get_info_dataset(os.path.join(dataset_path, self.ids[0]))
        N = F * len(self.ids)

        self.images = np.empty((N, H, W, C), dtype=np.uint8)
        self.masks = np.empty((N, H, W), dtype=np.uint8)
        self.telemetry = {
            'steer': np.empty(N, dtype=np.float32),
            'gas': np.empty(N, dtype=np.float32),
            'brakes': np.empty(N, dtype=np.float32),
            'speed': np.empty(N, dtype=np.float32),
            'gear': np.empty(N, dtype=np.float32),
            'shifter': np.empty(N, dtype=np.float32)
        }

        print(self.ids[:10])

        i = 0
        for file in self.ids:
            ram_checker(process)
            
            rgb, mask, tlm = extract_images(os.path.join(dataset_path, file))
            batch_size = len(rgb)
            sl = slice(i, i + batch_size)

            self.images[sl] = rgb
            self.masks[sl] = mask
            for k in self.telemetry:
                self.telemetry[k][sl] = tlm[k]

            i += batch_size

        pass

    def __getitem__(self, key):

        # Leemos el frame
        frame = cv2.imread(self.images[key])
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Leemos la mascara
        mask = cv2.imread(self.masks[key])

        # Decompress telemetry data
        steer = self.telemetry['steer'][key]
        gas = self.telemetry['gas'][key]
        brakes = self.telemetry['brakes'][key]
        speed = self.telemetry['speed'][key]
        gear = self.telemetry['gears'][key]
        shift = self.telemetry['shifter'][key]

        return frame, mask, steer, gas, brakes, speed, gear, shift

    def __len__(self):
        return len(self.images)