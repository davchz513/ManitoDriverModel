import os
import gc
import cv2
import psutil
import numpy as np
import matplotlib.pyplot as plt

from utils.memory_checker import ram_checker


class PreprocessVideo():

    SEGMENT_COLORS = np.array([
        [15, 15, 15],     # 0: Fondo / Muros / HUD (Negro)
        [0, 255, 60],     # 1: Asfalto / Pista (Verde neón)
        [255, 230, 0],    # 2: Kerbs / Pianos (Amarillo)
        [34, 110, 45],    # 3: Pasto / Vegetación (Verde bosque)
        [230, 120, 30],   # 4: Grava (Naranja)
        [255, 0, 220],    # 5: Líneas blancas de pista (Magenta)
        [100, 200, 255],  # 6: Cielo (Azul celeste)
    ], dtype=np.uint8)

    def __init__(self, path: str, batch_size: int, save_path: str, csv_path: str):

        self.batch_size = batch_size
        self.save_path = save_path
        self.telemetry = np.genfromtxt(
            csv_path, # Filename for every CSV
            delimiter=',',
            skip_header=1,
            dtype=np.float32
        )
        self.video = cv2.VideoCapture(path)

        pass

    def data_file(self):
        total_frames = int(self.video.get(cv2.CAP_PROP_FRAME_COUNT)) # Cantidad total de frames
        width = int(self.video.get(cv2.CAP_PROP_FRAME_WIDTH)) # Alto de la fuente
        height = int(self.video.get(cv2.CAP_PROP_FRAME_HEIGHT)) # Ancho de la fuente
        
        return total_frames, width, height

    def create_batches(self):

        total_frames, width, height = self.data_file()

        batch_i = 0
        frame_i = 0
        batches = int(total_frames / self.batch_size)

        aux_ram_checker = psutil.Process(os.getpid())

        steer = self.telemetry[:, 1]
        gas = self.telemetry[:, 2]
        breaks = self.telemetry[:, 3]
        speed = self.telemetry[:, 4]
        gears = self.telemetry[:, 5]

        shifter = self.gear_shifter(gears)

        while batch_i <= batches:

            ram_checker(aux_ram_checker)
            print(f"Batch {batch_i}")

            batch_rgb = []
            batch_mask = []
            for _ in range(self.batch_size):
                ret, frame = self.video.read()
                if ret:
                    mask = self.masks_per_frame(frame)
                    batch_rgb.append(frame)
                    batch_mask.append(mask)

            n = len(batch_rgb)
            sl = slice(frame_i, frame_i + n)
            frame_i += n

            np.savez_compressed(
                f"{self.save_path}/batch_{batch_i}.npz",
                rgb=np.array(batch_rgb, dtype=np.uint8),
                msk=np.array(batch_mask, dtype=np.uint8),
                steer=steer[sl],
                speed=speed[sl],
                gas=gas[sl],
                brakes=breaks[sl],
                gear=gears[sl],
                shifter=shifter[sl]
            )
            del batch_rgb, batch_mask
            gc.collect()
            batch_i += 1

        self.video.release()

        return

    
    def segment_batches(self):

        batches = os.listdir(self.save_path)

        for batch in batches:

            print(f"Processing {batch}")
            frames = np.load(self.save_path + '/' + batch)

            for i, frame in enumerate(frames):
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                mask = self.masks_per_frame(frame)

                mask_rgb = self.SEGMENT_COLORS[mask]
                mask_bgr = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)

                superposicion = cv2.addWeighted(frame_rgb, 0.5, mask_bgr, 0.5, 0)

                up = np.hstack((frame, hsv))
                down = np.hstack((mask_rgb, superposicion))
                view = np.hstack((up, down))

                cv2.imshow("Vista Analisis", view)

                tecla = cv2.waitKey(33) & 0xFF
                if tecla == ord("q") or tecla == 27:  # Presiona 'q' o ESC para salir
                    break
                    
        return

    def masks_per_frame(self, frame):
        h, w, _ = frame.shape

        # --- 1. RAMA SUAVE: Para superficies grandes (Asfalto, Pasto, Grava, Cielo) ---
        frame_suave = cv2.GaussianBlur(frame, (9, 9), 0)
        hsv_suave = cv2.cvtColor(frame_suave, cv2.COLOR_BGR2HSV)

        mask_pasto = cv2.inRange(hsv_suave, np.array([25, 35, 35]), np.array([85, 255, 210]))
        mask_grava = cv2.inRange(hsv_suave, np.array([10, 62, 100]), np.array([24, 180, 235]))
        mask_grava[: int(h * 0.35), :] = 0

        # Asfalto: tolerancia de saturación S <= 58 (por tinte cálido del sol)
        mask_asfalto = cv2.inRange(hsv_suave, np.array([0, 0, 15]), np.array([180, 58, 185]))
        mask_asfalto[: int(h * 0.35), :] = 0
        # Excluir explícitamente grava y pasto para evitar desbordes
        mask_asfalto = cv2.bitwise_and(mask_asfalto, cv2.bitwise_not(mask_grava | mask_pasto))

        cielo_azul = cv2.inRange(hsv_suave, np.array([95, 20, 130]), np.array([125, 140, 255]))
        cielo_claro = cv2.inRange(hsv_suave, np.array([0, 0, 180]), np.array([180, 22, 255]))
        mask_cielo = cielo_azul | cielo_claro
        mask_cielo[h // 2 :, :] = 0

        # Suavizar superficies grandes: cierre fuerte en asfalto para unificar el bloque de pista
        mask_asfalto = cv2.morphologyEx(mask_asfalto, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
        mask_asfalto = cv2.morphologyEx(mask_asfalto, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))

        k_relleno = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        k_limpio = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for m in (mask_pasto, mask_grava, mask_cielo):
            cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_relleno, dst=m)
            cv2.morphologyEx(m, cv2.MORPH_OPEN, k_limpio, dst=m)

        # --- 2. RAMA NÍTIDA: Para detalles finos (Kerbs y Líneas blancas) ---
        hsv_nitido = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Kerbs / Pianos
        kerb_r1 = cv2.inRange(hsv_nitido, np.array([0, 115, 80]), np.array([10, 255, 255]))
        kerb_r2 = cv2.inRange(hsv_nitido, np.array([165, 115, 80]), np.array([180, 255, 255]))
        kerb_am = cv2.inRange(hsv_nitido, np.array([20, 125, 100]), np.array([34, 255, 255]))
        mask_kerbs = kerb_r1 | kerb_r2 | kerb_am
        mask_kerbs = cv2.morphologyEx(mask_kerbs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        # Líneas blancas: umbrales más estrictos (V >= 195, Top-Hat > 48) para ignorar grano del asfalto
        lineas_hsv = cv2.inRange(hsv_nitido, np.array([0, 0, 195]), np.array([180, 45, 255]))
        tophat = cv2.morphologyEx(gris, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
        _, lineas_th = cv2.threshold(tophat, 48, 255, cv2.THRESH_BINARY)

        # Restringir líneas blancas únicamente a la zona de pista/kerbs (elimina ruido en grava/pasto)
        zona_pista_dilatada = cv2.dilate(mask_asfalto | mask_kerbs, np.ones((15, 15), np.uint8))
        mask_lineas = (lineas_hsv | lineas_th) & zona_pista_dilatada
        mask_lineas[: int(h * 0.45), :] = 0
        mask_lineas = cv2.morphologyEx(mask_lineas, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        # --- 3. ENSAMBLAR TODO JUNTO POR PRIORIDAD ---
        mascara = np.zeros((h, w), dtype=np.uint8)
        mascara[mask_asfalto > 0] = 1
        mascara[mask_pasto > 0] = 3
        mascara[mask_grava > 0] = 4
        mascara[mask_cielo > 0] = 6
        mascara[mask_lineas > 0] = 5   # Se estampan encima del asfalto ya suavizado
        mascara[mask_kerbs > 0] = 2

        return mascara


    def smooth_segmentation(self, mask):

        h, w = mask.shape
        smooth_mask = np.zeros((h, w), dtype=np.uint8)

        # Kernels para suavizar areas
        kernel_grande = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        kernel_medio = cv2.getStructuringElement(cv2.MORPH_TOPHAT, (5, 3))

        class_hierarchy = [
            (1, kernel_grande),
            (3, kernel_grande),
            (4, kernel_medio),
            (2, kernel_medio),
            (5, kernel_medio)
        ]

        for class_id, kernel in class_hierarchy:
            layer = (mask == class_id).astype(np.uint8) * 255

            if np.any(layer):

                layer = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, kernel)
                layer = cv2.morphologyEx(layer, cv2.MORPH_OPEN, kernel)
                layer = cv2.medianBlur(layer, 5)
                smooth_mask[layer > 127] = class_id

        return smooth_mask

    def gear_shifter(self, gears): # Usado para inferir cambios de marcha

        shifters = np.zeros(len(gears))

        for i in range(len(gears)):
            if gears[i] > gears[i - 1]:
                shifters[i] = 1
            if gears[i] < gears[i - 1]:
                shifters[i] = -1
            if gears[i] == gears[i - 1]:
                shifters[i] = 0

        return shifters
