import os
import sys
import cv2
import dxcam
import mmap
import ctypes
import time
import keyboard
import torch
import numpy as np
import vgamepad as vg

from model.NNC import ManitoDriverModel

# 1. Estructura de Memoria Compartida: Físicas
class SPageFilePhysics(ctypes.Structure):
    _fields_ = [
        ("packetId", ctypes.c_int),
        ("gas", ctypes.c_float),
        ("brake", ctypes.c_float),
        ("fuel", ctypes.c_float),
        ("gear", ctypes.c_int),
        ("rpms", ctypes.c_int),
        ("steerAngle", ctypes.c_float),
        ("speedKmh", ctypes.c_float),
        ("velocity", ctypes.c_float * 3),
        ("accG", ctypes.c_float * 3),
        ("wheelSlip", ctypes.c_float * 4),
        ("wheelLoad", ctypes.c_float * 4),
        ("wheelsPressure", ctypes.c_float * 4),
        ("wheelAngularSpeed", ctypes.c_float * 4),
        ("tyreWear", ctypes.c_float * 4),
        ("tyreDirtyLevel", ctypes.c_float * 4),
        ("coreTemperature", ctypes.c_float * 4),
        ("camberRAD", ctypes.c_float * 4),
        ("suspensionTravel", ctypes.c_float * 4),
        ("drs", ctypes.c_float),
        ("tc", ctypes.c_float),
        ("heading", ctypes.c_float),
        ("pitch", ctypes.c_float),
        ("roll", ctypes.c_float),
        ("cgHeight", ctypes.c_float),
        ("carDamage", ctypes.c_float * 5),
        ("numberOfTyresOut", ctypes.c_int),
    ]

# --- CONFIGURACIÓN ---
WEIGHTS_PATH = "./weights/manito_driver_model_barcelona.pth"
OUT_W, OUT_H = 320, 160
Y_TOP, Y_BOTTOM = 410, 970
FPS = 30
INTERVALO = 1.0 / FPS

# Pon True si en tu entrenamiento dividiste speed / 300.0 y gear / 7.0
NORMALIZAR_TELEMETRIA = False

# --- PARÁMETROS DE ARRANQUE (LAUNCH ASSIST) ---
VELOCIDAD_OBJETIVO_ARRANQUE = 15.0  # km/h mínimos para ceder control total a la red
DELTA_MINIMO_ARRANQUE       = 0.15  # km/h por frame; si acelera menos que esto, se considera atascado
GAS_ARRANQUE                = 0.65  # Porcentaje de acelerador durante el lanzamiento (0.0 a 1.0)

# 2. Validar y Cargar Modelo PyTorch
if not os.path.isfile(WEIGHTS_PATH):
    print(f"[ERROR] No existe el archivo de pesos en: {os.path.abspath(WEIGHTS_PATH)}")
    sys.exit(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ManitoDriverModel().to(device)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.eval()
print(f"Modelo cargado en {device} desde '{WEIGHTS_PATH}'")

# 3. Conectar Memoria Compartida, Cámara y Mando Virtual
shm_physics = mmap.mmap(-1, ctypes.sizeof(SPageFilePhysics), "Local\\acpmf_physics")
physics = SPageFilePhysics.from_buffer(shm_physics)

camera = dxcam.create(output_idx=0, output_color="BGR")
gamepad = vg.VX360Gamepad()

# Variables de estado
piloto_activo = False
ultimo_cambio = 0.0
steer_suave   = 0.0
velocidad_anterior = 0.0

print("=== PILOTO AUTÓNOMO ASSETTO CORSA ===")
print("[F9]  -> Activar / Pausar Piloto Automático")
print("[F10] -> Detener y Salir")

try:
    while True:
        inicio = time.perf_counter()

        # F9: Activar o ceder control al humano
        if keyboard.is_pressed("f9"):
            piloto_activo = not piloto_activo
            velocidad_anterior = float(physics.speedKmh)
            if not piloto_activo:
                gamepad.reset()
                gamepad.update()
            print(f"\n>>> Piloto Automático: {'ACTIVADO' if piloto_activo else 'PAUSADO (Control Manual)'}")
            time.sleep(0.3)

        # F10: Salir de emergencia
        if keyboard.is_pressed("f10"):
            print("\nApagando piloto automático...")
            break

        if not piloto_activo:
            time.sleep(0.05)
            continue

        # 4. Capturar pantalla y aplicar el MISMO recorte que en recorder
        frame = camera.grab()
        if frame is None:
            continue

        crop = frame[Y_TOP:Y_BOTTOM, :]
        frame_resized = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

        tensor_img = torch.tensor(frame_resized, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

        # Leer telemetría instantánea y calcular delta de velocidad
        speed = float(physics.speedKmh)
        gear  = float(physics.gear)
        delta_vel = speed - velocidad_anterior
        velocidad_anterior = speed

        if NORMALIZAR_TELEMETRIA:
            tensor_tl = torch.tensor([[speed / 300.0, gear / 7.0]], dtype=torch.float32)
        else:
            tensor_tl = torch.tensor([[speed, gear]], dtype=torch.float32)

        tensor_img = tensor_img.to(device)
        tensor_tl  = tensor_tl.to(device)

        # 5. Inferencia en tiempo real
        with torch.no_grad():
            outputs = model(tensor_img, tensor_tl)

        steer  = float(np.clip(outputs['steer'].item(), -1.0, 1.0))
        gas    = float(np.clip(outputs['gas'].item(), 0.0, 1.0))
        brakes = float(np.clip(outputs['brakes'].item(), 0.0, 1.0))
        shift_pred = int(torch.argmax(outputs['shifter'], dim=1).item()) - 1

        # 6. LÓGICA DE ARRANQUE (Velocidad Objetivo + Delta de Velocidad)
        modo = "IA"
        ahora = time.time()

        if speed < VELOCIDAD_OBJETIVO_ARRANQUE:
            # Si el auto está en Neutral (gear == 1) o Reversa (gear == 0), meter 1ra marcha (gear == 2)
            if int(gear) < 2 and (ahora - ultimo_cambio) > 0.5:
                shift_pred = 1  # Forzar subir a 1ra marcha
            
            # Si no está ganando velocidad suficiente hacia la velocidad objetivo, asistir con gas
            if delta_vel < DELTA_MINIMO_ARRANQUE or gas < 0.3:
                modo   = "LAUNCH"
                gas    = max(gas, GAS_ARRANQUE)  # Asegura gas mínimo para romper inercia sin patinar
                brakes = 0.0                     # Evita que la red pise el freno parada en pits

        # Suavizado ligero del volante
        steer_suave = 0.6 * steer_suave + 0.4 * steer

        # 7. Enviar comandos al mando virtual Xbox 360
        gamepad.left_joystick_float(x_value_float=steer_suave, y_value_float=0.0)
        gamepad.right_trigger_float(value_float=gas)
        gamepad.left_trigger_float(value_float=brakes)

        if shift_pred == 1 and (ahora - ultimo_cambio) > 0.5:
            gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            gamepad.update()
            time.sleep(0.04)
            gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)
            ultimo_cambio = ahora
        elif shift_pred == -1 and (ahora - ultimo_cambio) > 0.5:
            gamepad.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
            gamepad.update()
            time.sleep(0.04)
            gamepad.release_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_X)
            ultimo_cambio = ahora

        gamepad.update()

        accion_shift = {1: "SUBIR (A)", -1: "BAJAR (X)", 0: "---"}[shift_pred]
        print(
            f"\r[{modo:<6}] Steer: {steer_suave:+.3f} | Gas: {gas:.2f} | Brake: {brakes:.2f} | "
            f"Shift: {accion_shift:<9} | Vel: {speed:5.1f}/{VELOCIDAD_OBJETIVO_ARRANQUE:.0f} km/h (Δv: {delta_vel:+.2f}) | M: {int(gear)}",
            end="",
            flush=True
        )

        # Mantener ritmo de 30 FPS
        transcurrido = time.perf_counter() - inicio
        if transcurrido < INTERVALO:
            time.sleep(INTERVALO - transcurrido)

finally:
    gamepad.reset()
    gamepad.update()
    shm_physics.close()
    print("\nControles liberados y memoria cerrada.")