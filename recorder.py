import cv2
import dxcam
import mmap
import ctypes
import csv
import time
import re
from datetime import datetime
import keyboard  # pip install keyboard

# 1. Estructura de Memoria Compartida: Físicas (en tiempo real)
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

# 2. Estructura de Memoria Compartida: Datos Estáticos (Auto y Pista)
class SPageFileStatic(ctypes.Structure):
    _fields_ = [
        ("smVersion", ctypes.c_wchar * 15),
        ("acVersion", ctypes.c_wchar * 15),
        ("numberOfSessions", ctypes.c_int),
        ("numCars", ctypes.c_int),
        ("carModel", ctypes.c_wchar * 33),
        ("track", ctypes.c_wchar * 33),
        ("playerName", ctypes.c_wchar * 33),
        ("playerSurname", ctypes.c_wchar * 33),
        ("playerNick", ctypes.c_wchar * 33),
        ("sectorCount", ctypes.c_int),
        ("maxTorque", ctypes.c_float),
        ("maxPower", ctypes.c_float),
        ("maxRpm", ctypes.c_int),
        ("maxFuel", ctypes.c_float),
        ("suspensionMaxTravel", ctypes.c_float * 4),
        ("tyreRadius", ctypes.c_float * 4),
    ]

def limpiar_nombre(texto):
    # Elimina caracteres nulos y símbolos no válidos para nombres de archivo en Windows
    limpio = texto.split("\x00")[0].strip().lower()
    limpio = re.sub(r"[^a-z0-9_-]+", "_", limpio)
    return limpio.strip("_") or "desconocido"

# Conectar a ambos bloques de memoria (Assetto Corsa debe estar en pista)
shm_physics = mmap.mmap(-1, ctypes.sizeof(SPageFilePhysics), "Local\\acpmf_physics")
physics = SPageFilePhysics.from_buffer(shm_physics)

shm_static = mmap.mmap(-1, ctypes.sizeof(SPageFileStatic), "Local\\acpmf_static")
static_info = SPageFileStatic.from_buffer(shm_static)

# Obtener auto, pista y fecha/hora para nombrar los archivos
auto = limpiar_nombre(static_info.carModel)
pista = limpiar_nombre(static_info.track)
timestamp = datetime.now().strftime("%Y%m%d_%H%M")

base_filename = f"{auto}__{pista}__{timestamp}"
video_path = f"{base_filename}.mp4"
csv_path = f"{base_filename}.csv"

# 3. Configuración de captura (1920x1080) y salida para la red neuronal
TARGET_W, TARGET_H = 1920, 1080
OUT_W, OUT_H = 320, 160
FPS = 30

Y_TOP = 410     # ~38% superior (cielo)
Y_BOTTOM = 970  # ~90% inferior (capó)

camera = dxcam.create(output_idx=0, output_color="BGR")
out = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (OUT_W, OUT_H))

csv_file = open(csv_path, "w", newline="")
writer = csv.writer(csv_file)
writer.writerow(["frame_id", "steer", "gas", "brake", "speed_kmh", "gear"])

frame_id = 0
grabando = False
intervalo = 1.0 / FPS

print("=== GRABADOR DATASET ASSETTO CORSA (1920x1080) ===")
print(f"Auto detectado : {auto}")
print(f"Pista detectada: {pista}")
print(f"Archivos salida: {video_path} / {csv_path}")
print("-" * 50)
print("[F8]  -> Tomar foto de prueba del recorte (preview_crop.jpg)")
print("[F9]  -> Iniciar / Pausar grabación")
print("[F10] -> Guardar archivos y salir")

try:
    while True:
        inicio = time.perf_counter()

        # F8: Verificar encuadre sin detener el script
        if keyboard.is_pressed("f8"):
            test_frame = camera.grab()
            if test_frame is not None:
                h, w, _ = test_frame.shape
                if (w, h) != (TARGET_W, TARGET_H):
                    print(f"[AVISO] Resolución detectada: {w}x{h} (se esperaba 1920x1080)")
                test_crop = test_frame[Y_TOP:Y_BOTTOM, :]
                cv2.imwrite("preview_crop.jpg", cv2.resize(test_crop, (OUT_W, OUT_H)))
                print("Foto de prueba guardada como 'preview_crop.jpg'.")
            time.sleep(0.4)

        # F9: Iniciar o pausar
        if keyboard.is_pressed("f9"):
            grabando = not grabando
            print(f">>> Estado: {'GRABANDO' if grabando else 'PAUSADO'} (Frames acumulados: {frame_id})")
            time.sleep(0.3)

        # F10: Salir y cerrar archivos
        if keyboard.is_pressed("f10"):
            print("Finalizando y cerrando video...")
            break

        if not grabando:
            time.sleep(0.05)
            continue

        # Filtro de calidad: ignora pausas, auto detenido o salidas de pista
        if physics.speedKmh < 10.0 or physics.numberOfTyresOut > 2:
            continue

        frame = camera.grab()
        if frame is None:
            continue

        # Recorte directo a 1080p y redimensionado 2:1
        crop = frame[Y_TOP:Y_BOTTOM, :]
        frame_resized = cv2.resize(crop, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)

        # Escritura sincronizada
        out.write(frame_resized)
        writer.writerow([
            frame_id,
            round(physics.steerAngle, 5),
            round(physics.gas, 4),
            round(physics.brake, 4),
            round(physics.speedKmh, 2),
            physics.gear
        ])
        frame_id += 1

        # Control estricto de 30 FPS
        transcurrido = time.perf_counter() - inicio
        if transcurrido < intervalo:
            time.sleep(intervalo - transcurrido)

finally:
    out.release()
    csv_file.close()
    shm_physics.close()
    shm_static.close()
    print(f"¡Listo! Guardado en '{video_path}' con {frame_id} frames ({frame_id / FPS:.1f} s).")