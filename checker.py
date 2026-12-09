import numpy as np
import cv2
import matplotlib.pyplot as plt

# Paleta de colores RGB para las clases 0..6
SEGMENT_COLORS = np.array([
    [15, 15, 15],     # 0: Fondo / Muros
    [0, 255, 60],     # 1: Asfalto
    [255, 230, 0],    # 2: Kerbs / Pianos
    [34, 110, 45],    # 3: Pasto
    [230, 120, 30],   # 4: Grava
    [255, 0, 220],    # 5: Líneas blancas
    [100, 200, 255],  # 6: Cielo
], dtype=np.uint8)

def graficar_batch(npz_path, frame_idx=0):
    data = np.load(npz_path)

    # Extraer frame y convertir de BGR (OpenCV) a RGB (Matplotlib)
    frame_rgb = cv2.cvtColor(data["rgb"][frame_idx], cv2.COLOR_BGR2RGB)
    mask_color = SEGMENT_COLORS[data["msk"][frame_idx]]
    overlay = cv2.addWeighted(frame_rgb, 0.55, mask_color, 0.45, 0)

    # Extraer telemetría completa del batch
    steer = data["steer"]
    speed = data["speed"]
    gas = data["gas"]
    brakes = data["brakes"]
    gear = data["gear"]
    shifter = data["shifter"]
    frames = np.arange(len(steer))

    fig = plt.figure(figsize=(14, 8))
    fig.suptitle(
        f"{npz_path} | Frame {frame_idx}/{len(steer)-1} — "
        f"Speed: {speed[frame_idx]:.1f} | Steer: {steer[frame_idx]:.2f} | "
        f"Gear: {int(gear[frame_idx])} | Shifter: {int(shifter[frame_idx])}",
        fontsize=12, fontweight="bold"
    )

    # Fila superior: RGB, Máscara y Superposición
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(frame_rgb)
    ax1.set_title("Frame Original")
    ax1.axis("off")

    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(mask_color)
    ax2.set_title("Máscara Semántica")
    ax2.axis("off")

    ax3 = plt.subplot(2, 3, 3)
    ax3.imshow(overlay)
    ax3.set_title("Superposición")
    ax3.axis("off")

    # Fila inferior izquierda: Pedales y Volante
    ax4 = plt.subplot(2, 2, 3)
    ax4.plot(frames, steer, label="Steer", color="cyan")
    ax4.plot(frames, gas, label="Gas", color="limegreen")
    ax4.plot(frames, brakes, label="Brakes", color="red")
    ax4.axvline(frame_idx, color="black", linestyle="--", label="Frame actual")
    ax4.set_title("Controles (Steer, Gas, Brakes)")
    ax4.set_xlabel("Frame en el batch")
    ax4.legend(loc="upper right")
    ax4.grid(True, alpha=0.3)

    # Fila inferior derecha: Velocidad, Marcha y Shifter
    ax5 = plt.subplot(2, 2, 4)
    ax5.plot(frames, speed, label="Speed", color="orange")
    ax5.axvline(frame_idx, color="black", linestyle="--")
    ax5.set_ylabel("Speed", color="orange")
    ax5.set_xlabel("Frame en el batch")
    ax5.grid(True, alpha=0.3)

    ax5_twin = ax5.twinx()
    ax5_twin.step(frames, gear, where="mid", label="Gear", color="purple")
    ax5_twin.step(frames, shifter, where="mid", label="Shifter", color="gray", linestyle=":")
    ax5_twin.set_ylabel("Gear / Shifter", color="purple")

    ax5.set_title("Velocidad y Cambios")

    plt.tight_layout()
    plt.show()

# Uso:
graficar_batch("datasets/batches/mazda_mx5/mugello/batch_32.npz", frame_idx=0)