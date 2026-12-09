import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from model.dataset import Dataset
from model.NNC import ManitoDriverModel

# Seleccionamos dispositivo
print(f'CUDA Available? {torch.cuda.is_available()}')
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)

# Crear carpetas de salida si no existen
os.makedirs("./weights", exist_ok=True)
os.makedirs("./plots", exist_ok=True)

data = Dataset('mazda_mx5/barcelona')

parts = int(len(data.images) * 0.9)

x_train_vision = data.images[:parts]
x_train_telemetry = {
    'steer': data.telemetry['steer'][:parts],
    'gas': data.telemetry['gas'][:parts],
    'brakes': data.telemetry['brakes'][:parts],
    'gear': data.telemetry['gear'][:parts],
    'speed': data.telemetry['speed'][:parts],
    'shifter': data.telemetry['shifter'][:parts]
}

many = ManitoDriverModel()
many.to(device)

# Configuración de entrenamiento
criterion_reg = nn.MSELoss()
criterion_cls = nn.CrossEntropyLoss()
optimizer = optim.Adam(many.parameters(), lr=0.001)

# Épocas de entrenamiento
epochs = 100
batch_size = 1980  # 1m de grabación por batch

# Historial por salida para graficar
hist_loss_gas     = np.zeros(epochs)
hist_loss_brakes  = np.zeros(epochs)
hist_loss_steer   = np.zeros(epochs)
hist_loss_shifter = np.zeros(epochs)

acc_gas     = np.zeros(epochs)
acc_brakes  = np.zeros(epochs)
acc_steer   = np.zeros(epochs)
acc_shifter = np.zeros(epochs)

# Inicializar curvas principales
loss_train = np.zeros(epochs, dtype=np.float32)
acc_train  = np.zeros(epochs)

# Ciclo de entrenamiento
best_epoch_trainee = float('inf')  # Iniciamos en infinito para asegurar guardar la época 0
many.train()

for epoch in range(epochs):

    batch_train = 0
    total_train = 0
    batches_validos = 0

    for i in range(parts // batch_size):

        sl = slice(batch_train, batch_train + batch_size)

        # Get info for frame
        frame = torch.tensor(x_train_vision[sl], dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        tl_x = torch.tensor(
            np.array([
                x_train_telemetry['speed'][sl],
                x_train_telemetry['gear'][sl]
            ]).T,
            dtype=torch.float32
        )

        y_steer   = torch.tensor(x_train_telemetry['steer'][sl], dtype=torch.float32)
        y_gas     = torch.tensor(x_train_telemetry['gas'][sl], dtype=torch.float32)
        y_brakes  = torch.tensor(x_train_telemetry['brakes'][sl], dtype=torch.float32)
        y_shifter = torch.tensor(x_train_telemetry['shifter'][sl] + 1, dtype=torch.long)

        # Move data to GPU
        frame     = frame.to(device)
        tl_x      = tl_x.to(device)
        y_steer   = y_steer.to(device)
        y_gas     = y_gas.to(device)
        y_brakes  = y_brakes.to(device)
        y_shifter = y_shifter.to(device)

        # Forward
        outputs = many(frame, tl_x)

        loss_steer   = criterion_reg(outputs['steer'], y_steer)
        loss_gas     = criterion_reg(outputs['gas'], y_gas)
        loss_brakes  = criterion_reg(outputs['brakes'], y_brakes)
        loss_shifter = criterion_cls(outputs['shifter'], y_shifter)

        total_err = loss_shifter + loss_gas + loss_brakes + loss_steer

        if not torch.isfinite(total_err):
            print(f"\n Batch {i} corrupto (índices {batch_train}:{batch_train+batch_size}) - Saltando...")
            optimizer.zero_grad()
            batch_train += batch_size
            continue

        # Rendimiento por umbral
        _, predicted_shift = torch.max(outputs['shifter'].data, 1)
        acc_shifter[epoch] += (predicted_shift == y_shifter).sum().item()

        acc_steer[epoch]  += (torch.abs(outputs['steer']  - y_steer)  < 0.025).sum().item()
        acc_gas[epoch]    += (torch.abs(outputs['gas']    - y_gas)    < 0.15).sum().item()
        acc_brakes[epoch] += (torch.abs(outputs['brakes'] - y_brakes) < 0.15).sum().item()

        # Acumular pérdidas individuales
        hist_loss_steer[epoch]   += loss_steer.item()
        hist_loss_gas[epoch]     += loss_gas.item()
        hist_loss_brakes[epoch]  += loss_brakes.item()
        hist_loss_shifter[epoch] += loss_shifter.item()
        loss_train[epoch]        += total_err.item()

        # Backpropagation
        total_err.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch_train     += batch_size
        total_train     += y_shifter.size(0)
        batches_validos += 1

    # Promediar errores por batch válido
    loss_train[epoch]        /= batches_validos
    hist_loss_steer[epoch]   /= batches_validos
    hist_loss_gas[epoch]     /= batches_validos
    hist_loss_brakes[epoch]  /= batches_validos
    hist_loss_shifter[epoch] /= batches_validos

    # Guardar mejor modelo
    if loss_train[epoch] < best_epoch_trainee:
        print(f"Subió su prime: época {epoch} | error {loss_train[epoch]:.4f}")
        best_epoch_trainee = loss_train[epoch]
        torch.save(many.state_dict(), "./weights/manito_driver_model_barcelona.pth")

    # Calcular porcentajes reales (aciertos / total de frames)
    pct_shifter = (acc_shifter[epoch] / total_train) * 100
    pct_steer   = (acc_steer[epoch]   / total_train) * 100
    pct_gas     = (acc_gas[epoch]     / total_train) * 100
    pct_brakes  = (acc_brakes[epoch]  / total_train) * 100

    # Guardamos los porcentajes en sus arrays para graficar
    acc_shifter[epoch] = pct_shifter
    acc_steer[epoch]   = pct_steer
    acc_gas[epoch]     = pct_gas
    acc_brakes[epoch]  = pct_brakes

    acc_train[epoch] = (pct_shifter + pct_steer + pct_gas + pct_brakes) / 4.0

    os.system('cls' if os.name == 'nt' else 'clear')
    print(
        f"Época {epoch}/{epochs - 1} | Loss: {loss_train[epoch]:.4f} | Best Loss: {best_epoch_trainee:.4f} | Acc General: {acc_train[epoch]:.2f}%\n"
        f"  -> Volante (Steer) : {pct_steer:.2f}% (Loss: {hist_loss_steer[epoch]:.4f})\n"
        f"  -> Gas             : {pct_gas:.2f}% (Loss: {hist_loss_gas[epoch]:.4f})\n"
        f"  -> Freno (Brakes)  : {pct_brakes:.2f}% (Loss: {hist_loss_brakes[epoch]:.4f})\n"
        f"  -> Cambios (Shift) : {pct_shifter:.2f}% (Loss: {hist_loss_shifter[epoch]:.4f})",
        flush=True
    )

# ==============================================================================
# GENERAR Y GUARDAR GRÁFICAS DE ERROR Y PRECISIÓN
# ==============================================================================
epocas_eje = np.arange(epochs)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 1. Gráfica General de Error (Loss Total)
axes[0, 0].plot(epocas_eje, loss_train, label="Loss Total", color="royalblue", linewidth=2)
axes[0, 0].set_title("Error Total Promedio por Época")
axes[0, 0].set_xlabel("Época")
axes[0, 0].set_ylabel("Loss")
axes[0, 0].grid(True, linestyle=":", alpha=0.6)
axes[0, 0].legend()

# 2. Desglose de Error por Salida
axes[0, 1].plot(epocas_eje, hist_loss_steer, label="Steer (MSE)", linewidth=1.8)
axes[0, 1].plot(epocas_eje, hist_loss_gas, label="Gas (MSE)", linewidth=1.8)
axes[0, 1].plot(epocas_eje, hist_loss_brakes, label="Brakes (MSE)", linewidth=1.8)
axes[0, 1].plot(epocas_eje, hist_loss_shifter, label="Shifter (CrossEntropy)", linewidth=1.8)
axes[0, 1].set_title("Desglose de Error por Control")
axes[0, 1].set_xlabel("Época")
axes[0, 1].set_ylabel("Loss")
axes[0, 1].grid(True, linestyle=":", alpha=0.6)
axes[0, 1].legend()

# 3. Gráfica General de Precisión (Accuracy %)
axes[1, 0].plot(epocas_eje, acc_train, label="Acc General (%)", color="seagreen", linewidth=2)
axes[1, 0].set_title("Precisión General Promedio (%)")
axes[1, 0].set_xlabel("Época")
axes[1, 0].set_ylabel("Precisión (%)")
axes[1, 0].set_ylim(0, 105)
axes[1, 0].grid(True, linestyle=":", alpha=0.6)
axes[1, 0].legend()

# 4. Desglose de Precisión por Salida (%)
axes[1, 1].plot(epocas_eje, acc_steer, label="Volante (< 0.025)", linewidth=1.8)
axes[1, 1].plot(epocas_eje, acc_gas, label="Gas (< 0.15)", linewidth=1.8)
axes[1, 1].plot(epocas_eje, acc_brakes, label="Freno (< 0.15)", linewidth=1.8)
axes[1, 1].plot(epocas_eje, acc_shifter, label="Cambios (Exacto)", linewidth=1.8)
axes[1, 1].set_title("Desglose de Precisión por Control (%)")
axes[1, 1].set_xlabel("Época")
axes[1, 1].set_ylabel("Precisión (%)")
axes[1, 1].set_ylim(0, 105)
axes[1, 1].grid(True, linestyle=":", alpha=0.6)
axes[1, 1].legend()

plt.tight_layout()
ruta_grafica = "./plots/curvas_entrenamiento.png"
plt.savefig(ruta_grafica, dpi=300)
plt.close()

print(f"\n¡Entrenamiento terminado! Gráficas guardadas en: {ruta_grafica}")