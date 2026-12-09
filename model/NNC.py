import os
import torch
import torch.nn as nn

class ManitoDriverModel(nn.Module): # Red Neuronal que use las variables de arriba

    def __init__(self, vision_in = 3, telemetry_in = 2):
        super().__init__()

        WEIGHT_FILE = './weights/manito_driver_model_barcelona.pth'

        # Definimos los pipelines
        self.vision_branch = nn.Sequential( # Input Dimension (320, 160, 4)
            nn.Conv2d(
                in_channels=vision_in,
                out_channels=6,
                kernel_size=32,
                stride=2
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=6,
                out_channels=32,
                kernel_size=13,
                stride=4
            ),
            nn.ReLU(),
            nn.Flatten()
        ) # Latent Space for vision (34, 14, 32) -> 15232

        self.telemetry_branch = nn.Sequential( # Dimension (6, 1)
            nn.Linear(telemetry_in, 16),
            nn.Softmax(dim=1)
        ) # Dimension de salida (16, 1)

        self.space = nn.Sequential( # Dimension entrada 15248 ins
            nn.Linear(15232 + 16, 16),
            nn.ReLU()
        )

        self.steer = nn.Linear(16, 1)
        self.gas = nn.Linear(16, 1)
        self.brakes = nn.Linear(16, 1)
        self.shift = nn.Linear(16, 3)

        if os.path.isfile(WEIGHT_FILE):
            self.load_state_dict(torch.load(WEIGHT_FILE, map_location="cpu"))
            print(f"Pesos previos cargados correctamente desde: {WEIGHT_FILE}")
        else:
            print(f"No se encontró '{WEIGHT_FILE}'. Iniciando entrenamiento desde cero.")

        pass

    def forward(self, vision, state):
        v = self.vision_branch(vision)
        t = self.telemetry_branch(state)
        latent = self.space(torch.concat([v, t], dim=1))

        return {
            'steer': torch.tanh(self.steer(latent)).squeeze(-1),
            'gas': torch.sigmoid(self.gas(latent)).squeeze(-1),
            'brakes': torch.sigmoid(self.brakes(latent)).squeeze(-1),
            'shifter': self.shift(latent)
        }

    pass