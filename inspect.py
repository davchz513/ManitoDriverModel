import numpy as np

ruta = "datasets/batches/mazda_mx5/barcelona/batch_30.npz"  # <-- Pon aquí la ruta real del archivo que subiste
data = np.load(ruta)

print("Llaves en el archivo:", data.files)
print("-" * 50)
for k in data.files:
    arr = data[k]
    if arr.ndim == 1:
        print(f"{k:8s} | shape: {str(arr.shape):16s} | dtype: {str(arr.dtype):8s} | min: {arr.min():.3f}, max: {arr.max():.3f}, mean: {arr.mean():.3f}")
    else:
        print(f"{k:8s} | shape: {str(arr.shape):16s} | dtype: {str(arr.dtype):8s} | valores únicos: {np.unique(arr) if k == 'msk' else f'[{arr.min()}..{arr.max()}]'}")