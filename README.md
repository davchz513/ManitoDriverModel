Proyecto Final – Piloto autónomo con CNN
6 dic 2026 · @Roberto Rodríguez
1. Planteamiento del problema
Se propone una red neuronal convolucional que conduzca un auto en un simulador de carreras imitando a un conductor humano (aprendizaje por imitación o behavioral cloning). En cada instante, el modelo observa la pista y el estado del vehículo y decide las acciones de control.
Entrada del modelo (dos ramas):
Entrada
Descripción
Dimensión
Visión (rama convolucional)
Imagen RGB de la vista del circuito, 320×160 px
(3, 160, 320)
Numérica (rama densa)
Velocidad actual y marcha actual del auto
(2)
Salida del modelo:
Salida
Rango
Tipo de tarea
Dimensión
Steer (volante)
[−1, 1]
Regresión
1
Gas (acelerador)
[0, 1]
Regresión
1
Brake (freno)
[0, 1]
Regresión
1
GearSwitch (cambio de marcha)
{−1, 0, 1}
Clasificación (3 clases)
3
El modelo final se entrenó con los datos del Mazda MX-5 en el circuito de Barcelona.
Tarea de aprendizaje: multitarea. Se combina una regresión de 3 valores continuos (steer, gas, brake) con una clasificación de 3 clases (bajar, mantener o subir marcha). Ambas salidas comparten la misma representación aprendida de la imagen y del estado del auto.
2. Generación de la base de datos
2.1 Generación
Los datos se obtuvieron conduciendo manualmente en el simulador Assetto Corsa en sesiones de manejo de 30 minutos 8 sesiones en total. Cada sesión se grabó directamente en video a 30 cuadros por segundo, por lo que una sesión completa equivale a unos 54,000 frames. En paralelo se registraron las acciones y el estado del auto en un archivo CSV mediante el script recorder.py, que lee la telemetría desde la memoria compartida de Assetto Corsa y guarda las columnas  frame_id,  steer, gas, brake, gear y speed. La pantalla se capturó con la librería dxcam y cada frame se escribió al video al mismo tiempo que su fila del CSV. Después, el script VideoDataset.py leyó cada video junto con su CSV y guardó los frames y la telemetría sincronizados en lotes de 1,000 frames, en archivos comprimidos .npz. Se grabaron datos del Mazda MX-5 (Barcelona y Mugello) y del Toyota GT86 (Mugello).
2.2 Procesamiento
1.  Limpieza: solo se conservaron los frames en los que el auto iba a más de 10 km/h y tenía como máximo 2 llantas fuera de la pista; se descartaron los frames detenido, a baja velocidad o fuera de pista.
2.  Imágenes: la captura de pantalla de 1920×1080 se recortó entre las filas 410 y 970 para quitar el cielo y el cofre del auto, y se redimensionó a 320×160 (interpolación INTER_AREA), conservando los 3 canales RGB normalizados dividiendo entre 255, con dimensión final (3, 160, 320).
3.  Variables numéricas: la velocidad y la marcha actual se usaron en sus unidades originales (km/h y número de marcha), sin normalizar.
4.  Balanceo: el histograma de steer se concentra cerca de 0 (conducción en recta) y, en gearSwitch, domina la clase 0 (mantener marcha). No se aplicó submuestreo ni pesos por clase: el modelo se entrenó con los datos tal como se grabaron. 
5.  Etiquetado: steer, gas y brake se usan como valores continuos (regresión). gearSwitch se calculó comparando la marcha de cada frame con la del frame anterior (−1 si bajó, 0 si se mantuvo, +1 si subió) y, sumando 1, se codificó como índice de clase 0, 1, 2 para la clasificación.
2.3 Distribución
Se usó el 90 % de los frames para entrenamiento y el 10 % restante se reservó para validación. La división se hizo en orden, tomando el primer 90 % de los frames sin mezclarlos al azar, porque los frames consecutivos son casi idénticos y mezclarlos inflaría artificialmente el resultado de validación.
Entrenamiento
90 %
Validación
10 %
frame_id,steer,gas,brake,speed_kmh,gear
0,-0.0644,0.5312,0.0,10.33,2
1,-0.0688,0.5312,0.0,11.01,2
2,-0.0743,0.5312,0.0,11.85,2
3,-0.0811,0.5312,0.0,12.69,2
4,-0.0871,0.5312,0.0,13.53,2... (Tiempo restante: 994 KB)
3. Planteamiento del modelo
El modelo (ManitoDriverModel, implementado en PyTorch) tiene dos ramas de entrada que se concatenan en una capa común y terminan en cuatro capas de salida (steer, gas, brake y cambio de marcha). Suma 295,052 parámetros entrenables.
Capa
Tipo
Configuración
Salida
Activación
Parámetros
Entrada imagen
—
RGB, 320×160
(3, 160, 320)
—
0
conv1
Conv2d
6 kernels 32×32, stride 2, padding 0
(6, 65, 145)
ReLU
18,438
conv2
Conv2d
32 kernels 13×13, stride 4, padding 0
(32, 14, 34)
ReLU
32,480
Flatten
—
32 × 14 × 34
15,232
—
0
Entrada numérica
—
Velocidad (km/h) y marcha
2
—
0
Rama numérica
Linear
2 → 16 neuronas
16
Softmax
48
Concatenación (espacio latente)
—
15,232 + 16
15,248
—
0
Capa oculta
Linear
15,248 → 16 neuronas
16
ReLU
243,984
Salida steer
Linear
16 → 1
1
tanh
17
Salida gas
Linear
16 → 1
1
Sigmoide
17
Salida brake
Linear
16 → 1
1
Sigmoide
17
Salida cambio de marcha
Linear
16 → 3
3
Softmax (dentro de la pérdida)
51
Total




295,052
El tamaño de salida de cada capa convolucional se calculó con:
W_2 = \frac{W_1 - K + 2P}{S} + 1, \qquad H_2 = \frac{H_1 - K + 2P}{S} + 1
Funciones de salida: tanh para steer, porque acota a [−1, 1]; sigmoide para gas y brake, porque acota a [0, 1]; softmax para gearSwitch, porque da la probabilidad de cada una de las 3 clases. El softmax se aplica dentro de la función de error al entrenar.
4. Entrenamiento del modelo
Función de error. Se minimiza una pérdida combinada: el error cuadrático medio (MSE) para las salidas de regresión más la entropía cruzada para el cambio de marcha. Las cuatro pérdidas se suman con el mismo peso.
L = \mathrm{MSE}_{steer} + \mathrm{MSE}_{gas} + \mathrm{MSE}_{brake} + \mathrm{CrossEntropy}_{cambio}
Si un lote producía una pérdida no finita (NaN o infinito), se omitía. Al final de cada época se guardaban los pesos si la pérdida total era la menor obtenida hasta ese momento.
Ley de aprendizaje. Se usó el optimizador Adam, que actualiza los pesos con retropropagación del gradiente, con tasa de aprendizaje 0.001.
Hiperparámetros.
Hiperparámetro
Valor
Optimizador
Adam
Tasa de aprendizaje
0.001
Número de épocas
100
Tamaño de lote
1,980 frames (cerca de 1 minuto de grabación)
Inicialización de pesos
Kaiming uniforme (por defecto en PyTorch)
Validación cruzada. La configuración final fue Adam con tasa de aprendizaje 0.001, lotes de 1,980 frames y 100 épocas. [COMPLETAR: si probaron otras configuraciones, agregar una fila por cada una con su resultado.]
Prueba
Tasa de aprendizaje
Tamaño de lote
Épocas
Pérdida total final
Precisión general
1 (final)
0.001
1,980
100
[COMPLETAR]
[COMPLETAR] %
El script de entrenamiento guarda las curvas de error y precisión por época en plots/curvas_entrenamiento.png: error total, error por salida, precisión general y precisión por salida. [COMPLETAR: insertar esa imagen aquí]
5. Resultados experimentales
El script de entrenamiento reporta al final de cada época la pérdida y la precisión de cada salida. Para las salidas continuas, la precisión es el porcentaje de frames cuyo error absoluto queda por debajo de una tolerancia; para el cambio de marcha, el porcentaje de aciertos exactos. Resultados en la última época:
Salida
Criterio de acierto
Pérdida final
Precisión final
Steer
error < 0.025
[COMPLETAR]
[COMPLETAR] %
Gas
error < 0.15
[COMPLETAR]
[COMPLETAR] %
Brake
error < 0.15
[COMPLETAR]
[COMPLETAR] %
Cambio de marcha
clase exacta
[COMPLETAR]
[COMPLETAR] %
General (promedio)
—
[COMPLETAR]
[COMPLETAR] %
Implementación. Los pesos del mejor modelo se guardaron en weights/manito_driver_model_barcelona.pth. El programa independiente inference.py carga esos pesos y conduce el auto en tiempo real dentro de Assetto Corsa:
1.  Captura la pantalla con el mismo recorte y la misma redimensión que en la grabación.
2.  Lee la velocidad y la marcha desde la memoria compartida del juego.
3.  Pasa la imagen y la telemetría por la red para obtener steer, gas, brake y el cambio de marcha.
4.  Envía los controles a un mando virtual de Xbox 360 (librería vgamepad) y presiona A o X para subir o bajar marcha, con 0.5 s de espera mínima entre cambios.
Además suaviza el volante (60 % del valor anterior y 40 % de la predicción) y aplica un asistente de arranque por debajo de 15 km/h. Se activa con F9 y se detiene con F10. [COMPLETAR: captura de una prueba]
6. Conclusiones
El modelo [COMPLETAR: logró / no logró] imitar la conducción humana de forma satisfactoria, con una precisión de [COMPLETAR] % en el cambio de marcha.
Problemas encontrados y posibles soluciones:
• Datos desbalanceados: la mayoría de los frames son en recta y casi siempre se mantiene la marcha. Se podría reducir parte de los frames en recta o usar pesos por clase en la entropía cruzada.
• Validación: las métricas se midieron sobre los datos de entrenamiento. Evaluar en cada época el 10 % reservado daría una medida más honesta de qué tan bien generaliza el modelo.
• Telemetría sin normalizar: la velocidad (decenas de km/h) y la marcha entran sin escalar, y la Softmax de la rama numérica obliga a que sus 16 salidas sumen 1. Normalizar la telemetría y usar ReLU en esa rama podría mejorar el aprendizaje.
• Errores acumulados al conducir: el modelo solo vio conducción correcta y no sabe recuperarse si se desvía. Se podría grabar maniobras de recuperación o aplicar aumento de datos.
• Trabajo futuro: aprovechar las máscaras de segmentación que ya genera el preprocesamiento (asfalto, kerbs, pasto, grava, líneas y cielo) como un cuarto canal de entrada de la CNN, o usar una red recurrente (LSTM) para modelar mejor la secuencia temporal.