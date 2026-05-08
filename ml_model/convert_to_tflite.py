import numpy as np
import pickle

# Load trained Random Forest
with open("ml_model/model.pkl", "rb") as f:
    rf_model = pickle.load(f)

np.random.seed(42)
n = 10000

# Generate distillation dataset — RF labels synthetic inputs
normal = np.column_stack([
    np.random.normal(70, 3, int(n * 0.8)),
    np.random.normal(0.5, 0.08, int(n * 0.8)),
    np.random.normal(15, 0.8, int(n * 0.8))
])

anomaly = np.column_stack([
    np.random.uniform(88, 115, int(n * 0.2)),
    np.random.uniform(1.8, 4.5, int(n * 0.2)),
    np.random.uniform(24, 36, int(n * 0.2))
])

X = np.vstack([normal, anomaly]).astype(np.float32)
y = rf_model.predict(X)

print(f"✅ Distillation data: {len(X)} samples")
print(f"   Normal: {(y==0).sum()} | Anomaly: {(y==1).sum()}")

try:
    import tensorflow as tf

    # Small network — designed for edge deployment
    # 3 inputs → 16 → 8 → 1 output
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(3,)),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X, y, epochs=20, batch_size=32, verbose=0)

    loss, acc = model.evaluate(X, y, verbose=0)
    print(f"✅ Neural net accuracy: {acc*100:.2f}%")

    # Convert and quantize for edge deployment
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    with open("ml_model/anomaly_detector.tflite", "wb") as f:
        f.write(tflite_model)

    print(f"✅ Saved → ml_model/anomaly_detector.tflite ({len(tflite_model)/1024:.1f} KB)")

except ImportError:
    # No TF available — export data for Colab conversion
    np.save("ml_model/X_distill.npy", X)
    np.save("ml_model/y_distill.npy", y)
    print("💾 TF not available — use Google Colab for conversion")
