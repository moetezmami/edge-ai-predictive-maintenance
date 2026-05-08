import numpy as np
import pandas as pd
import random

random.seed(42)
np.random.seed(42)

NUM_SAMPLES   = 5000
ANOMALY_RATIO = 0.2

data = []

for _ in range(NUM_SAMPLES):
    is_anomaly = random.random() < ANOMALY_RATIO

    if is_anomaly:
        row = {
            "temperature": round(random.uniform(88, 115), 2),
            "vibration"  : round(random.uniform(1.8, 4.5), 2),
            "current"    : round(random.uniform(24, 36), 2),
            "label"      : 1
        }
    else:
        row = {
            "temperature": round(random.gauss(70, 3), 2),
            "vibration"  : round(random.gauss(0.5, 0.08), 2),
            "current"    : round(random.gauss(15, 0.8), 2),
            "label"      : 0
        }
    data.append(row)

df = pd.DataFrame(data)
df.to_csv("ml_model/sensor_dataset.csv", index=False)

print(f"✅ {NUM_SAMPLES} samples generated")
print(f"   Normal: {len(df[df['label']==0])} | Anomaly: {len(df[df['label']==1])}")
print(f"   Saved → ml_model/sensor_dataset.csv")
