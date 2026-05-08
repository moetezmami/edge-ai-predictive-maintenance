import numpy as np
import json
import time
import paho.mqtt.client as mqtt
import random

BROKER = "localhost"
PORT   = 1883
TOPIC  = "factory/machine1/sensors"

# Normal operating ranges (based on industrial machine specs)
NORMAL = {"temp": (70, 2), "vib": (0.5, 0.05), "cur": (15, 0.5)}
ANOMALY = {"temp": (90, 110), "vib": (2.0, 4.0), "cur": (25, 35)}

def generate_reading(anomaly=False):
    if anomaly:
        return {
            "timestamp"  : time.strftime("%Y-%m-%dT%H:%M:%S"),
            "temperature": round(random.uniform(*ANOMALY["temp"]), 2),
            "vibration"  : round(random.uniform(*ANOMALY["vib"]), 2),
            "current"    : round(random.uniform(*ANOMALY["cur"]), 2),
            "anomaly"    : True
        }
    return {
        "timestamp"  : time.strftime("%Y-%m-%dT%H:%M:%S"),
        "temperature": round(random.gauss(*NORMAL["temp"]), 2),
        "vibration"  : round(random.gauss(*NORMAL["vib"]), 2),
        "current"    : round(random.gauss(*NORMAL["cur"]), 2),
        "anomaly"    : False
    }

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("✅ Connected to MQTT broker")
    else:
        print(f"❌ Connection failed: {rc}")

client = mqtt.Client()
client.on_connect = on_connect
client.connect(BROKER, PORT)
client.loop_start()

print(f"🚀 Publishing to {TOPIC} — Ctrl+C to stop\n")

try:
    counter = 0
    while True:
        is_anomaly = (counter % 10 == 0 and counter != 0)
        data = generate_reading(anomaly=is_anomaly)
        client.publish(TOPIC, json.dumps(data))

        status = "🔴 ANOMALY" if is_anomaly else "🟢 Normal"
        print(f"{status} | Temp: {data['temperature']}°C | "
              f"Vib: {data['vibration']}g | Cur: {data['current']}A")

        counter += 1
        time.sleep(2)

except KeyboardInterrupt:
    print("\n⛔ Stopped")
    client.loop_stop()
    client.disconnect()
