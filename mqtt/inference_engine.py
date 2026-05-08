import json
import numpy as np
import paho.mqtt.client as mqtt
import tflite_runtime.interpreter as tflite

BROKER       = "localhost"
PORT         = 1883
SENSOR_TOPIC = "factory/machine1/sensors"
ALERT_TOPIC  = "factory/machine1/alerts"
RESULT_TOPIC = "factory/machine1/results"

# Load TFLite model — 2.8KB, runs entirely on-device
interpreter = tflite.Interpreter(model_path="ml_model/anomaly_detector.tflite")
interpreter.allocate_tensors()

input_details  = interpreter.get_input_details()
output_details = interpreter.get_output_details()

def run_inference(temp, vib, cur):
    input_data = np.array([[temp, vib, cur]], dtype=np.float32)
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    confidence = float(interpreter.get_tensor(output_details[0]['index'])[0][0])
    return (1 if confidence > 0.5 else 0), confidence

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        client.subscribe(SENSOR_TOPIC)
        print(f"✅ Connected — listening on {SENSOR_TOPIC}\n")

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
        pred, conf = run_inference(
            data["temperature"],
            data["vibration"],
            data["current"]
        )

        result = {
            "timestamp"  : data["timestamp"],
            "temperature": data["temperature"],
            "vibration"  : data["vibration"],
            "current"    : data["current"],
            "prediction" : "ANOMALY" if pred == 1 else "NORMAL",
            "confidence" : round(conf * 100, 2),
            "alert"      : pred == 1
        }

        client.publish(RESULT_TOPIC, json.dumps(result))

        status = "🔴 ANOMALY" if pred == 1 else "🟢 Normal"
        print(f"{status} | {data['timestamp']} | "
              f"Temp: {data['temperature']}°C | "
              f"Vib: {data['vibration']}g | "
              f"Cur: {data['current']}A | "
              f"Conf: {conf*100:.1f}%")

        # Publish dedicated alert for anomalies
        if pred == 1:
            client.publish(ALERT_TOPIC, json.dumps({
                "timestamp"  : data["timestamp"],
                "message"    : "⚠️ MACHINE ANOMALY DETECTED",
                "temperature": data["temperature"],
                "vibration"  : data["vibration"],
                "current"    : data["current"],
                "confidence" : round(conf * 100, 2)
            }))
            print(f"   🚨 Alert → {ALERT_TOPIC}")

    except Exception as e:
        print(f"❌ Error: {e}")

client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT)

print("🚀 Edge AI Inference Engine started")
client.loop_forever()
