# Edge AI Predictive Maintenance System

A fully simulated industrial IoT pipeline that detects machine anomalies
in real time using a TinyML model running locally — no cloud required.

## Architecture
Sensor Simulator → MQTT → Edge AI Inference Engine → MQTT → Node-RED Dashboard
## Tech Stack

- **Python** — sensor simulation & ML pipeline
- **TinyML / TFLite** — 2.8KB anomaly detection model (edge inference)
- **Random Forest** — trained on 5000 synthetic sensor samples
- **MQTT (Mosquitto)** — real-time message broker
- **Node-RED** — live monitoring dashboard
- **Embedded Linux (Ubuntu)** — deployment environment

## Project Structure
edge-ai-predictive-maintenance/
├── sensor_simulator/
│   └── simulator.py          # Simulates temperature, vibration, current
├── ml_model/
│   ├── generate_dataset.py   # Generates 5000 labeled sensor samples
│   ├── train_model.py        # Trains Random Forest (100% accuracy)
│   ├── convert_to_tflite.py  # Distills to neural net + TFLite conversion
│   └── anomaly_detector.tflite  # 2.8KB edge-ready model
├── mqtt/
│   └── inference_engine.py   # Edge AI inference + MQTT alert publisher
└── README.md
## How It Works

1. **Sensor Simulator** generates readings every 2 seconds
   - Normal: ~70°C / 0.5g / 15A
   - Anomaly: ~100°C / 3.5g / 30A (10% of readings)

2. **Inference Engine** subscribes to MQTT, runs each reading through
   the TFLite model locally, and publishes alerts on anomaly detection

3. **Node-RED Dashboard** displays live sensor values and AI predictions

## Model Performance

- Algorithm: Random Forest → distilled to Neural Network → TFLite
- Training samples: 5000 (80% normal, 20% anomaly)
- Accuracy: 100% on test set
- Model size: 2.8 KB (edge-deployable)

## Quick Start

```bash
# Install dependencies
pip install numpy pandas scikit-learn paho-mqtt==1.6.1 matplotlib tflite-runtime

# Start MQTT broker
sudo systemctl start mosquitto

# Terminal 1 — Start inference engine
python mqtt/inference_engine.py

# Terminal 2 — Start sensor simulator
python sensor_simulator/simulator.py

# Open dashboard
http://127.0.0.1:1880/ui
```

## Author

**Moataz Bellah Mami** — Engineering Student @ INSAT  
Embedded Systems · IoT · TinyML · Embedded Linux

