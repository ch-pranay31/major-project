# 🌉 BridgeAI — Structural Defect Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Node.js](https://img.shields.io/badge/Node.js-18%2B-green.svg)](https://nodejs.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![YOLOv11](https://img.shields.io/badge/YOLO-v11-orange.svg)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

An enterprise-grade, real-time AI infrastructure health monitoring and concrete defect inspection system for bridges, flyovers, and highways. Integrates fine-tuned computer vision with civil engineering remediation protocols, live model telemetry, acoustic voice diagnostics, and PDF audit reporting.

---

## 🚀 Key Features

- **🎯 Precision Defect Localization**: Fine-tuned on the GYU-DET bridge defect dataset across 6 primary civil defect classes:
  - `cracks` (High Severity)
  - `spalling` (Critical Severity)
  - `exposed_rebar` (Critical Severity)
  - `honeycomb_surface` (High Severity)
  - `rust` (Moderate Severity)
  - `Seepage` (Moderate Severity)
- **⚡ Two-Pass Inference Engine**: Primary detection pass (conf ≥ 0.05) with automated low-confidence rescue pass (conf ≥ 0.02) to prevent false-negative clearings on subtle field anomalies.
- **📈 Auto-Calculating Live Metrics**: Real-time performance dashboard displaying mAP@50, mAP@50-95, precision, recall, rolling latency charts, per-class metrics, and dataset distribution with zero manual tweaking required.
- **🔊 Acoustic Voice Diagnostics**: Spoken diagnostic alerts for site crews using Groq LLM reasoning (`llama-3.3-70b-versatile`) and Google Text-To-Speech (gTTS), with offline civil engineering rule-based fallbacks.
- **📄 Printable PDF Engineering Audit**: Client-side jsPDF generator that formats detected anomalies into an executive structural health report adhering to ACI 546R, ASTM C881, and IRC:SP:35 standards.
- **🗂️ Interactive Dataset Explorer**: Integrated test split browser allowing inspection teams to filter by defect taxonomy and run one-click analysis on real bridge imagery.

---

## 🏛️ System Architecture

```mermaid
flowchart LR
    Client["💻 Client Browser\n(SPA Dashboard)"]
    NodeServer["🟢 Node.js Express\n(:3000 Web & Proxy)"]
    FastAPIServer["⚡ Python FastAPI\n(:8000 Inference Engine)"]
    YOLO["🧠 YOLOv11 Model\n(best.pt Checkpoint)"]
    VoiceEngine["🔊 Voice & LLM Engine\n(Groq + gTTS)"]

    Client -->|HTTP / SPA Navigation| NodeServer
    Client -->|Image Upload & PDF Export| NodeServer
    NodeServer -->|API Proxy| FastAPIServer
    FastAPIServer -->|Inference| YOLO
    FastAPIServer -->|Diagnostic Synthesis| VoiceEngine
```

---

## 🛠️ Quick Start

### Prerequisites
- **Python 3.10+**
- **Node.js 18+ & npm**

### 1. Installation
Clone the repository:
```bash
git clone https://github.com/ch-pranay31/major-project.git
cd major-project
```

Install Python server dependencies:
```bash
pip install -r requirements_server.txt
```

Install Node.js web server dependencies:
```bash
cd web
npm install
cd ..
```

### 2. One-Click Launch
Double-click:
```plaintext
start_all.bat
```
*Or run manually via terminal:*

**Terminal 1 (Backend API):**
```bash
python -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 (Web UI):**
```bash
cd web
node server.js
```

Open your browser at **`http://localhost:3000`**.

---

## ⚙️ Configuration (Optional)

Create a `.env` file in the project root to enable cloud LLM voice synthesis:
```env
# Optional: Groq Cloud API for enhanced spoken audio reasoning
GROQ_API_KEY=gsk_your_groq_api_key_here
```
*(The platform operates with offline civil engineering rule-based reasoning and text-to-speech if no API key is provided).*

---

## 📊 Model Training & Benchmarking

To fine-tune or evaluate the model with data augmentations:
```bash
# Full training run
python train_vision_model.py --epochs 30 --batch 16 --imgsz 320

# Test set benchmark evaluation only
python train_vision_model.py --evaluate-only
```

---

## 📜 Compliance Standards

- **ACI 546R**: Guide to Concrete Repair
- **ACI 224.1R**: Causes, Evaluation, and Repair of Cracks in Concrete Structures
- **ASTM C881**: Standard Specification for Epoxy-Resin-Base Bonding Systems for Concrete
- **ASTM C876**: Standard Test Method for Corrosion Potentials of Uncoated Reinforcing Steel in Concrete
- **IRC:SP:35**: Guidelines for Inspection and Maintenance of Bridges

