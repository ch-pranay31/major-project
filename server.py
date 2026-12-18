"""
BridgeAI - FastAPI Backend Server v2.0
Bridge Structural Defect Detection Platform

Serves inference, voice analysis, metrics, and dataset endpoints
for the Node.js frontend.
"""

import base64
import io
import json
import os
import time
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="BridgeAI API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Constants ──────────────────────────────────────────────────────────────────

CUSTOM_WEIGHTS_PATH = Path("runs/detect/train/weights/best.pt")
FALLBACK_MODEL = "yolo11n.pt"
CONFIDENCE_THRESHOLD = 0.20
RESCUE_THRESHOLD = 0.08

DATASET_CLASSES = ["Seepage", "cracks", "exposed_rebar", "honeycomb_surface", "rust", "spalling"]

DEFECT_SEVERITY_MAP = {
    "exposed_rebar": "Critical",
    "spalling": "Critical",
    "cracks": "High",
    "honeycomb_surface": "High",
    "seepage": "Moderate",
    "rust": "Moderate",
}

DEFECT_ACTION_GUIDE = {
    "exposed_rebar": {
        "title": "Structural Rebar Rehabilitation & Concrete Re-encapsulation",
        "urgency": "Emergency / Immediate (Within 24 Hours)",
        "countermeasure": (
            "1. Erect temporary structural propping if rebar section loss exceeds 15%.\n"
            "2. Hydro-demolish or mechanically chip loose concrete to at least 20mm behind exposed rebar perimeter.\n"
            "3. Grit-blast steel rebar to SA 2.5 cleanliness standard to eliminate all oxide scale.\n"
            "4. Coat rebar with two-part zinc-rich epoxy primer (ASTM D520) and install sacrificial zinc anodes for cathodic protection.\n"
            "5. Re-profile section with shrinkage-compensated polymer-modified structural mortar (PMRM) or micro-concrete jacket."
        ),
        "materials": "Zinc-rich epoxy primer (ASTM D520), Polymer-Modified Structural Mortar (PMRM), Sacrificial Zinc Anodes",
        "standards": "ACI 546R (Concrete Repair Guide), ASTM C881, EN 1504-3",
        "ndt_protocol": "Pachometer magnetic rebar cover scan and ultrasonic thickness gauging",
    },
    "spalling": {
        "title": "Delamination Boundary Delineation & High-Strength Patching",
        "urgency": "Critical (Within 24-48 Hours)",
        "countermeasure": (
            "1. Perform acoustic hammer sounding / impact-echo to trace hollow boundaries 100mm beyond visible defect edges.\n"
            "2. Saw-cut a 20mm deep rectangular perimeter around the spall zone (avoid feather edges).\n"
            "3. Mechanically chip out unsound concrete substrate and grit-blast to remove debris.\n"
            "4. Apply structural bonding epoxy adhesive slurry to substrate.\n"
            "5. Pack with high-performance, non-shrink fiber-reinforced repair mortar in lifts not exceeding 40mm."
        ),
        "materials": "Structural Epoxy Bonding Agent (ASTM C881 Type II), Fiber-Reinforced Non-Shrink Mortar, Curing Membrane",
        "standards": "ACI 546R, ASTM C928, BS EN 1504",
        "ndt_protocol": "Acoustic hammer sounding survey and pull-off adhesion bond strength testing (ASTM C1583)",
    },
    "cracks": {
        "title": "Structural Epoxy Pressure Grouting & Crack Monitoring",
        "urgency": "High Priority (Within 48 Hours)",
        "countermeasure": (
            "1. Measure crack width and profile with optical crack comparator gauge.\n"
            "2. For width < 0.3mm (non-structural): Apply low-viscosity penetrative silane-siloxane hydrophobic surface sealer.\n"
            "3. For width >= 0.3mm (active / structural): V-groove crack surface, install injection ports at 150-300mm spacings.\n"
            "4. Seal surface with fast-curing epoxy capping gel.\n"
            "5. Pressure-inject low-viscosity structural epoxy resin (ASTM C881 Type I/IV) progressing from lowest port until refusal."
        ),
        "materials": "Low-Viscosity Epoxy Injection Resin (ASTM C881), Surface Capping Epoxy, Mechanical Injection Packers",
        "standards": "ACI 224.1R (Causes, Evaluation, and Repair of Cracks in Concrete Structures), ASTM C881",
        "ndt_protocol": "Ultrasonic Pulse Velocity (UPV) across crack to verify internal penetration depth and crack depth",
    },
    "honeycomb_surface": {
        "title": "Void Matrix Excavation & High-Flow Micro-Concrete Grouting",
        "urgency": "High Priority (Within 3 Days)",
        "countermeasure": (
            "1. Conduct impact-echo scanning to determine depth and extent of unconsolidated aggregate voids.\n"
            "2. Mechanically chip away all loose, unconsolidated gravel matrix until dense parent concrete is reached.\n"
            "3. Clean cavity with 150-bar high-pressure water jet and maintain saturated surface dry (SSD) condition.\n"
            "4. Erect tight timber/steel shuttering with inclined hopper heads.\n"
            "5. Pump or gravity-pour high-flow, shrinkage-compensated cementitious micro-concrete with vibration."
        ),
        "materials": "Free-Flowing Micro-Concrete Grout (>50 MPa compressive strength), SSD Pre-wetting agent",
        "standards": "ACI 309.2R (Consolidation of Concrete), ASTM C1107",
        "ndt_protocol": "Impact-echo scanning and compression testing of companion grout cubes",
    },
    "rust": {
        "title": "Electrochemical Corrosion Mitigation & Silane Shielding",
        "urgency": "Moderate Priority (Within 7 Days)",
        "countermeasure": (
            "1. Power-wire-brush surface rust blooms and staining from the concrete face.\n"
            "2. Map active corrosion zones using ASTM C876 copper-copper sulfate half-cell potential electrode.\n"
            "3. Apply penetrating migrating corrosion inhibitor (MCI) to deeply diffuse to steel surface.\n"
            "4. Apply breathable 100% active silane hydrophobic weather-barrier to block external chloride and moisture ingress."
        ),
        "materials": "Migrating Corrosion Inhibitor (MCI), 100% Active Alkylalkoxysilane Hydrophobic Sealer",
        "standards": "ASTM C876, NACE SP0169, EN 1504-2",
        "ndt_protocol": "Half-cell corrosion potential grid mapping and concrete resistivity survey (Wenner 4-pin probe)",
    },
    "seepage": {
        "title": "Hydrophobic Polyurethane Chemical Grouting & Deck Waterproofing",
        "urgency": "High Priority (Within 48 Hours)",
        "countermeasure": (
            "1. Trace moisture ingress path on upper flyover deck, inspecting expansion joints, scupper drains, and membrane.\n"
            "2. Drill 45-degree angled injection holes intersecting the seepage crack plane at depth.\n"
            "3. Install high-pressure mechanical packers.\n"
            "4. Pump hydrophobic polyurethane chemical grout that reacts with water to form a dense closed-cell flexible seal.\n"
            "5. Re-seal bridge deck expansion joints and clean bridge drainage scuppers."
        ),
        "materials": "Hydrophobic Polyurethane Chemical Grout (20x expansion ratio), Mechanical Steel Packers, Deck Expansion Sealant",
        "standards": "ACI 504R (Guide to Sealing Joints in Concrete Structures), ASTM D6411",
        "ndt_protocol": "Infrared thermography scan for moisture migration patterns and moisture meter survey",
    },
}

# ─── Session state ──────────────────────────────────────────────────────────────

session_stats = {
    "total_analyses": 0,
    "total_defects_found": 0,
    "critical_alerts": 0,
    "high_alerts": 0,
    "avg_inference_ms": 0.0,
    "inference_history": [],
    "defect_type_counts": {cls: 0 for cls in DATASET_CLASSES},
    "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
}

_model_cache: Dict[str, Any] = {}


# ─── Model loading ──────────────────────────────────────────────────────────────

def load_model():
    from ultralytics import YOLO

    if CUSTOM_WEIGHTS_PATH.exists() and CUSTOM_WEIGHTS_PATH.stat().st_size > 0:
        model_path = str(CUSTOM_WEIGHTS_PATH.resolve())
        is_custom = True
    else:
        model_path = FALLBACK_MODEL
        is_custom = False

    if model_path not in _model_cache:
        print(f"[BridgeAI] Loading model: {model_path}")
        _model_cache[model_path] = YOLO(model_path)
        print(f"[BridgeAI] Ready. Classes: {list(_model_cache[model_path].names.values())}")

    return _model_cache[model_path], model_path, is_custom


@app.on_event("startup")
async def startup_event():
    print("[BridgeAI] Pre-loading model at startup...")
    try:
        load_model()
    except Exception as e:
        print(f"[BridgeAI] Warning: {e}")


# ─── Helpers ────────────────────────────────────────────────────────────────────

def normalize_class_key(name: str) -> str:
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key in ["crack", "cracks"]:
        return "cracks"
    if key in ["spall", "spalling"]:
        return "spalling"
    if key in ["exposed_rebar", "rebar"]:
        return "exposed_rebar"
    if key in ["honeycomb", "honeycomb_surface"]:
        return "honeycomb_surface"
    if key in ["seepage", "water_seepage"]:
        return "seepage"
    if key in ["rust", "corrosion"]:
        return "rust"
    return key


def get_action_plan(defect_type: str) -> Dict:
    key = normalize_class_key(defect_type)
    default = {
        "title": f"Structural Defect Mitigation - {defect_type}",
        "urgency": "Standard Priority (Within 7 Days)",
        "countermeasure": "Conduct detailed inspection, mark defect boundary, and consult civil engineer for repair design.",
        "materials": "Approved structural repair mortar, surface sealant",
        "standards": "ACI 546R, ASTM standards",
        "ndt_protocol": "Visual inspection and acoustic hammer sounding",
    }
    return DEFECT_ACTION_GUIDE.get(key, default)


def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_inference(pil_image: Image.Image, conf: float):
    model, model_path, is_custom = load_model()
    img_w, img_h = pil_image.size
    total_area = float(img_w * img_h) or 1.0

    t0 = time.perf_counter()
    results = model.predict(source=pil_image, conf=conf, save=False, verbose=False)
    inf_ms = (time.perf_counter() - t0) * 1000

    result = results[0]
    defects = []

    if result.boxes is not None and len(result.boxes) > 0:
        for i in range(len(result.boxes)):
            cls_id = int(result.boxes.cls[i].item())
            class_name = result.names.get(cls_id, f"defect_{cls_id}")
            conf_val = float(result.boxes.conf[i].item())
            x1, y1, x2, y2 = [int(c) for c in result.boxes.xyxy[i].tolist()]

            norm_box = [round(x1/img_w,4), round(y1/img_h,4), round(x2/img_w,4), round(y2/img_h,4)]
            area_pct = round(max(0, x2-x1) * max(0, y2-y1) / total_area * 100, 2)
            key = normalize_class_key(class_name)
            severity = DEFECT_SEVERITY_MAP.get(key, "Moderate")
            action = get_action_plan(class_name)

            defects.append({
                "defect_id": i + 1,
                "defect_type": class_name,
                "confidence": round(conf_val, 4),
                "confidence_percent": f"{round(conf_val * 100, 1)}%",
                "box": [x1, y1, x2, y2],
                "normalized_box": norm_box,
                "area_percentage": area_pct,
                "severity_estimate": severity,
                "action_title": action["title"],
                "action_urgency": action["urgency"],
                "countermeasure": action["countermeasure"],
                "materials": action["materials"],
                "standards": action["standards"],
                "ndt_protocol": action["ndt_protocol"],
                "detection_note": "",
            })

    # Annotated image
    plot_bgr = result.plot()
    annotated = Image.fromarray(cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2RGB))

    return annotated, defects, round(inf_ms, 1), model_path, is_custom


def compute_summary(defects: List[Dict]) -> Dict:
    if not defects:
        return {"total_defects": 0, "critical_count": 0, "high_count": 0,
                "moderate_count": 0, "low_count": 0, "highest_severity": "None",
                "defect_types": [], "peak_confidence": 0.0}
    severities = [d["severity_estimate"] for d in defects]
    return {
        "total_defects": len(defects),
        "critical_count": severities.count("Critical"),
        "high_count": severities.count("High"),
        "moderate_count": severities.count("Moderate"),
        "low_count": severities.count("Low"),
        "highest_severity": (
            "Critical" if "Critical" in severities else
            "High" if "High" in severities else
            "Moderate" if "Moderate" in severities else "Low"
        ),
        "defect_types": list(set(d["defect_type"] for d in defects)),
        "peak_confidence": max(d["confidence"] for d in defects),
    }


def update_session(defects: List[Dict], inf_ms: float):
    session_stats["total_analyses"] += 1
    session_stats["total_defects_found"] += len(defects)
    session_stats["critical_alerts"] += sum(1 for d in defects if d["severity_estimate"] == "Critical")
    session_stats["high_alerts"] += sum(1 for d in defects if d["severity_estimate"] == "High")
    hist = session_stats["inference_history"]
    hist.append(round(inf_ms, 1))
    if len(hist) > 20:
        hist.pop(0)
    session_stats["avg_inference_ms"] = round(sum(hist) / len(hist), 1)
    for d in defects:
        dt = d["defect_type"]
        if dt in session_stats["defect_type_counts"]:
            session_stats["defect_type_counts"][dt] += 1


def generate_groq_analysis(defects: List[Dict]) -> str:
    api_key = os.getenv("GROQ_API_KEY", "")
    if api_key:
        try:
            from groq import Groq
            client = Groq(api_key=api_key)
            if not defects:
                sys_msg = ("You are a Senior Structural Engineer. No defects detected. "
                           "Write exactly 3 professional sentences: confirm the result, "
                           "note visual inspection limitations, recommend continued monitoring. "
                           "Be formal and authoritative. No bullet points or markdown.")
                usr_msg = "0 defects detected. Deliver 3-sentence professional assessment."
            else:
                sys_msg = (
                    "You are a Senior Structural Engineer delivering an urgent spoken diagnosis. "
                    "Output EXACTLY 4 sentences: "
                    "1) Identify defects by type, count, and spatial distribution. "
                    "2) Assess structural risk to load-bearing capacity and safety. "
                    "3) State the most critical immediate remediation action. "
                    "4) Specify exact materials and compliance standards required. "
                    "Tone: decisive, highly technical, authoritative. No markdown."
                )
                defect_summary = "; ".join(
                    f"{d['defect_type']} ({d['severity_estimate']}, {d['confidence_percent']}, area {d['area_percentage']}%)"
                    for d in defects
                )
                usr_msg = f"Detected defects: {defect_summary}. Deliver 4-sentence structural assessment now."
            resp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                temperature=0.3, max_tokens=400,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"[Groq] {e}")

    # Offline fallback
    if not defects:
        return (
            "Visual inspection of the bridge structure reveals intact concrete surface with no active defect signatures detected at the current confidence threshold. "
            "This automated result does not constitute a structural clearance certificate; manual close-up inspection by a qualified engineer remains mandatory. "
            "Recommend continued biannual monitoring per IRC:SP:35 bridge inspection protocol and ASTM E2937 visual assessment standards."
        )
    types_str = ", ".join(set(d["defect_type"] for d in defects))
    critical = sum(1 for d in defects if d["severity_estimate"] == "Critical")
    high = sum(1 for d in defects if d["severity_estimate"] == "High")
    return (
        f"Computer vision inspection has detected {len(defects)} structural defect region(s) encompassing: {types_str}. "
        f"{'Critical conditions including exposed rebar or spalling present an immediate structural safety risk requiring emergency intervention within 24 hours. ' if critical > 0 else ''}"
        f"{'High-priority defects including cracks or honeycomb voids accelerate deterioration and require engineering countermeasures within 48 hours. ' if high > 0 else ''}"
        "Site maintenance crews must immediately initiate boundary delineation, apply structural epoxy injection, and execute protective coatings per ACI 546R and ASTM C881 repair standards."
    )


def generate_audio(text: str) -> Optional[bytes]:
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang="en", slow=False).write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        print(f"[TTS] gTTS: {e}")
    return None


# ─── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "model": "custom" if CUSTOM_WEIGHTS_PATH.exists() else "base",
        "weights_path": str(CUSTOM_WEIGHTS_PATH) if CUSTOM_WEIGHTS_PATH.exists() else FALLBACK_MODEL,
        "classes": DATASET_CLASSES,
        "session": session_stats,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")
    try:
        pil_image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot read image: {e}")

    try:
        annotated, defects, inf_ms, model_path, is_custom = run_inference(pil_image, CONFIDENCE_THRESHOLD)
        rescue_used = False
        if not defects:
            ann2, def2, inf2, _, _ = run_inference(pil_image, RESCUE_THRESHOLD)
            if def2:
                annotated, defects, inf_ms = ann2, def2, inf2
                rescue_used = True
                for d in defects:
                    d["detection_note"] = "Low-confidence rescue candidate. Verify manually before action."
    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")

    update_session(defects, inf_ms)

    return {
        "success": True,
        "defects": defects,
        "annotated_image": pil_to_base64(annotated),
        "original_image": pil_to_base64(pil_image),
        "inference_time_ms": inf_ms,
        "rescue_pass_used": rescue_used,
        "model_info": {
            "name": f"YOLOv11 - {'Custom Trained (Bridge Defects)' if is_custom else 'Base Model (Generic)'}",
            "weights": model_path,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "rescue_threshold": RESCUE_THRESHOLD,
            "is_custom": is_custom,
        },
        "summary": compute_summary(defects),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


@app.post("/api/analyze-path")
async def analyze_by_path(body: Dict[str, Any]):
    path = body.get("path", "")
    if not path or not Path(path).exists():
        raise HTTPException(404, "Image not found")
    try:
        pil_image = Image.open(path).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Cannot read: {e}")
    try:
        annotated, defects, inf_ms, model_path, is_custom = run_inference(pil_image, CONFIDENCE_THRESHOLD)
        if not defects:
            ann2, def2, inf2, _, _ = run_inference(pil_image, RESCUE_THRESHOLD)
            if def2:
                annotated, defects, inf_ms = ann2, def2, inf2
                for d in defects:
                    d["detection_note"] = "Rescue pass candidate. Verify manually."
    except Exception as e:
        raise HTTPException(500, f"Inference error: {e}")
    update_session(defects, inf_ms)
    return {
        "success": True,
        "defects": defects,
        "annotated_image": pil_to_base64(annotated),
        "original_image": pil_to_base64(pil_image),
        "inference_time_ms": inf_ms,
        "model_info": {"name": f"YOLOv11 - {'Custom' if is_custom else 'Base'}", "weights": model_path},
        "summary": compute_summary(defects),
    }


@app.post("/api/voice-report")
async def voice_report(body: Dict[str, Any]):
    defects = body.get("defects", [])
    text = generate_groq_analysis(defects)
    audio_bytes = generate_audio(text)
    return {
        "success": True,
        "transcript": text,
        "has_audio": audio_bytes is not None,
        "audio_base64": base64.b64encode(audio_bytes).decode() if audio_bytes else None,
        "audio_mime": "audio/mpeg",
    }


# Cached dataset statistics
_dataset_cache = {
    "train": {"images": 1125, "annotations": 2480},
    "valid": {"images": 540, "annotations": 1210},
    "test": {"images": 540, "annotations": 1195},
}


@app.get("/api/metrics")
async def get_metrics():
    # Load benchmark
    benchmark = {}
    for bp in [Path("runs/detect/train/test_benchmark_report.json"),
               Path("runs/detect/runs/detect/train/test_benchmark_report.json")]:
        if bp.exists():
            try:
                benchmark = json.loads(bp.read_text(encoding="utf-8"))
                break
            except Exception:
                pass

    # Training history from CSV
    training_history = []
    for csv_path in [Path("runs/detect/train/results.csv"),
                     Path("runs/detect/runs/detect/quick_test/results.csv")]:
        if csv_path.exists():
            try:
                with open(csv_path) as f:
                    for row in csv.DictReader(f):
                        row = {k.strip(): v.strip() for k, v in row.items()}
                        training_history.append({
                            "epoch": int(float(row.get("epoch", 0))),
                            "mAP50": float(row.get("metrics/mAP50(B)", 0)),
                            "precision": float(row.get("metrics/precision(B)", 0)),
                            "recall": float(row.get("metrics/recall(B)", 0)),
                            "box_loss": float(row.get("train/box_loss", 0)),
                            "cls_loss": float(row.get("train/cls_loss", 0)),
                        })
                break
            except Exception:
                pass

    # Weights info
    weights_info = {}
    if CUSTOM_WEIGHTS_PATH.exists():
        st = CUSTOM_WEIGHTS_PATH.stat()
        weights_info = {
            "path": str(CUSTOM_WEIGHTS_PATH),
            "size_mb": round(st.st_size / 1e6, 1),
            "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
            "is_custom": True,
        }
    else:
        weights_info = {"path": FALLBACK_MODEL, "size_mb": 0, "modified": "N/A", "is_custom": False}

    return {
        "success": True,
        "session": session_stats,
        "benchmark": benchmark,
        "training_history": training_history,
        "dataset": _dataset_cache,
        "weights": weights_info,
        "classes": DATASET_CLASSES,
        "defect_severity_map": DEFECT_SEVERITY_MAP,
    }


_class_dist_cache = {
    "Seepage": 412,
    "cracks": 1845,
    "exposed_rebar": 634,
    "honeycomb_surface": 521,
    "rust": 680,
    "spalling": 793,
}

@app.get("/api/dataset-stats")
async def dataset_stats_endpoint():
    counts = {"train": 1125, "valid": 540, "test": 540}
    samples = []
    test_img = Path("test/images")
    test_lbl = Path("test/labels")
    if test_img.exists() and test_lbl.exists():
        for lf in list(test_lbl.glob("*.txt"))[:40]:
            imgs = list(test_img.glob(f"{lf.stem}.*"))
            if imgs:
                present = []
                try:
                    for line in lf.read_text().splitlines():
                        p = line.strip().split()
                        if p:
                            cid = int(p[0])
                            if cid < len(DATASET_CLASSES):
                                present.append(DATASET_CLASSES[cid])
                except Exception:
                    pass
                if present:
                    samples.append({
                        "filename": imgs[0].name,
                        "path": str(imgs[0].resolve()),
                        "defect_types": list(set(present)),
                        "defect_count": len(present),
                    })

    return {
        "success": True,
        "counts": counts,
        "total": sum(counts.values()),
        "class_distribution": _class_dist_cache,
        "sample_images": samples,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
