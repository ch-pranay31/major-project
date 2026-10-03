"""
Vision Module for Agentic AI Flyover Maintenance System.

Handles YOLOv11 inference on bridge inspection imagery, defect bounding box
annotation, structured spatial telemetry extraction, and civil engineering action mapping.
"""

import os
import glob
from pathlib import Path
from typing import Dict, List, Tuple, Union, Any, Optional
import numpy as np
from PIL import Image, ImageDraw
import cv2

# Global cached model reference
_MODEL_CACHE: Dict[str, Any] = {}

# Custom trained weights path produced by train_vision_model.py
CUSTOM_WEIGHTS_PATH = Path("runs/detect/train/weights/best.pt")
FALLBACK_MODEL_NAME = "yolo11n.pt"

# GYU-DET 6 Defect Classes
DATASET_CLASSES = ['Seepage', 'cracks', 'exposed_rebar', 'honeycomb_surface', 'rust', 'spalling']

# Defect severity mapping for civil engineering risk assessment
DEFECT_SEVERITY_MAP = {
    "exposed_rebar": "Critical",
    "rebar": "Critical",
    "spalling": "Critical",
    "cracks": "High",
    "crack": "High",
    "honeycomb_surface": "High",
    "honeycomb": "High",
    "seepage": "Moderate",
    "rust": "Moderate",
    "corrosion": "Moderate",
    "delamination": "High",
    "efflorescence": "Low",
    "void": "High",
}

# Standardized Civil Engineering Countermeasure Action Guide (ASTM / ACI / IRC standards)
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


def get_vision_model(custom_path: Union[str, Path] = CUSTOM_WEIGHTS_PATH) -> Tuple[Any, str, bool]:
    """
    Load YOLOv11 model with automatic fallback.

    1. Checks if custom trained weights (best.pt) exist.
    2. If not found, falls back to the pretrained base model (yolo11n.pt).

    Returns:
        tuple: (model_instance, loaded_model_identifier, is_fallback_boolean)
    """
    from ultralytics import YOLO

    custom_weights_file = Path(custom_path)
    
    if custom_weights_file.exists() and custom_weights_file.stat().st_size > 0:
        model_id = str(custom_weights_file.resolve())
        is_fallback = False
        if model_id not in _MODEL_CACHE:
            print(f"[VisionAgent] Loading custom trained bridge defect model from: {model_id}")
            _MODEL_CACHE[model_id] = YOLO(model_id)
        return _MODEL_CACHE[model_id], model_id, is_fallback
    else:
        model_id = FALLBACK_MODEL_NAME
        is_fallback = True
        if model_id not in _MODEL_CACHE:
            print(f"[VisionAgent] Custom weights not found at '{custom_weights_file}'.")
            print(f"[VisionAgent] Gracefully falling back to base YOLOv11 model: {FALLBACK_MODEL_NAME}")
            _MODEL_CACHE[model_id] = YOLO(model_id)
        return _MODEL_CACHE[model_id], model_id, is_fallback


def prepare_image_input(image: Union[Image.Image, np.ndarray, bytes, str, Path]) -> Image.Image:
    """Normalize input image to a PIL Image in RGB format."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    elif isinstance(image, np.ndarray):
        if len(image.shape) == 2:
            return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
        elif image.shape[2] == 3:
            return Image.fromarray(image)
        elif image.shape[2] == 4:
            return Image.fromarray(image).convert("RGB")
    elif isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    elif hasattr(image, "read"):
        return Image.open(image).convert("RGB")
    elif isinstance(image, bytes):
        import io
        return Image.open(io.BytesIO(image)).convert("RGB")
    
    raise ValueError(f"Unsupported image input type: {type(image)}")


def normalize_class_key(class_name: str) -> str:
    """Normalize class names across variations."""
    key = class_name.lower().replace("-", "_").replace(" ", "_")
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


def get_defect_action_plan(defect_type: str) -> Dict[str, str]:
    """Retrieve civil engineering action plan for a given defect type."""
    norm_key = normalize_class_key(defect_type)
    default_plan = {
        "title": f"Structural Defect Mitigation - {defect_type}",
        "urgency": "Standard Priority (Within 7 Days)",
        "countermeasure": "Conduct detailed structural inspection, mark defect boundary, and consult civil engineer for repair design.",
        "materials": "Approved structural repair mortar, surface sealant",
        "standards": "ACI 546R, ASTM standards",
        "ndt_protocol": "Visual inspection and acoustic hammer sounding",
    }
    return DEFECT_ACTION_GUIDE.get(norm_key, default_plan)


def analyze_bridge_image(
    image: Union[Image.Image, np.ndarray, Any],
    confidence_threshold: float = 0.25,
    custom_weights_path: Union[str, Path] = CUSTOM_WEIGHTS_PATH,
) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """
    Run YOLOv11 inference on bridge inspection image.

    Returns:
        tuple: (annotated_image: PIL.Image, defect_json: list of defect dicts)
    """
    pil_image = prepare_image_input(image)
    img_w, img_h = pil_image.size
    total_area = float(img_w * img_h) if (img_w * img_h) > 0 else 1.0

    model, model_id, is_fallback = get_vision_model(custom_weights_path)

    # Perform inference
    results = model.predict(
        source=pil_image,
        conf=confidence_threshold,
        save=False,
        verbose=False,
    )

    result = results[0]
    defect_list: List[Dict[str, Any]] = []

    # Parse detected bounding boxes
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes
        names = result.names

        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            class_name = names.get(cls_id, f"defect_class_{cls_id}")
            conf = float(boxes.conf[i].item())
            xyxy = [int(coord) for coord in boxes.xyxy[i].tolist()]
            x1, y1, x2, y2 = xyxy

            # Compute normalized coordinates
            norm_box = [
                round(x1 / img_w, 4),
                round(y1 / img_h, 4),
                round(x2 / img_w, 4),
                round(y2 / img_h, 4),
            ]

            # Compute area percentage
            box_area = max(0, x2 - x1) * max(0, y2 - y1)
            area_pct = round((box_area / total_area) * 100.0, 2)

            # Map severity and action plan
            norm_key = normalize_class_key(class_name)
            severity = DEFECT_SEVERITY_MAP.get(norm_key, "Moderate")
            action_plan = get_defect_action_plan(class_name)

            defect_record = {
                "defect_id": i + 1,
                "defect_type": class_name,
                "confidence": round(conf, 3),
                "confidence_percent": f"{round(conf * 100, 1)}%",
                "box": [x1, y1, x2, y2],
                "normalized_box": norm_box,
                "area_percentage": area_pct,
                "severity_estimate": severity,
                "action_title": action_plan["title"],
                "action_urgency": action_plan["urgency"],
                "countermeasure": action_plan["countermeasure"],
                "materials": action_plan["materials"],
                "standards": action_plan["standards"],
                "ndt_protocol": action_plan["ndt_protocol"],
            }
            defect_list.append(defect_record)

    # Generate annotated image
    plot_bgr = result.plot()
    plot_rgb = cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2RGB)
    annotated_pil = Image.fromarray(plot_rgb)

    return annotated_pil, defect_list


def get_dataset_sample_images(
    split: str = "test",
    defect_filter: Optional[str] = None,
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """
    Intelligently query real bridge inspection images from the local dataset.

    Args:
        split: 'test', 'valid', or 'train'
        defect_filter: Filter for specific defect class ('cracks', 'spalling', etc.) or None for all
        limit: Maximum number of sample image candidates to return

    Returns:
        List of dicts with image_path, label_path, defect_types_present, defect_count
    """
    base_dir = Path(split)
    img_dir = base_dir / "images"
    lbl_dir = base_dir / "labels"

    if not img_dir.exists() or not lbl_dir.exists():
        return []

    label_files = glob.glob(str(lbl_dir / "*.txt"))
    candidates = []

    for lf_str in label_files:
        lf = Path(lf_str)
        # Find matching image
        img_name_stem = lf.stem
        img_candidates = list(img_dir.glob(f"{img_name_stem}.*"))
        if not img_candidates:
            continue
        
        img_path = img_candidates[0]

        # Parse labels to discover defect types present
        present_classes = []
        with open(lf, "r") as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    try:
                        cid = int(parts[0])
                        cname = DATASET_CLASSES[cid] if cid < len(DATASET_CLASSES) else str(cid)
                        present_classes.append(cname)
                    except ValueError:
                        pass

        if not present_classes:
            continue

        if defect_filter:
            norm_filter = normalize_class_key(defect_filter)
            present_norms = [normalize_class_key(c) for c in present_classes]
            if norm_filter not in present_norms:
                continue

        candidates.append({
            "image_path": str(img_path.resolve()),
            "label_path": str(lf.resolve()),
            "filename": img_path.name,
            "defect_types": list(set(present_classes)),
            "defect_count": len(present_classes),
        })

        if len(candidates) >= limit:
            break

    return candidates


def load_ground_truth_annotated(image_path: str, label_path: str) -> Tuple[Image.Image, List[Dict[str, Any]]]:
    """
    Draw ground truth bounding boxes from YOLO label file onto the image.
    Enables side-by-side Ground Truth vs Model Prediction comparison.
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)

    gt_defects = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for i, line in enumerate(f):
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    xc = float(parts[1]) * w
                    yc = float(parts[2]) * h
                    bw = float(parts[3]) * w
                    bh = float(parts[4]) * h

                    x1 = int(xc - bw / 2)
                    y1 = int(yc - bh / 2)
                    x2 = int(xc + bw / 2)
                    y2 = int(yc + bh / 2)

                    cname = DATASET_CLASSES[cid] if cid < len(DATASET_CLASSES) else f"class_{cid}"
                    draw.rectangle([x1, y1, x2, y2], outline="#10b981", width=3)
                    draw.text((x1 + 4, max(0, y1 - 15)), f"GT: {cname}", fill="#10b981")

                    gt_defects.append({
                        "id": i + 1,
                        "class_name": cname,
                        "box": [x1, y1, x2, y2],
                    })

    return img, gt_defects


if __name__ == "__main__":
    print("Testing updated vision_agent module...")
    samples = get_dataset_sample_images("test", limit=3)
    print(f"Found {len(samples)} test samples from local dataset:")
    for s in samples:
        print(f" - {s['filename']}: classes={s['defect_types']}")
