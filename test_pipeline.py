"""
Automated Pipeline Verification Script for Agentic AI Flyover Maintenance System.
Tests imports, dataset integrity, vision model inference on real test images,
action plan generation, and syntax compilation.
"""

import sys
import os
from pathlib import Path
from PIL import Image

def test_imports():
    print("[1/6] Testing package imports...")
    import ultralytics
    import openai
    import streamlit
    import cv2
    import PIL
    import dotenv
    import pandas
    print(f"      ultralytics: {ultralytics.__version__}")
    print(f"      openai: {openai.__version__}")
    print(f"      streamlit: {streamlit.__version__}")
    print(f"      pandas: {pandas.__version__}")
    print(f"      opencv: {cv2.__version__}")
    print(f"      Pillow: {PIL.__version__}")
    print("      All required packages imported successfully.")

def test_dataset_integrity():
    print("[2/6] Testing local dataset integrity (train, valid, test)...")
    for split in ['train', 'valid', 'test']:
        img_dir = Path(split) / "images"
        lbl_dir = Path(split) / "labels"
        assert img_dir.exists(), f"Missing directory: {img_dir}"
        assert lbl_dir.exists(), f"Missing directory: {lbl_dir}"
        n_imgs = len(list(img_dir.glob("*.*")))
        n_lbls = len(list(lbl_dir.glob("*.txt")))
        print(f"      {split.upper()}: {n_imgs} images, {n_lbls} labels verified.")
        assert n_imgs > 0, f"No images found in {img_dir}"

def test_vision_on_real_image():
    print("[3/6] Testing vision_agent on a real test split image...")
    from vision_agent import get_dataset_sample_images, analyze_bridge_image, load_ground_truth_annotated
    
    samples = get_dataset_sample_images("test", limit=1)
    assert len(samples) > 0, "No test samples discovered!"
    sample = samples[0]
    print(f"      Loading real test image: {sample['filename']} (True classes: {sample['defect_types']})")

    # Test Ground Truth Loader
    gt_img, gt_defects = load_ground_truth_annotated(sample['image_path'], sample['label_path'])
    assert isinstance(gt_img, Image.Image), "GT output should be PIL Image"
    print(f"      Parsed {len(gt_defects)} ground-truth bounding box(es).")

    # Test Inference
    annotated_img, defects = analyze_bridge_image(sample['image_path'], confidence_threshold=0.15)
    assert isinstance(annotated_img, Image.Image), "Annotated output should be PIL Image"
    assert isinstance(defects, list), "Defects output should be a list"
    print(f"      Model inference complete. Detected {len(defects)} defect(s).")
    if defects:
        d = defects[0]
        assert "action_urgency" in d, "Missing action_urgency in defect record"
        assert "countermeasure" in d, "Missing countermeasure in defect record"
        print(f"      Sample action plan generated for: {d['defect_type']} ({d['action_urgency']})")

def test_action_plan_generation():
    print("[4/6] Testing civil engineering action plan generator...")
    from reporting_agent import generate_offline_action_plan, generate_text_report
    
    dummy_defects = [
        {
            "defect_id": 1,
            "defect_type": "spalling",
            "severity_estimate": "Critical",
            "confidence_percent": "88.5%",
            "box": [50, 60, 200, 250],
            "action_urgency": "Critical (Within 24-48 Hours)",
            "countermeasure": "Saw-cut 20mm deep perimeter, chip to sound substrate, apply PMRM structural mortar.",
            "materials": "PMRM, Bonding agent",
            "standards": "ACI 546R",
            "ndt_protocol": "Acoustic hammer sounding survey",
        }
    ]
    
    plan = generate_offline_action_plan(dummy_defects)
    assert "Critical" in plan["highest_urgency"], "Urgency assessment mismatch"
    assert len(plan["actions"]) == 1, "Expected 1 action item"
    print(f"      Action plan verified: {plan['summary_statement'][:80]}...")

    speech = generate_text_report(dummy_defects)
    assert isinstance(speech, str) and len(speech) > 20, "Spoken speech script generation failed"
    print(f"      Spoken diagnostic report generated: {speech[:80]}...")

def test_data_yaml():
    print("[5/6] Testing data.yaml format & class definition...")
    import yaml
    with open("data.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    assert cfg["nc"] == 6, f"Expected 6 classes, got {cfg['nc']}"
    assert "spalling" in cfg["names"], "Missing 'spalling' in class names"
    assert "cracks" in cfg["names"], "Missing 'cracks' in class names"
    print(f"      data.yaml verified with {cfg['nc']} classes: {cfg['names']}")

def test_compilation():
    print("[6/6] Testing syntax compilation across all modules...")
    import py_compile
    py_compile.compile("app.py", doraise=True)
    py_compile.compile("vision_agent.py", doraise=True)
    py_compile.compile("reporting_agent.py", doraise=True)
    py_compile.compile("train_vision_model.py", doraise=True)
    print("      All modules compiled with zero syntax errors.")

if __name__ == "__main__":
    print("=" * 65)
    print("RUNNING AGENTIC AI FLYOVER MAINTENANCE SYSTEM VERIFICATION")
    print("=" * 65)
    try:
        test_imports()
        test_dataset_integrity()
        test_vision_on_real_image()
        test_action_plan_generation()
        test_data_yaml()
        test_compilation()
        print("=" * 65)
        print("ALL VERIFICATION CHECKS PASSED SUCCESSFULLY! (100% READY)")
        print("=" * 65)
    except Exception as e:
        print(f"\n[-] VERIFICATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
