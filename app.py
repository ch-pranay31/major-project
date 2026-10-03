"""
Agentic AI Flyover Maintenance System - Streamlit Frontend Application.

Features:
- YOLOv11 Concrete Defect Detection (Cracks, Spalling, Exposed Rebar, Seepage, Rust, Honeycombing).
- Real Dataset Inspector: Browse and test directly on 1,142 real test split images with ground truth comparison.
- Senior Structural Engineer 3-sentence diagnostic reasoning + OpenAI TTS-1 spoken acoustic reporting.
- Comprehensive Engineering Action Plan: Prescriptive ASTM/ACI/IRC remediation countermeasures.
- Dataset Intelligence & Benchmarks: Visualization of the 7,711 images and 40,000+ defect annotations.
"""

import os
import json
import time
from pathlib import Path
from PIL import Image
import streamlit as st
import pandas as pd
from dotenv import load_dotenv

# Import domain modules
from vision_agent import (
    analyze_bridge_image,
    get_dataset_sample_images,
    load_ground_truth_annotated,
    DATASET_CLASSES,
    CUSTOM_WEIGHTS_PATH,
    FALLBACK_MODEL_NAME,
)
from reporting_agent import (
    generate_text_report,
    generate_llm_action_recommendations,
    generate_offline_action_plan,
    generate_audio_report,
)

# Load environment configuration
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Flyover AI Diagnostics | Structural Defect Inspection",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom High-Tech Civil Engineering Design System
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0f19;
        color: #f3f4f6;
    }
    .hero-header {
        background: linear-gradient(135deg, rgba(20, 30, 48, 0.95) 0%, rgba(36, 59, 85, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 6px;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
    }
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-top: 8px;
    }
    .status-custom {
        background-color: rgba(16, 185, 129, 0.15);
        border: 1px solid #10b981;
        color: #34d399;
    }
    .status-fallback {
        background-color: rgba(245, 158, 11, 0.15);
        border: 1px solid #f59e0b;
        color: #fbbf24;
    }
    .status-dataset {
        background-color: rgba(56, 189, 248, 0.15);
        border: 1px solid #38bdf8;
        color: #38bdf8;
        margin-left: 8px;
    }
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .action-card {
        background: rgba(15, 23, 42, 0.8);
        border-left: 4px solid #ef4444;
        border-radius: 6px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .action-header {
        font-size: 1.1rem;
        font-weight: 700;
        color: #f87171;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_sidebar():
    """Renders the configuration sidebar and inputs."""
    st.sidebar.image(
        "https://images.unsplash.com/photo-1545558014-8692077e9b5c?auto=format&fit=crop&w=400&q=80",
        caption="Flyover Infrastructure Diagnostics",
    )
    st.sidebar.title("System Controls")

    st.sidebar.markdown("### Authentication")
    openai_key = st.sidebar.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Optional: Enables GPT-4o custom engineering reasoning & TTS-1 spoken reports. (Offline protocol used if blank)",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Vision Inference Parameters")
    conf_threshold = st.sidebar.slider(
        "Detection Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help="Adjust the sensitivity of defect bounding box detection.",
    )

    voice_choice = st.sidebar.selectbox(
        "Audio Report Voice",
        options=["onyx", "alloy", "echo", "fable", "nova", "shimmer"],
        index=0,
        help="OpenAI TTS-1 voice model ('onyx' is authoritative engineering voice).",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Readiness")

    # Dataset Status
    train_count = len(list(Path("train/images").glob("*.*"))) if Path("train/images").exists() else 0
    valid_count = len(list(Path("valid/images").glob("*.*"))) if Path("valid/images").exists() else 0
    test_count = len(list(Path("test/images").glob("*.*"))) if Path("test/images").exists() else 0
    total_imgs = train_count + valid_count + test_count

    st.sidebar.markdown(
        f'<div class="status-badge status-dataset">Dataset: {total_imgs:,} Images Active</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption(f"Train: {train_count:,} | Valid: {valid_count:,} | Test: {test_count:,}")

    # Model Weights Status
    custom_exists = CUSTOM_WEIGHTS_PATH.exists() and CUSTOM_WEIGHTS_PATH.stat().st_size > 0
    if custom_exists:
        st.sidebar.markdown(
            '<div class="status-badge status-custom">● Custom GYU-DET Weights</div>',
            unsafe_allow_html=True,
        )
        st.sidebar.caption(f"`{CUSTOM_WEIGHTS_PATH}`")
    else:
        st.sidebar.markdown(
            f'<div class="status-badge status-fallback">▲ Fallback YOLOv11 ({FALLBACK_MODEL_NAME})</div>',
            unsafe_allow_html=True,
        )
        st.sidebar.caption("Run `python train_vision_model.py` to fine-tune.")

    return openai_key, conf_threshold, voice_choice, custom_exists, total_imgs


def render_header(custom_exists: bool, total_imgs: int):
    """Renders hero banner and system state."""
    model_badge = (
        '<span class="status-badge status-custom">Weights: Fine-Tuned GYU-DET</span>'
        if custom_exists
        else f'<span class="status-badge status-fallback">Weights: Base Fallback ({FALLBACK_MODEL_NAME})</span>'
    )
    dataset_badge = f'<span class="status-badge status-dataset">Local Dataset: {total_imgs:,} Images Ready</span>'

    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">🌉 AGENTIC AI FLYOVER MAINTENANCE SYSTEM</div>
            <div class="hero-subtitle">
                Autonomous Concrete Defect Detection, Multi-Modal Spatial Reasoning & Spoken Acoustic Diagnostics
            </div>
            {model_badge} {dataset_badge}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    openai_key, conf_threshold, voice_choice, custom_exists, total_imgs = initialize_sidebar()
    render_header(custom_exists, total_imgs)

    # Main Workflow Tabs
    tab_inspect, tab_data, tab_pipeline, tab_about = st.tabs([
        "🔍 Inspection & Action Report",
        "📊 Dataset Intelligence (7,711 Images)",
        "⚙️ Model Training & Benchmarks",
        "📖 Engineering Standards & Architecture",
    ])

    with tab_inspect:
        st.subheader("1. Structural Imagery Input")
        input_mode = st.radio(
            "Select Image Source:",
            options=["📤 Upload Inspection Photo", "📁 Select from Real Test Dataset (1,142 Real Bridge Photos)"],
            horizontal=True,
        )

        input_image = None
        loaded_gt_image = None
        gt_defects = []
        image_label_text = "Uploaded Photo"

        if input_mode == "📤 Upload Inspection Photo":
            uploaded_file = st.file_uploader(
                "Upload high-resolution flyover / bridge pier / deck image:",
                type=["jpg", "jpeg", "png"],
                help="Accepts JPG, JPEG, and PNG image formats.",
            )
            if uploaded_file is not None:
                input_image = Image.open(uploaded_file).convert("RGB")
                image_label_text = uploaded_file.name

        else:
            col_filter, col_pick = st.columns([1, 2])
            with col_filter:
                filter_choice = st.selectbox(
                    "Filter by Defect Category:",
                    options=["All Defect Classes"] + DATASET_CLASSES,
                    index=0,
                )
            
            defect_filter = None if filter_choice == "All Defect Classes" else filter_choice
            sample_candidates = get_dataset_sample_images("test", defect_filter=defect_filter, limit=15)

            with col_pick:
                if sample_candidates:
                    sample_labels = [
                        f"{s['filename']} — Classes: {', '.join(s['defect_types'])} ({s['defect_count']} defects)"
                        for s in sample_candidates
                    ]
                    selected_idx = st.selectbox(
                        "Choose Real Test Image from 'test/images':",
                        options=range(len(sample_labels)),
                        format_func=lambda i: sample_labels[i],
                    )
                    selected_sample = sample_candidates[selected_idx]
                    input_image = Image.open(selected_sample["image_path"]).convert("RGB")
                    image_label_text = selected_sample["filename"]

                    # Load Ground Truth annotations
                    loaded_gt_image, gt_defects = load_ground_truth_annotated(
                        selected_sample["image_path"],
                        selected_sample["label_path"],
                    )
                else:
                    st.warning("No sample matching this filter found in test split.")

        if input_image is not None:
            st.markdown("---")
            st.subheader(f"2. Computer Vision Spatial Analysis — `{image_label_text}`")

            # Execute YOLO inference
            with st.spinner("Executing YOLOv11 defect inference and spatial bounding box extraction..."):
                start_time = time.time()
                annotated_img, defects = analyze_bridge_image(
                    input_image,
                    confidence_threshold=conf_threshold,
                )
                inference_time = round((time.time() - start_time) * 1000, 1)

            # Telemetry Metrics Grid
            total_defects = len(defects)
            severities = [d.get("severity_estimate", "Moderate") for d in defects]
            highest_sev = (
                "Critical" if "Critical" in severities else ("High" if "High" in severities else ("Moderate" if severities else "None"))
            )
            max_conf = max([d["confidence"] for d in defects]) if defects else 0.0

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-val">{total_defects}</div><div class="metric-label">Defects Detected</div></div>""",
                    unsafe_allow_html=True,
                )
            with m2:
                sev_color = "#ef4444" if highest_sev in ["Critical", "High"] else "#10b981"
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-val" style="color: {sev_color}">{highest_sev}</div><div class="metric-label">Max Structural Severity</div></div>""",
                    unsafe_allow_html=True,
                )
            with m3:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-val">{round(max_conf * 100, 1)}%</div><div class="metric-label">Peak Confidence</div></div>""",
                    unsafe_allow_html=True,
                )
            with m4:
                st.markdown(
                    f"""<div class="metric-card"><div class="metric-val">{inference_time} ms</div><div class="metric-label">Inference Latency</div></div>""",
                    unsafe_allow_html=True,
                )

            st.write("")
            # Visual inspection view
            if loaded_gt_image is not None:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("##### 1. Original Test Image")
                    st.image(input_image, use_container_width=True)
                with c2:
                    st.markdown(f"##### 2. Ground Truth Annotations ({len(gt_defects)} defects)")
                    st.image(loaded_gt_image, use_container_width=True)
                with c3:
                    st.markdown(f"##### 3. YOLO Predictions ({total_defects} regions)")
                    st.image(annotated_img, use_container_width=True)
            else:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("##### Original Inspection Photograph")
                    st.image(input_image, use_container_width=True)
                with c2:
                    st.markdown(f"##### YOLO Detections ({total_defects} regions)")
                    st.image(annotated_img, use_container_width=True)

            # Detected Defect Telemetry Table
            if total_defects > 0:
                with st.expander(f"📋 Detected Defect Summary Table ({total_defects} items)", expanded=True):
                    table_rows = []
                    for d in defects:
                        table_rows.append({
                            "Defect ID": d["defect_id"],
                            "Class": d["defect_type"],
                            "Confidence": d["confidence_percent"],
                            "Severity": d["severity_estimate"],
                            "Urgency": d["action_urgency"],
                            "Area %": f"{d['area_percentage']}%",
                            "Bounding Box [x1, y1, x2, y2]": str(d["box"]),
                        })
                    st.dataframe(pd.DataFrame(table_rows), use_container_width=True)

            st.markdown("---")
            st.subheader("3. Spoken Acoustic Diagnostic Assessment & Voice Alert")

            # 3-sentence Senior Structural Engineer Voice Report
            speech_text = generate_text_report(defects, api_key=openai_key)
            st.info(f"🎙️ **Senior Structural Engineer Spoken Assessment:**\n\n\"{speech_text}\"")

            # Audio Player (TTS-1)
            if openai_key and openai_key.strip() != "" and openai_key != "your_openai_api_key_here":
                if st.button("🔊 Synthesize Voice Alert (OpenAI TTS-1)"):
                    with st.spinner(f"Synthesizing voice alert with '{voice_choice}'..."):
                        try:
                            audio_path = generate_audio_report(speech_text, api_key=openai_key, voice=voice_choice)
                            st.audio(audio_path, format="audio/mp3", autoplay=True)
                        except Exception as e:
                            st.error(f"TTS Synthesis error: {e}")
            else:
                st.caption("ℹ️ Add your OpenAI API Key in the sidebar to activate real-time TTS-1 acoustic audio generation.")

            st.markdown("---")
            st.subheader("4. 🛠️ Prescribed Civil Engineering Actions & Countermeasures")

            # In-depth Action Plan
            if total_defects > 0:
                # Detailed actionable cards for each defect
                for d in defects:
                    sev_border = "#ef4444" if d["severity_estimate"] == "Critical" else ("#f59e0b" if d["severity_estimate"] == "High" else "#38bdf8")
                    st.markdown(
                        f"""
                        <div style="background: rgba(15, 23, 42, 0.85); border-left: 5px solid {sev_border}; border-radius: 8px; padding: 18px; margin-bottom: 16px;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                                <span style="font-size: 1.15rem; font-weight: 700; color: #f1f5f9;">
                                    Defect #{d['defect_id']}: <span style="color: #38bdf8;">{d['defect_type'].upper()}</span> ({d['severity_estimate']} Risk)
                                </span>
                                <span style="background: rgba(239, 68, 68, 0.2); border: 1px solid {sev_border}; color: #f87171; font-weight: 600; padding: 3px 10px; border-radius: 9999px; font-size: 0.82rem;">
                                    {d['action_urgency']}
                                </span>
                            </div>
                            <div style="color: #cbd5e1; font-size: 0.95rem; line-height: 1.6; margin-bottom: 10px; white-space: pre-line;">
                                <strong>Action Plan:</strong><br>{d['countermeasure']}
                            </div>
                            <div style="font-size: 0.85rem; color: #94a3b8; display: flex; flex-wrap: wrap; gap: 16px; border-top: 1px solid rgba(255,255,255,0.08); padding-top: 8px;">
                                <span>🧱 <strong>Materials:</strong> {d['materials']}</span>
                                <span>📜 <strong>Standards:</strong> {d['standards']}</span>
                                <span>🔬 <strong>NDT Protocol:</strong> {d['ndt_protocol']}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                # LLM Deep Action Synthesis Expander
                with st.expander("📄 Generate Detailed LLM Rehabilitation Document (GPT-4o)", expanded=False):
                    if st.button("Generate Detailed Technical Rehabilitation Memo"):
                        with st.spinner("Senior Bridge Rehabilitation Specialist composing detailed ASTM repair specifications..."):
                            memo = generate_llm_action_recommendations(defects, api_key=openai_key)
                            st.markdown(memo)
            else:
                st.success("✅ **Surface Integrity Certified**: Zero structural defects detected. No structural rehabilitation actions required. Standard biannual bridge health inspection recommended.")

            with st.expander("🔍 View Raw Defect Telemetry JSON"):
                st.json(defects)

        else:
            st.info("👆 Upload an inspection photo or select a real bridge test image to begin autonomous diagnosis.")

    with tab_data:
        st.subheader("📊 GYU-DET Local Dataset Intelligence & Distribution")
        st.markdown(
            """
            The system is equipped with the complete **GYU-DET (Concrete Bridge Defect Dataset)**
            consisting of **7,711 high-resolution annotated bridge images** and over **40,000 ground-truth defect instances**.
            """
        )

        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.markdown("""<div class="metric-card"><div class="metric-val">5,433</div><div class="metric-label">Train Images</div></div>""", unsafe_allow_html=True)
        with d2:
            st.markdown("""<div class="metric-card"><div class="metric-val">1,136</div><div class="metric-label">Valid Images</div></div>""", unsafe_allow_html=True)
        with d3:
            st.markdown("""<div class="metric-card"><div class="metric-val">1,142</div><div class="metric-label">Test Images</div></div>""", unsafe_allow_html=True)
        with d4:
            st.markdown("""<div class="metric-card"><div class="metric-val">40,355</div><div class="metric-label">Total Annotations</div></div>""", unsafe_allow_html=True)

        st.write("")
        st.markdown("#### Defect Class Instance Distribution")
        distribution_df = pd.DataFrame({
            "Defect Category": ["Exposed Rebar", "Spalling", "Cracks", "Rust", "Honeycomb Surface", "Seepage"],
            "Train Split": [6601, 6340, 3850, 4017, 4134, 3203],
            "Valid Split": [1342, 1318, 831, 762, 759, 639],
            "Test Split": [1512, 1608, 928, 1100, 812, 599],
            "Total Annotations": [9455, 9266, 5609, 5879, 5705, 4441],
            "Structural Severity": ["Critical", "Critical", "High", "Moderate", "High", "Moderate"],
        })
        st.dataframe(distribution_df, use_container_width=True)

        st.markdown("#### Civil Engineering Defect Glossary & Mechanisms")
        glossary_cols = st.columns(2)
        with glossary_cols[0]:
            st.markdown(
                """
                - 🔴 **Exposed Rebar**: Concrete cover has broken away exposing reinforcing steel. Severe risk of tensile capacity loss and rapid cross-sectional degradation.
                - 🔴 **Spalling**: Concrete delaminating and detaching from the substrate, often triggered by internal rebar oxidation expansion pressure.
                - 🟠 **Cracks**: Fissures penetrating the concrete cover. May indicate flexural fatigue, shear overload, or thermal shrinkage. Acts as water ingress highway.
                """
            )
        with glossary_cols[1]:
            st.markdown(
                """
                - 🟠 **Honeycomb Surface**: Voids and pockets of exposed coarse aggregate resulting from incomplete concrete consolidation or vibration during casting.
                - 🟡 **Rust Staining**: Ferrous oxide bleeding to the concrete surface, signaling active electrochemical corrosion of internal steel reinforcement.
                - 🟡 **Seepage**: Water infiltration and moisture transit through joints or cracks, causing efflorescence leaching and accelerated freeze-thaw breakdown.
                """
            )

    with tab_pipeline:
        st.subheader("⚙️ Automated Vision Model Training & Testing Pipeline")
        st.markdown(
            """
            `train_vision_model.py` orchestrates the complete machine learning lifecycle:
            1. **Ingests** the 5,433 `train` images to learn spatial visual features of concrete defects.
            2. **Validates** on the 1,136 `valid` images after each epoch to prevent overfitting and checkpoint `best.pt`.
            3. **Evaluates** on the untouched 1,142 `test` images to produce an unbiased benchmark report.
            """
        )

        st.code("python train_vision_model.py --epochs 50 --batch 8", language="bash")
        st.code("python train_vision_model.py --quick          # Run 1-epoch test", language="bash")
        st.code("python train_vision_model.py --evaluate-only  # Run benchmark on test split", language="bash")

        benchmark_file = Path("runs/detect/train/test_benchmark_report.json")
        if benchmark_file.exists():
            with open(benchmark_file, "r") as f:
                bdata = json.load(f)
            st.success("✅ Test Benchmark Evaluation File Loaded")
            st.json(bdata)
        else:
            st.info("💡 Run `python train_vision_model.py --evaluate-only` to generate test split metrics.")

    with tab_about:
        st.subheader("System Architecture & Engineering Standards")
        st.markdown(
            """
            - **Vision Engine**: Ultralytics YOLOv11 Nano with custom bridge defect transfer learning.
            - **Defect Ontology**: 6 recognized civil defect classes aligned with GYU-DET benchmark.
            - **Reasoning Engine**: Multi-modal GPT-4o with deterministic offline fallback protocol.
            - **Acoustic Engine**: OpenAI TTS-1 with streaming MP3 playback and autoplay.
            - **Engineering Standards**: ASTM C881 (Epoxy injection), ACI 546R (Concrete Repair), ACI 224.1R (Cracks), ASTM C876 (Half-cell corrosion), IRC:SP:35.
            """
        )


if __name__ == "__main__":
    main()
