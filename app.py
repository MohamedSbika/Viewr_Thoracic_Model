# ---------------------------------------------------------------------
# app.py  – Streamlit UI for /predict/full‑analysis
# ---------------------------------------------------------------------
# ⚠️  pip install streamlit pandas requests reportlab Pillow
# ---------------------------------------------------------------------
import concurrent.futures
import io
import json
import os
import re
import time
from collections import OrderedDict
from typing import Dict, Any, Tuple, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

# ─────────────────────────────────────────────────────────────────────
# CONFIG – adjust if the FastAPI server runs elsewhere
# ─────────────────────────────────────────────────────────────────────
API_BASE       = os.getenv("CXR_API_URL", "http://127.0.0.1:8000")
FULL_ROUTE     = f"{API_BASE}/predict/full-analysis"
DOWNLOAD_ROUTE = f"{API_BASE}/predict/downloads"

st.set_page_config(page_title="CXR‑AI Full Pipeline", layout="wide")
st.title("🩻 Chest‑X‑Ray Full‑Analysis UI")

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _rel_from_tmp(p: str) -> str:
    pre = "/tmp/cxr-ai-outputs/"
    if not p:
        return ""
    return p[len(pre):] if p.startswith(pre) else p

_dl_url = lambda p: f"{DOWNLOAD_ROUTE}/{_rel_from_tmp(p)}"          # noqa: E731

def _post_cxr(img: bytes, est: str, pat: str, stu: str) -> Tuple[Dict[str, Any], float]:
    files = {"file": ("cxr.png", img, "image/png")}
    data  = {"establishment_id": est, "patient_id": pat, "study_id": stu}
    t0    = time.time()
    r     = requests.post(FULL_ROUTE, files=files, data=data, timeout=600)
    r.raise_for_status()
    return r.json(), time.time() - t0

# ─── PPV80 Thresholds ─────────────────────────────────────────────────
# Official PPV80 thresholds for each pathology
OFFICIAL_PPV80_THRESHOLDS = {
    'Atelectasis': 0.72715247,
    'Consolidation': 0.8885005,
    'Infiltration': 0.92493945,
    'Pneumothorax': 0.6527224,
    'Edema': 0.68707734,
    'Emphysema': 0.46127197,
    'Fibrosis': 0.7272054,
    'Effusion': 0.6127343,
    'Pneumonia': 0.9878492,
    'Pleural_Thickening': 0.61979693,
    'Cardiomegaly': 0.66309816,
    'Nodule': 0.7853459,
    'Mass': 0.930661,
    'Hernia': 0.93645346,
    'Lung Lesion': 0.6788558,
    'Fracture': 0.6547198,
    'Lung Opacity': 0.61614525,
    'Enlarged Cardiomediastinum': 0.8489876
}

# ─── clinical‑impression parser ─────────────────────────────────────
_SECTION_RE = re.compile(
    r"(Primary diagnosis:|Differential considerations:|Clinical significance:|AI integration:)",
    re.I,
)

def _parse_impression(text: str) -> "OrderedDict[str, List[str]]":
    """Convert free‑text impression → OrderedDict{section → bullet list}."""
    parts = [p.strip() for p in _SECTION_RE.split(text) if p.strip()]
    out: "OrderedDict[str, List[str]]" = OrderedDict()

    for i in range(0, len(parts), 2):
        heading = parts[i].rstrip(":")
        body    = parts[i + 1] if i + 1 < len(parts) else ""

        lines = re.split(r"\n+", body)
        bullets, current = [], ""
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue

            is_bullet = ln[:1] in {"•", "-", "–", "—"} and (
                len(ln) == 1 or ln[1].isspace()
            )

            if is_bullet:
                if current:
                    bullets.append(current.strip(" .;-"))
                current = ln.lstrip("•-–—").strip()
            else:
                current = f"{current} {ln}".strip() if current else ln

        if current:
            bullets.append(current.strip(" .;-"))
        out[heading] = bullets if bullets else [body.strip()]

    return out

def _parse_clinical_correlations(text: str) -> Dict[str, Any]:
    """Parse Inter-Pathology Clinical Correlations from VLM response."""
    correlations = {
        "urgent_findings": [],
        "clinical_patterns": [],
        "moderate_priority": [],
        "recommendation": "",
        "confidence": "moderate"
    }
    
    # Look for the correlations section in the numbered pathology format
    correlations_section = None
    
    # Find the section that starts with "INTER-PATHOLOGY CLINICAL CORRELATIONS:"
    inter_path_match = re.search(r"2\.\s*INTER-PATHOLOGY CLINICAL CORRELATIONS:(.*?)(?=\n3\.|$)", text, re.DOTALL | re.IGNORECASE)
    if inter_path_match:
        correlations_section = inter_path_match.group(1).strip()
    else:
        # Fallback: look for any "Clinical Description:" containing the correlations
        desc_match = re.search(r"Clinical Description:\s*(.*?URGENT:.*?)(?=├─|└─|$)", text, re.DOTALL | re.IGNORECASE)
        if desc_match:
            correlations_section = desc_match.group(1).strip()
    
    if not correlations_section:
        return correlations
        
    # Extract confidence level
    if "moderate confidence" in correlations_section.lower():
        correlations["confidence"] = "moderate"
    elif "high confidence" in correlations_section.lower():
        correlations["confidence"] = "high"
    elif "low confidence" in correlations_section.lower():
        correlations["confidence"] = "low"
    
    # Extract urgent findings - look for the pattern after "URGENT:"
    urgent_match = re.search(r"URGENT:\s*\d+\s*high-priority.*?:(.*?)(?=CLINICAL PATTERNS|$)", correlations_section, re.DOTALL | re.IGNORECASE)
    if urgent_match:
        urgent_text = urgent_match.group(1).strip()
        # Split by bullet points
        urgent_items = re.split(r'•\s*', urgent_text)
        for item in urgent_items:
            item = item.strip()
            if item and ":" in item:
                parts = item.split(":", 1)
                if len(parts) == 2:
                    pathology = parts[0].strip()
                    description = parts[1].strip()
                    if pathology and description:
                        correlations["urgent_findings"].append({
                            "pathology": pathology,
                            "description": description,
                            "priority": "URGENT"
                        })
    
    # Extract clinical patterns
    patterns_match = re.search(r"CLINICAL PATTERNS IDENTIFIED.*?:(.*?)(?=MODERATE PRIORITY|$)", correlations_section, re.DOTALL | re.IGNORECASE)
    if patterns_match:
        patterns_text = patterns_match.group(1).strip()
        pattern_items = re.split(r'•\s*', patterns_text)
        for item in pattern_items:
            item = item.strip()
            if item and ":" in item:
                parts = item.split(":", 1)
                if len(parts) == 2:
                    pattern = parts[0].strip()
                    description = parts[1].strip()
                    if pattern and description:
                        correlations["clinical_patterns"].append({
                            "pattern": pattern,
                            "description": description,
                            "priority": "HIGH"
                        })
    
    # Extract moderate priority items
    moderate_match = re.search(r"MODERATE PRIORITY:.*?:(.*?)(?=RECOMMENDATION|$)", correlations_section, re.DOTALL | re.IGNORECASE)
    if moderate_match:
        moderate_text = moderate_match.group(1).strip()
        moderate_items = re.split(r'•\s*', moderate_text)
        for item in moderate_items:
            item = item.strip()
            if item and len(item) > 10:  # Filter out very short items
                correlations["moderate_priority"].append({
                    "finding": item,
                    "priority": "MODERATE"
                })
    
    # Extract recommendation
    rec_match = re.search(r"RECOMMENDATION:\s*([^├└│\n]+)", correlations_section, re.IGNORECASE)
    if rec_match:
        correlations["recommendation"] = rec_match.group(1).strip()
    
    return correlations

# ─── PDF helpers (unchanged) ────────────────────────────────────────
def _pdf_table(c: canvas.Canvas, x: float, y: float,
               data: List[Tuple[str, float]], col_w=(60*mm, 20*mm),
               font_size=8, header="Classification Probabilities") -> float:
    c.setFont("Helvetica-Bold", font_size); c.drawString(x, y, header)
    y -= 4*mm; c.setFont("Helvetica", font_size)
    for label, prob in data:
        c.drawString(x, y, f"{label:25s}")
        c.drawRightString(x + col_w[0] + col_w[1], y, f"{prob:.3f}")
        y -= 4*mm
        if y < 15*mm:
            c.showPage(); y = A4[1] - 20*mm; c.setFont("Helvetica", font_size)
    return y

def _make_pdf(resp: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    c   = canvas.Canvas(buf, pagesize=landscape(A4))
    width, height = landscape(A4)

    meta = resp["metadata"]
    c.setFont("Helvetica-Bold", 14)
    c.drawString(15*mm, height-15*mm, "Chest‑X‑Ray Full Analysis Report")
    c.setFont("Helvetica", 9)
    c.drawString(15*mm, height-22*mm,
                 f"EST: {meta['establishment_id']}    "
                 f"PAT: {meta['patient_id']}    "
                 f"STU: {meta['study_id']}")

    class_items = sorted(resp["classification"]["probabilities"].items(),
                         key=lambda kv: kv[1], reverse=True)
    y = _pdf_table(c, 15*mm, height-35*mm, class_items)

    overlay = resp["segmentation"].get("overlay")
    if overlay:
        seg_img = Image.open(requests.get(_dl_url(overlay), stream=True).raw)
        c.drawImage(ImageReader(seg_img), 90*mm, height/2,
                    width=90*mm, preserveAspectRatio=True)

    cams = list(resp["gradcam"]["overlays"].values())[:6]
    x0, y0, w_img = 190*mm, height-35*mm, 30*mm
    for i, p in enumerate(cams):
        try:
            img = Image.open(requests.get(_dl_url(p), stream=True).raw)
            r, col = divmod(i, 3)
            c.drawImage(ImageReader(img), x0 + col*(w_img+5*mm),
                        y0 - r*(w_img+10*mm), width=w_img,
                        height=w_img, preserveAspectRatio=True)
        except Exception:
            continue

    imp = _parse_impression(resp["report"]["clinical_impression"])
    y_ci = 40*mm
    c.setFont("Helvetica-Bold", 10); c.drawString(15*mm, y_ci, "Clinical Impression:")
    y_ci -= 5*mm

    for sec, bullets in imp.items():
        c.setFont("Helvetica-Bold", 9); c.drawString(15*mm, y_ci, sec)
        y_ci -= 4*mm; c.setFont("Helvetica", 8)
        for b in bullets:
            c.drawString(20*mm, y_ci, f"- {b}")
            y_ci -= 4*mm
            if y_ci < 15*mm:
                c.showPage(); y_ci = A4[1] - 20*mm

    c.showPage(); c.save(); buf.seek(0)
    return buf.getvalue()

# ---------------------------------------------------------------------
# Sidebar – image upload & form
# ---------------------------------------------------------------------
st.sidebar.header("Upload CXR")
uploaded = st.sidebar.file_uploader("Choose PNG/JPEG/DICOM",
                                    type=["png", "jpg", "jpeg", "dcm"])

# Load dropdown data dynamically from mockData.json
mock_data_path = os.path.join(os.path.dirname(__file__), "mockData.json")
with open(mock_data_path, "r") as f:
    mock_data = json.load(f)

# Dropdowns with dynamic filtering
establishment_names = [e["name"] for e in mock_data["establishments"]]
est_id = st.sidebar.selectbox("Establishment ID", establishment_names, index=0)

selected_establishment = next(
    (e for e in mock_data["establishments"] if e["name"] == est_id), None
)

if selected_establishment and selected_establishment["patients"]:
    patient_names = [p["name"] for p in selected_establishment["patients"]]
    pat_id = st.sidebar.selectbox("Patient ID", patient_names, index=0)

    selected_patient = next(
        (p for p in selected_establishment["patients"] if p["name"] == pat_id), None
    )

    if selected_patient and selected_patient["studies"]:
        study_names = [s["name"] for s in selected_patient["studies"]]
        stu_id = st.sidebar.selectbox("Study ID", study_names, index=0)
    else:
        stu_id = None
        st.sidebar.warning("No studies available for the selected patient.")
else:
    pat_id = None
    stu_id = None
    st.sidebar.warning("No patients available for the selected establishment.")

go = st.sidebar.button("Run full pipeline 🚀", disabled=uploaded is None)

# ---------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------
if go and uploaded:
    try:
        STEPS, SECS = ("Classification", "Segmentation", "Grad‑CAM", "Report Generation"), (3, 8, 20, 50)
        cum = [sum(SECS[:i+1]) for i in range(len(SECS))]
        stage = st.empty()
        frames = "⠋⠙⠹⠸ ⠦⠧⠇⠏"  # Braille spinner frames

        def _pipeline():
            return _post_cxr(uploaded.getvalue(), est_id, pat_id, stu_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut, t0 = ex.submit(_pipeline), time.time()
            while not fut.done():
                t = time.time() - t0
                step = next((i for i, c in enumerate(cum) if t < c), len(cum)-1)
                frame = frames[int((time.time()*8) % len(frames))]
                stage.info(f"{frame} Running **{STEPS[step]}** (step {step+1}/{len(STEPS)}) — elapsed {int(t)}s")
                time.sleep(0.25)
            resp, runtime = fut.result()

        stage.success("✅ Pipeline completed in {:.1f}s".format(runtime))

        st.subheader(
            f"🖼️ Original CXR Image – {uploaded.name} ({len(uploaded.getvalue())/1024:.1f} kB) – {uploaded.type}"
        )
        if uploaded.type.startswith("image/"):
            st.image(uploaded, caption="Original CXR Image")
        else:
            st.image(Image.open(uploaded), caption="Original CXR Image")
        st.caption("Note: DICOM images are converted to PNG for processing.")
        st.markdown("**Establishment ID**: " + str(est_id))
        st.markdown("**Patient ID**: " + str(pat_id) if pat_id else "N/A")
        st.markdown("**Study ID**: " + str(stu_id) if stu_id else "N/A")

        # ===== Results Layout =============================================
        
        # Create tabs for better organization
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔍 Classification", "🫁 Segmentation", "🔥 Grad-CAM", "📄 Report"])
        
        with tab1:
            # ---- Overview & Metadata ----
            st.subheader("📑 Study Metadata")
            metadata = resp.get("metadata", {})
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Image Dimensions", f"{metadata.get('image_dimensions', [0, 0])[0]}×{metadata.get('image_dimensions', [0, 0])[1]}")
                if metadata.get("original_image"):
                    st.metric("File Size", f"{metadata['original_image'].get('size_bytes', 0)/1024:.1f} KB")
            with col2:
                st.metric("Establishment ID", metadata.get("establishment_id", "N/A"))
                st.metric("Patient ID", metadata.get("patient_id", "N/A"))
                st.metric("Study ID", metadata.get("study_id", "N/A"))
            
            # Processing Times Summary
            st.subheader("⏱️ Processing Performance")
            classification = resp.get("classification", {})
            segmentation = resp.get("segmentation", {})
            gradcam = resp.get("gradcam", {})
            
            perf_col1, perf_col2, perf_col3 = st.columns(3)
            with perf_col1:
                st.metric("Classification", f"{classification.get('processing_time', 0):.2f}s")
            with perf_col2:
                st.metric("Segmentation", f"{segmentation.get('processing_time', 0):.2f}s")
            with perf_col3:
                st.metric("Grad-CAM", f"{gradcam.get('processing_time', 0):.2f}s")

        with tab2:
            # ---- Classification Results ----
            st.subheader("🔍 Pathology Classification Results")
            classification = resp.get("classification", {})
            
            if "probabilities" in classification:
                # Create DataFrame for better visualization with PPV80 thresholds
                probs_data = []
                for pathology, prob in classification["probabilities"].items():
                    # Get PPV80 threshold for this pathology
                    ppv80_threshold = OFFICIAL_PPV80_THRESHOLDS.get(pathology, 0.5)
                    
                    # Determine if this is a positive prediction based on PPV80
                    is_positive = prob >= ppv80_threshold
                    
                    # Determine risk level with PPV80 context
                    if is_positive:
                        risk_level = "🟢 Positive" if prob >= ppv80_threshold else "🟡 Borderline"
                        risk_color = "red" if prob >= ppv80_threshold else "orange"
                    else:
                        risk_level = "🔴 Negative"
                        risk_color = "green"
                    
                    probs_data.append({
                        "Pathology": pathology.replace("_", " "),
                        "Probability": prob,
                        "Percentage": f"{prob*100:.1f}%",
                        "PPV80 Threshold": f"{ppv80_threshold:.3f}",
                        "Above Threshold": "✓" if is_positive else "✗",
                        "Classification": risk_level,
                        "Confidence Margin": f"{(prob - ppv80_threshold)*100:+.1f}%"
                    })
                
                probs_df = pd.DataFrame(probs_data).sort_values("Probability", ascending=False)
                
                # Display classification summary metrics
                col1, col2, col3, col4 = st.columns(4)
                
                positive_findings = probs_df[probs_df["Above Threshold"] == "✓"]
                negative_findings = probs_df[probs_df["Above Threshold"] == "✗"]
                
                with col1:
                    st.metric("Total Pathologies", len(probs_df))
                with col2:
                    st.metric("🔴 Positive Findings", len(positive_findings))
                with col3:
                    st.metric("🟢 Negative Findings", len(negative_findings))
                with col4:
                    highest_prob = probs_df.iloc[0] if len(probs_df) > 0 else None
                    if highest_prob is not None:
                        st.metric("Highest Probability", f"{highest_prob['Pathology']}", 
                                f"{highest_prob['Percentage']}")
                
                # Display the enhanced dataframe
                st.subheader("📊 Detailed Classification Results")
                
                # Color-code the dataframe based on classification
                def highlight_classification(row):
                    if row["Above Threshold"] == "✓":
                        return ['background-color: #e8f5e8'] * len(row)  # Light green for positive
                    else:
                        return ['background-color: #f5f5f5'] * len(row)  # Light gray for negative
                
                styled_df = probs_df.style.apply(highlight_classification, axis=1)
                st.dataframe(styled_df, use_container_width=True, hide_index=True)
                
                # Positive findings highlight
                if len(positive_findings) > 0:
                    st.subheader("🚨 Positive Findings (Above PPV80 Threshold)")
                    for _, finding in positive_findings.iterrows():
                        with st.expander(f"**{finding['Pathology']}** - {finding['Percentage']} (Threshold: {finding['PPV80 Threshold']})"):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write(f"**Probability:** {finding['Percentage']}")
                                st.write(f"**PPV80 Threshold:** {finding['PPV80 Threshold']}")
                                st.write(f"**Margin above threshold:** {finding['Confidence Margin']}")
                            with col2:
                                # Create a simple progress bar visualization
                                prob_val = finding['Probability']
                                threshold_val = float(finding['PPV80 Threshold'])
                                
                                st.write("**Threshold Visualization:**")
                                progress_html = f"""
                                <div style="background-color: #f0f0f0; border-radius: 10px; padding: 5px; margin: 5px 0;">
                                    <div style="background-color: {'#ff4444' if prob_val >= threshold_val else '#44ff44'}; 
                                                width: {prob_val*100}%; height: 20px; border-radius: 5px; 
                                                position: relative;">
                                        <div style="position: absolute; left: {threshold_val*100}%; top: -5px; 
                                                    border-left: 2px solid red; height: 30px;"></div>
                                        <div style="position: absolute; left: {threshold_val*100}%; top: 25px; 
                                                    color: red; font-size: 10px; transform: translateX(-50%);">
                                            Threshold
                                        </div>
                                    </div>
                                    <div style="text-align: center; margin-top: 5px; font-size: 12px;">
                                        {prob_val:.3f} vs {threshold_val:.3f}
                                    </div>
                                </div>
                                """
                                st.markdown(progress_html, unsafe_allow_html=True)
                else:
                    st.success("✅ No positive findings detected above PPV80 thresholds")
                
                # Top findings chart with threshold lines
                st.subheader("📈 Probability Distribution with PPV80 Thresholds")
                
                # Create a chart showing probabilities with threshold markers
                
                # Prepare data for plotting
                pathologies = probs_df["Pathology"].tolist()
                probabilities = probs_df["Probability"].tolist()
                thresholds = [OFFICIAL_PPV80_THRESHOLDS.get(p.replace(" ", "_"), 0.5) for p in pathologies]
                
                # Create the plot
                fig, ax = plt.subplots(figsize=(12, 8))
                
                # Color bars based on threshold comparison
                colors = ['#44ff44' if prob >= thresh else '#888888' 
                         for prob, thresh in zip(probabilities, thresholds)]
                
                bars = ax.barh(range(len(pathologies)), probabilities, color=colors, alpha=0.7)
                
                # Add threshold markers
                for i, (thresh, prob) in enumerate(zip(thresholds, probabilities)):
                    ax.plot(thresh, i, marker='v', color='red', markersize=8, markeredgecolor='darkred')
                    # Add threshold value text
                    ax.text(thresh, i-0.15, f"{thresh:.3f}", color='red', ha='center', 
                           va='top', fontsize=8, fontweight='bold')
                
                ax.set_yticks(range(len(pathologies)))
                ax.set_yticklabels(pathologies)
                ax.set_xlabel('Probability')
                ax.set_title('Classification Probabilities vs PPV80 Thresholds')
                ax.grid(axis='x', alpha=0.3)
                ax.set_xlim(0, 1)
                
                # Add legend
                legend_elements = [
                    Patch(facecolor='#44ff44', alpha=0.7, label='Above Threshold (Positive)'),
                    Patch(facecolor='#888888', alpha=0.7, label='Below Threshold (Negative)'),
                    Line2D([0], [0], marker='v', color='red', linestyle='None',
                           markersize=8, label='PPV80 Threshold')
                ]
                ax.legend(handles=legend_elements, loc='lower right')
                
                plt.tight_layout()
                st.pyplot(fig)

        with tab3:
            # ---- Segmentation Results ----
            st.subheader("🫁 Anatomical Segmentation Analysis")
            segmentation = resp.get("segmentation", {})
            
            if "coverage_percent" in segmentation:
                st.subheader("📊 Anatomical Coverage")
                coverage_data = []
                for anatomy, coverage in segmentation["coverage_percent"].items():
                    coverage_data.append({
                        "Anatomical Structure": anatomy,
                        "Coverage %": coverage,
                        "Quality": "Excellent" if coverage > 15 else "Good" if coverage > 5 else "Limited"
                    })
                
                coverage_df = pd.DataFrame(coverage_data).sort_values("Coverage %", ascending=False)
                st.dataframe(coverage_df, use_container_width=True, hide_index=True)
                
                # Coverage chart
                st.bar_chart(coverage_df.set_index("Anatomical Structure")["Coverage %"])
            
            # Segmentation overlay
            if segmentation.get("overlay_upload", {}).get("url"):
                st.subheader("🖼️ Segmentation Overlay")
                st.image(segmentation["overlay_upload"]["url"], caption="Anatomical Segmentation Overlay")
            
            # Individual segments
            if "individual_segment_uploads" in segmentation:
                st.subheader("🔍 Individual Anatomical Segments")
                individual_segments = segmentation["individual_segment_uploads"]
                # List of all 14 anatomical targets (should match model.targets)
                anatomical_targets = [
                    "Left Clavicle", "Right Clavicle", "Left Scapula", "Right Scapula", "Left Lung", "Right Lung", "Left Hilus Pulmonis", "Right Hilus Pulmonis",
                    "Heart", "Aorta", "Facies Diaphragmatica", "Mediastinum", "Weasand", "Spine"
                ]
                # Color mapping (as in test_segmentation.py)
                target_colors = [
                    'red', 'darkred', 'blue', 'darkblue', 'green', 'darkgreen',
                    'orange', 'darkorange', 'purple', 'darkviolet', 
                    'cyan', 'darkcyan', 'gold', 'brown'
                ]
                cols = st.columns(3)
                for i, target_name in enumerate(anatomical_targets):
                    with cols[i % 3]:
                        seg_data = individual_segments.get(target_name, {})
                        if seg_data.get("url"):
                            st.image(seg_data["url"], caption=f"{target_name}", channels="RGB")
                        else:
                            st.markdown(f"**{target_name}**")
                            st.info("Not detected or below threshold.")

        with tab4:
            # ---- Grad-CAM Results ----
            st.subheader("🔥 Grad-CAM Activation Analysis")
            gradcam = resp.get("gradcam", {})
            
            if "activation_zones" in gradcam:
                st.subheader("📈 Activation Statistics")
                activation_data = []
                for pathology, stats in gradcam["activation_zones"].items():
                    activation_data.append({
                        "Pathology": pathology.replace("_", " "),
                        "Max Activation": f"{stats.get('max_activation', 0):.3f}",
                        "Mean Activation": f"{stats.get('mean_activation', 0):.3f}",
                        "Activation Area": f"{stats.get('activation_area', 0):.3f}",
                        "Confidence": f"{stats.get('confidence', 0):.3f}"
                    })
                
                activation_df = pd.DataFrame(activation_data).sort_values("Confidence", ascending=False)
                st.dataframe(activation_df, use_container_width=True, hide_index=True)
            
            # Grad-CAM overlays
            if "overlay_uploads" in gradcam:
                st.subheader("🎨 Grad-CAM Visualization")
                overlay_uploads = gradcam["overlay_uploads"]
                
                # Add filter options for Grad-CAM display
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown(f"**Showing {len(overlay_uploads)} Grad-CAM visualizations**")
                with col2:
                    # Filter by confidence level
                    confidence_filter = st.selectbox(
                        "Filter by confidence",
                        ["All", "High (>0.7)", "Medium (0.3-0.7)", "Low (<0.3)"],
                        key="gradcam_filter"
                    )
                
                # Filter overlays based on selection
                filtered_overlays = {}
                for pathology, overlay_data in overlay_uploads.items():
                    if overlay_data.get("url"):
                        # Get confidence from activation zones
                        confidence = 0.0
                        if pathology in gradcam.get("activation_zones", {}):
                            confidence = gradcam["activation_zones"][pathology].get("confidence", 0.0)
                        
                        # Apply filter
                        include = True
                        if confidence_filter == "High (>0.7)" and confidence <= 0.7:
                            include = False
                        elif confidence_filter == "Medium (0.3-0.7)" and not (0.3 <= confidence <= 0.7):
                            include = False
                        elif confidence_filter == "Low (<0.3)" and confidence >= 0.3:
                            include = False
                        
                        if include:
                            filtered_overlays[pathology] = overlay_data
                
                if filtered_overlays:
                    # Create responsive grid layout - adjust columns based on number of items
                    num_overlays = len(filtered_overlays)
                    if num_overlays <= 3:
                        cols = st.columns(num_overlays)
                    elif num_overlays <= 6:
                        cols = st.columns(3)
                    else:
                        # For more than 6, use 4 columns for better layout
                        cols = st.columns(4)
                    
                    for i, (pathology, overlay_data) in enumerate(filtered_overlays.items()):
                        with cols[i % len(cols)]:
                            st.image(overlay_data["url"], caption=pathology.replace("_", " "))
                            # Add activation stats below image
                            if pathology in gradcam.get("activation_zones", {}):
                                stats = gradcam["activation_zones"][pathology]
                                conf = stats.get('confidence', 0)
                                max_act = stats.get('max_activation', 0)
                                # Color code confidence
                                conf_color = "🟢" if conf > 0.7 else "🟡" if conf > 0.3 else "🔴"
                                st.caption(f"{conf_color} Conf: {conf:.3f} | Max: {max_act:.3f}")
                else:
                    st.info(f"No Grad-CAM visualizations match the selected confidence filter.")

        with tab5:
            # ---- Medical Report ----
            st.subheader("📄 AI-Generated Medical Report")
            report = resp.get("report", {})
            
            if "clinical_impression" in report:
                st.subheader("🎯 Clinical Impression")
                st.info(report["clinical_impression"])
            
            # Move Detailed Findings right after Clinical Impression
            if "detailed_findings" in report:
                st.subheader("🔍 Detailed Findings")
                findings = report["detailed_findings"]

                for finding in findings[:6]:  # Show top 6 findings
                    with st.expander(f"**{finding.get('pathology', 'Unknown')}** - {finding.get('confidence', 'Unknown')} confidence"):
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            st.write("**Description:**")
                            st.write(finding.get("description", "No description available"))
                            
                            if "differential" in finding:
                                st.write("**Differential Diagnosis:**")
                                st.write(finding["differential"])
                            
                            if "severity" in finding:
                                st.write("**Severity:**")
                                st.write(finding["severity"])
                                
                        with col2:
                            confidence = finding.get("confidence", "Unknown")
                            if confidence != "Unknown":
                                st.metric("Confidence", confidence)
                            
                            location = finding.get("location", "Not specified")
                            st.metric("Location", location)
            
            # Inter-Pathology Clinical Correlations
            if "raw_vlm_response" in report:
                raw_response = report["raw_vlm_response"]
                # Look for the numbered section "2. INTER-PATHOLOGY CLINICAL CORRELATIONS:"
                if "INTER-PATHOLOGY CLINICAL CORRELATIONS" in raw_response:
                    st.subheader("🔗 Inter-Pathology Clinical Correlations")
                    
                    # Parse the correlations data
                    correlations_data = _parse_clinical_correlations(raw_response)
                    
                    # Display confidence level
                    confidence_color = {
                        "high": "🟢",
                        "moderate": "🟡", 
                        "low": "🔴"
                    }.get(correlations_data["confidence"], "🔵")
                    
                    st.markdown(f"**Confidence Level:** {confidence_color} {correlations_data['confidence'].title()}")
                    
                    # Check if we have any parsed data, if not show raw text
                    has_parsed_data = (correlations_data["urgent_findings"] or 
                                     correlations_data["clinical_patterns"] or 
                                     correlations_data["moderate_priority"] or 
                                     correlations_data["recommendation"])
                    
                    if has_parsed_data:
                        # Urgent Findings
                        if correlations_data["urgent_findings"]:
                            st.markdown("### 🚨 URGENT FINDINGS")
                            for finding in correlations_data["urgent_findings"]:
                                with st.expander(f"🔴 **{finding['pathology']}** - URGENT", expanded=True):
                                    st.error(f"**Description:** {finding['description']}")
                                    st.markdown("**Priority:** URGENT - Requires immediate clinical attention")
                        
                        # Clinical Patterns
                        if correlations_data["clinical_patterns"]:
                            st.markdown("### 🔍 CLINICAL PATTERNS IDENTIFIED")
                            for pattern in correlations_data["clinical_patterns"]:
                                with st.expander(f"🟠 **{pattern['pattern']}** - HIGH PRIORITY"):
                                    st.warning(f"**Clinical Indication:** {pattern['description']}")
                                    st.markdown("**Priority:** HIGH - Requires timely evaluation and management")
                        
                        # Moderate Priority
                        if correlations_data["moderate_priority"]:
                            st.markdown("### ⚠️ MODERATE PRIORITY CORRELATIONS")
                            for item in correlations_data["moderate_priority"]:
                                with st.expander(f"🟡 **{item['finding']}** - MODERATE PRIORITY"):
                                    st.info("**Priority:** MODERATE - Requires timely evaluation")
                        
                        # Recommendation
                        if correlations_data["recommendation"]:
                            st.markdown("### 📋 CLINICAL RECOMMENDATION")
                            st.success(f"**Recommendation:** {correlations_data['recommendation']}")
                        
                        # Summary metrics
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("🚨 Urgent Findings", len(correlations_data["urgent_findings"]))
                        with col2:
                            st.metric("🔍 Clinical Patterns", len(correlations_data["clinical_patterns"]))
                        with col3:
                            st.metric("⚠️ Moderate Priority", len(correlations_data["moderate_priority"]))
                        with col4:
                            total_correlations = (len(correlations_data["urgent_findings"]) + 
                                                len(correlations_data["clinical_patterns"]) + 
                                                len(correlations_data["moderate_priority"]))
                            st.metric("📊 Total Correlations", total_correlations)
                    else:
                        # Fallback: Display raw correlations text with basic formatting
                        st.warning("⚠️ Using fallback display - showing raw correlations content")
                        
                        # Extract the specific section for display
                        inter_path_match = re.search(r"2\.\s*INTER-PATHOLOGY CLINICAL CORRELATIONS:(.*?)(?=\n3\.|$)", raw_response, re.DOTALL | re.IGNORECASE)
                        if inter_path_match:
                            correlations_text = inter_path_match.group(1).strip()
                            
                            # Look for Clinical Description section
                            desc_match = re.search(r"Clinical Description:\s*(.*?)(?=├─|└─|$)", correlations_text, re.DOTALL | re.IGNORECASE)
                            if desc_match:
                                clinical_desc = desc_match.group(1).strip()
                                
                                # Split into sections and display with basic formatting
                                if "URGENT:" in clinical_desc:
                                    urgent_section = re.search(r"(URGENT:.*?)(?=CLINICAL PATTERNS|$)", clinical_desc, re.DOTALL | re.IGNORECASE)
                                    if urgent_section:
                                        st.markdown("### 🚨 URGENT FINDINGS")
                                        st.error(urgent_section.group(1).strip())
                                
                                if "CLINICAL PATTERNS" in clinical_desc:
                                    patterns_section = re.search(r"(CLINICAL PATTERNS.*?)(?=MODERATE PRIORITY|$)", clinical_desc, re.DOTALL | re.IGNORECASE)
                                    if patterns_section:
                                        st.markdown("### 🔍 CLINICAL PATTERNS IDENTIFIED")
                                        st.warning(patterns_section.group(1).strip())
                                
                                if "MODERATE PRIORITY:" in clinical_desc:
                                    moderate_section = re.search(r"(MODERATE PRIORITY:.*?)(?=RECOMMENDATION|$)", clinical_desc, re.DOTALL | re.IGNORECASE)
                                    if moderate_section:
                                        st.markdown("### ⚠️ MODERATE PRIORITY CORRELATIONS")
                                        st.info(moderate_section.group(1).strip())
                                
                                if "RECOMMENDATION:" in clinical_desc:
                                    rec_section = re.search(r"(RECOMMENDATION:.*?)(?=\n|$)", clinical_desc, re.IGNORECASE)
                                    if rec_section:
                                        st.markdown("### 📋 CLINICAL RECOMMENDATION")
                                        st.success(rec_section.group(1).strip())
                            else:
                                st.text(correlations_text)
                        else:
                            # Last resort: show any line containing "correlation"
                            correlation_lines = [line for line in raw_response.split('\n') 
                                               if 'correlation' in line.lower()]
                            if correlation_lines:
                                st.text('\n'.join(correlation_lines))
            
            # Raw VLM Response
            if "raw_vlm_response" in report:
                with st.expander("📋 Complete AI Report"):
                    st.text(report["raw_vlm_response"])

    except requests.HTTPError as e:
        st.error(f"Server returned {e.response.status_code}: {e.response.text}")
    except Exception as exc:
        st.exception(exc)
else:
    st.info("Upload a chest‑X‑ray image and press **Run full pipeline**")
