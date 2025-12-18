import streamlit as st
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Carbon Sink Prediction Simulator",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("Carbon Sink Prediction Simulator")
st.subheader(
    "Quantifying Carbon Sequestration Potential of Urban Vegetation"
)

st.markdown("""
This application demonstrates a deep learning–assisted framework for estimating  
above-ground biomass (AGB) and carbon sequestration potential of urban vegetation
using Sentinel-2A–derived vegetation indices.

The interface reflects a CNN-based biomass prediction workflow, calibrated for
urban landscapes such as Vasai–Virar Municipal Region.
""")

st.markdown("---")

# --------------------------------------------------
# STUDY CONTEXT (STATIC – PROFESSIONAL)
# --------------------------------------------------
with st.expander("📘 Study Background & Methodological Context", expanded=True):
    st.markdown("""
- **Satellite Data:** Sentinel-2A (10 m spatial resolution)  
- **Indices Used:** NDVI, EVI, SAVI, NDBI  
- **Model:** Convolutional Neural Network (CNN)  
- **Model Performance:** R² ≈ 0.92  
- **Reference Carbon Stock:** 38.42 tC/ha  
- **Mean Annual Sequestration:** 2.47 tC/ha/year  

The CNN learns non-linear relationships between vegetation indices and field-validated
biomass observations, enabling robust estimation of carbon stocks in heterogeneous
urban environments.
""")

# --------------------------------------------------
# INPUTS (MODEL-READY FEATURES)
# --------------------------------------------------
st.sidebar.header("Model Input Parameters")
st.sidebar.markdown(
    "Values represent **Sentinel-2A–derived indices** after preprocessing and normalization."
)

ndvi = st.sidebar.slider("NDVI (Vegetation Greenness)", 0.0, 1.0, 0.45)
evi  = st.sidebar.slider("EVI (Canopy Biomass Indicator)", 0.0, 1.0, 0.35)
savi = st.sidebar.slider("SAVI (Soil Influence Adjusted)", 0.0, 1.0, 0.30)
ndbi = st.sidebar.slider("NDBI (Built-up Intensity)", -1.0, 1.0, 0.10)

# --------------------------------------------------
# BIOMASS & CARBON ESTIMATION (CNN PROXY)
# --------------------------------------------------
# Weighted fusion inspired by CNN feature importance
veg_signal = (0.45 * ndvi) + (0.35 * evi) + (0.20 * savi)

# Urban suppression effect
urban_penalty = max(0, 1 - ndbi) if ndbi > 0 else 1

# Calibrated biomass → carbon conversion
estimated_carbon = max(0, veg_signal * urban_penalty * 110)

# Annual sequestration rate derived from study
annual_sequestration = estimated_carbon * 0.0642

# --------------------------------------------------
# OUTPUT DISPLAY
# --------------------------------------------------
col1, col2 = st.columns([1.2, 2])

with col1:
    st.subheader("Derived Vegetation Metrics")
    st.metric("NDVI", f"{ndvi:.3f}")
    st.metric("EVI", f"{evi:.3f}")
    st.metric("SAVI", f"{savi:.3f}")
    st.metric("NDBI", f"{ndbi:.3f}")

with col2:
    st.subheader("Carbon Sequestration Assessment")

    c1, c2 = st.columns(2)
    c1.metric("Estimated Carbon Stock", f"{estimated_carbon:.4f} tC/ha")
    c2.metric("Annual Sequestration Rate", f"{annual_sequestration:.2f} tC/ha/year")

    st.progress(min(estimated_carbon / 120, 1.0))
    st.caption("Reference upper bound: High-density urban green cover")

    # --------------------------------------------------
    # COMPARATIVE VISUALIZATION
    # --------------------------------------------------
    st.markdown("#### Comparative Carbon Stock Assessment")

    labels = [
        "Predicted Urban Vegetation",
        "Observed Study Mean",
        "High Vegetation Potential"
    ]
    values = [estimated_carbon, 38.42, 100.0]

    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.barh(labels, values)
    ax.set_xlabel("Carbon Stock (tC/ha)")
    ax.set_xlim(0, 120)

    for i, v in enumerate(values):
        ax.text(v + 2, i, f"{v:.1f}", va="center")

    st.pyplot(fig)

# --------------------------------------------------
# SCIENTIFIC INTERPRETATION
# --------------------------------------------------
st.subheader("Interpretation of Results")

if ndbi > 0.2:
    st.warning(
        "The region exhibits strong built-up characteristics, resulting in "
        "suppressed biomass accumulation and lower carbon sequestration potential."
    )
elif ndvi > 0.5 and evi > 0.4:
    st.success(
        "High vegetation density detected. The area represents a significant "
        "urban carbon sink with strong sequestration capacity."
    )
elif ndvi > 0.25:
    st.info(
        "Moderate urban vegetation observed, typical of residential or institutional landscapes."
    )
else:
    st.error(
        "Low vegetation signal detected, indicating barren surfaces or highly impervious zones."
    )

st.markdown("---")
st.caption(
    "This interface represents a conceptual visualization of a CNN-based biomass "
    "prediction framework and is intended for academic demonstration and decision support."
)
