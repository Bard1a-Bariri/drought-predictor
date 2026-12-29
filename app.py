import os
import streamlit as st
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
import gdown
from weasyprint import HTML
import altair as alt
import requests
import pandas as pd
from datetime import date, timedelta
import tifffile
import urllib.request

@st.cache_resource
def download_and_load_models():
    ground_path = "ground_water_stress.pth"
    
    if os.path.exists(ground_path):
        with open(ground_path, "rb") as f:
            magic = f.read(4)
        if magic != b"PK\x03\x04":
            os.remove(ground_path)

    if not os.path.exists(ground_path):
        ground_id = "1WDDSMYceMJ9NrzdGAkVnun4kNEtWE1PG"
        gdown.download(id=ground_id, output=ground_path, quiet=False)
        
        with open(ground_path, "rb") as f:
            if f.read(4) != b"PK\x03\x04":
                os.remove(ground_path)
                direct_url = f"https://drive.usercontent.google.com/download?id={ground_id}&export=download&confirm=t"
                urllib.request.urlretrieve(direct_url, ground_path)

    sat_path = "satellite_droughtwatch.pth"
    if not os.path.exists(sat_path):
        sat_id = "17h_ATL2kZrS0VTXIMXpytH6VsFi1jSB8"
        gdown.download(id=sat_id, output=sat_path, quiet=False)

download_and_load_models()

def fetch_open_meteo_history(lat: float, lon: float, months: int = 6):
    end_date = date.today() - timedelta(days=5) 
    start_date = end_date - timedelta(days=months * 30)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "precipitation_sum,soil_moisture_0_to_7cm_mean",
        "timezone": "auto",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    daily = resp.json()["daily"]

    df = pd.DataFrame({
        "date": pd.to_datetime(daily["time"]),
        "precip_mm": daily["precipitation_sum"],
        "soil_moisture": daily["soil_moisture_0_to_7cm_mean"],
    }).dropna()
    return df

from model import (
    GroundDroughtModel,
    SatelliteDroughtModel,
    calculate_pred,
    generate_gradcam,
    generate_prescriptive_drills,
)

st.set_page_config(
    page_title="TerraSight AI Platform",
    page_icon="🌾",
    layout="wide",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GROUND_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

SATELLITE_TRANSFORM = transforms.Compose([
    transforms.Resize((65, 65)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@st.cache_resource
def load_ground_model():
    model = GroundDroughtModel()
    loaded_successfully = False
    missing, unexpected = [], []
    try:
        checkpoint = torch.load("ground_water_stress.pth", map_location=DEVICE, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
        
        result = model.load_state_dict(state_dict, strict=False)
        missing = result.missing_keys
        unexpected = result.unexpected_keys
        loaded_successfully = len(missing) == 0
    except Exception as e:
        st.sidebar.error(f"Load error: {e}")
        loaded_successfully = False

    model.to(DEVICE)
    model.eval()
    return model, loaded_successfully, missing, unexpected

ground_model, is_loaded, missing_keys, unexpected_keys = load_ground_model()

if is_loaded:
    st.sidebar.success("Loaded Ground Model (All layers matched)")
else:
    st.sidebar.warning(f"Layer mismatch! Missing: {missing_keys[:4]} | Unexpected: {unexpected_keys[:4]}")

@st.cache_resource
def load_satellite_model():
    model = SatelliteDroughtModel(in_channels=10, num_classes=4)
    try:
        model.load_state_dict(torch.load("satellite_droughtwatch.pth", map_location=DEVICE))
        st.sidebar.success("Loaded Satellite Model")
    except Exception:
        st.sidebar.warning("Could not load satellite_droughtwatch.pth (using unweighted model)")
    model.to(DEVICE)
    model.eval()
    return model

satellite_model = load_satellite_model()

def generate_time_series_data(current_risk_score, months=6):
    np.random.seed(int(current_risk_score * 10000))
    
    current_ndvi = max(0.05, 0.85 - (current_risk_score * 0.7))
    
    dates = pd.date_range(end=pd.Timestamp.now(), periods=months, freq="ME")
    
    historical_ndvi = []
    for i in range(months - 1, -1, -1):
        val = current_ndvi + (0.015 * i) + np.random.normal(0, 0.015)
        historical_ndvi.append(min(0.85, max(0.05, val)))
    
    df = pd.DataFrame({
        "Month": dates.strftime("%b %Y"),
        "NDVI Baseline": [0.65] * months,
        "Observed NDVI": historical_ndvi
    })
    
    loss_rate = df["Observed NDVI"].iloc[-1] - df["Observed NDVI"].iloc[-2]
    return df, loss_rate

def generate_pdf_report(region_name, risk_tier, risk_percentage, steps, loss_rate=None):
    steps_html = "".join([f"<li>{step}</li>" for step in steps])
    trend_html = f"<p><strong>Drought Speed Index (&Delta;NDVI/&Delta;t):</strong> {loss_rate:.3f}</p>" if loss_rate is not None else ""
    
    html_template = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
        body {{ font-family: 'Helvetica', sans-serif; color: #1e293b; padding: 20px; }}
        .header {{ background: #0f172a; color: white; padding: 15px; border-radius: 6px; }}
        .header h1 {{ margin: 0; color: #38bdf8; font-size: 18pt; }}
        .card {{ border: 1px solid #e2e8f0; padding: 15px; margin-top: 15px; border-radius: 6px; }}
        .badge {{ background-color: #fef2f2; color: #dc2626; padding: 4px 8px; font-weight: bold; border-radius: 4px; }}
    </style>
    </head>
    <body>
        <div class="header">
            <h1>TERRASIGHT DIAGNOSTIC REPORT</h1>
            <p>Automated Environmental Assessment & Decision Support Platform</p>
        </div>
        <div class="card">
            <h3>Assessment Metrics</h3>
            <p><strong>Target Region:</strong> {region_name}</p>
            <p><strong>Status Tier:</strong> <span class="badge">{risk_tier}</span></p>
            <p><strong>Calculated Drought Risk Score:</strong> {risk_percentage:.1f}%</p>
            {trend_html}
        </div>
        <div class="card">
            <h3>Actionable Next Steps</h3>
            <ul>{steps_html}</ul>
        </div>
    </body>
    </html>
    """
    return HTML(string=html_template).write_pdf()

st.title("🌾 TerraSight AI Platform")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🌿 Ground Assessment", "🛰️ Satellite Assessment", "Historical Trends"])

with tab1:
    st.header("Ground Drought Calculator")
    st.write("Upload a photo of plant leaves to analyze water stress levels...")

    input_method = st.radio("Select Input Method:", ["Upload Image File", "Use Web Camera"], horizontal=True)

    uploaded_file = None
    if input_method == "Upload Image File":
        uploaded_file = st.file_uploader("Choose a leaf photo...", type=["jpg", "jpeg", "png"], key="ground_uploader")
    else:
        uploaded_file = st.camera_input("Take a picture...")

    if uploaded_file is not None:
        raw_img = Image.open(uploaded_file).convert("RGB")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Input")
            st.image(raw_img, use_container_width=True)

        input_tensor = GROUND_TRANSFORM(raw_img).unsqueeze(0).to(DEVICE)

        if st.button("Run Analysis", type="primary"):
            with st.spinner("Analyzing image & preparing heatmap..."):
                result = calculate_pred(input_tensor, ground_model)
                risk_score = result["risk_score"]
                tier, drills = generate_prescriptive_drills(risk_score)
                gradcam_img = generate_gradcam(input_tensor, ground_model, raw_img)

                st.session_state["ground_results"] = {
                    "risk_score": risk_score,
                    "tier": tier,
                    "drills": drills,
                    "gradcam_img": gradcam_img
                }

        if "ground_results" in st.session_state:
            res = st.session_state["ground_results"]
            risk_score = res["risk_score"]
            tier = res["tier"]
            drills = res["drills"]

            with col2:
                st.subheader("Corresponding Heatmap")
                st.image(res["gradcam_img"], use_container_width=True)

            st.markdown("---")
            st.subheader("Results")

            metric_col1, metric_col2 = st.columns(2)
            with metric_col1:
                st.metric(label="Drought Risk Index", value=f"{risk_score * 100:.1f}%")
                st.progress(risk_score)
            
            with metric_col2:
                if risk_score >= 0.7:
                    st.error(f"Alert Level: {tier}")
                elif risk_score >= 0.4:
                    st.warning(f"Alert Level: {tier}")
                else:
                    st.success(f"Alert Level: {tier}")

            st.subheader("📋 What to do next")
            for step in drills:
                st.markdown(f"* {step}")

            pdf_bytes = generate_pdf_report("Ground Leaf Scan", tier, risk_score * 100, drills)
            st.download_button(
                label="📄 Export PDF Report",
                data=pdf_bytes,
                file_name="ground_drought_report.pdf",
                mime="application/pdf"
            )

with tab2:
    st.header("Satellite Landscape Index")
    st.write("Upload a satellite tile image to determine grazing land capacity.")

    input_mode = st.radio(
        "Select Input Mode",
        [
            "10-Band Sentinel-2 GeoTIFF (.tif / .tiff) — Validated",
            "RGB Approximation Mode (Demo Only)"
        ],
        horizontal=False
    )

    input_satellite_tensor = None
    raw_sat_img = None
    sat_file_uploaded = False

    if input_mode.startswith("10-Band"):
        sat_file = st.file_uploader("Upload 10-Band Sentinel-2 Tile (.tif)", type=["tif", "tiff"], key="sat_uploader_tif")
        if sat_file is not None:
            import tifffile
            import numpy as np
            
            arr = tifffile.imread(sat_file).astype(np.float32)
            
            if arr.ndim == 3 and arr.shape[-1] == 10 and arr.shape[0] != 10:
                arr = np.transpose(arr, (2, 0, 1))
                
            if arr.shape[0] != 10:
                st.error(f"Expected 10 spectral bands, got {arr.shape[0]}. Please upload a valid Sentinel-2 file.")
            else:
                if arr.max() > 1.5:
                    arr = arr / 10000.0
                arr = np.clip(arr, 0.0, 1.0)
                input_satellite_tensor = torch.from_numpy(arr).unsqueeze(0).to(DEVICE)
                

                rgb_preview = np.transpose(arr[[3, 2, 0], :, :], (1, 2, 0))
                rgb_preview = np.clip(rgb_preview * 3.0, 0, 1) * 255.0
                raw_sat_img = Image.fromarray(rgb_preview.astype(np.uint8))
                sat_file_uploaded = True

    else:
        st.warning("⚠️ **RGB Approximation Mode (Demo Only):** Standard JPG/PNG photos lack near-infrared/moisture bands. True 10-band Sentinel-2 `.tif` input is required for validated model accuracy.")
        sat_file = st.file_uploader("Upload Satellite Tile (JPG/PNG)", type=["jpg", "jpeg", "png"], key="sat_uploader_rgb")

        if sat_file is not None:
            raw_sat_img = Image.open(sat_file).convert("RGB")
            
            rgb_tensor = SATELLITE_TRANSFORM(raw_sat_img)
            R = rgb_tensor[0:1, :, :]
            G = rgb_tensor[1:2, :, :]
            B = rgb_tensor[2:3, :, :]

            NIR = G * 2.0        
            SWIR1 = G * 0.5      
            SWIR2 = R * 0.3      

            ten_band_tensor = torch.cat([B, B, G, R, NIR, SWIR1, SWIR2, G, B, R], dim=0)
            input_satellite_tensor = ten_band_tensor.unsqueeze(0).to(DEVICE)
            sat_file_uploaded = True

    if sat_file_uploaded and input_satellite_tensor is not None and raw_sat_img is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Uploaded Tile")
            st.image(raw_sat_img, use_container_width=True)

        if st.button("Run Satellite Analysis", type="primary"):
            with st.spinner("Processing spectral array & computing temporal trends..."):
                res = calculate_pred(input_satellite_tensor, satellite_model)
                gradcam_satellite_img = generate_gradcam(input_satellite_tensor, satellite_model, raw_sat_img)
                probs = res["class_probabilities"]

                drought_risk_score = (probs[0] * 1.00) + (probs[1] * 0.85) + (probs[2] * 0.10) + (probs[3] * 0.00)
                drought_percentage = float(drought_risk_score) * 100        

                if drought_percentage >= 60:
                    status_tier = "CRITICAL DROUGHT RISK"
                    status_color = "error"
                    next_steps = [
                        "Move cattle immediately: Transfer herds off overgrazed paddocks right away to give remaining grass roots a chance to survive.",
                        "Ration water supplies: Inspect all troughs and pipes for leaks today, and prioritize livestock drinking needs over crop irrigation.",
                        "Source backup feed: Order supplemental hay or silage now before local prices spike or local feed runs out.",
                        "Daily pasture checks: Walk the pastures daily to check grass height and soil cracks so you can spot worsening dry spots early."
                    ]
                elif drought_percentage >= 30:
                    status_tier = "MODERATE DROUGHT WARNING"
                    status_color = "warning"
                    next_steps = [
                        "Shorten grazing times: Rotate cattle through paddocks twice as quickly so they don't graze grass below 3-4 inches.",
                        "Audit irrigation equipment: Check sprinklers and drip lines for clogged nozzles, and run watering systems only at night or early morning to cut evaporation.",
                        "Test soil moisture on foot: Take a soil probe or shovel to low spots and exposed ridges to see how deep moisture goes before deciding to irrigate.",
                        "Plan emergency feed options: Contact local suppliers to check current hay availability in case dry conditions stretch into next month."
                    ]
                else:
                    status_tier = "HEALTHY / MINIMAL DROUGHT RISK"
                    status_color = "success"
                    next_steps = [
                        "Stick to regular grazing rotations: Your grass growth is strong enough for your current herd size, so keep moving livestock on your standard schedule.",
                        "Clear out water catchment: Inspect pond inlets, gutters, and rainwater tanks now while conditions are good so they catch every drop during the next rain.",
                        "Maintain normal soil testing: Continue routine seasonal soil sampling to keep track of key nutrients like nitrogen and organic matter.",
                        "Rest paddocks evenly: Let grazed sections fully recover for 20-30 days before letting livestock back on them to build up root depth."
                    ]


                st.session_state["sat_results"] = {
                    "drought_percentage": drought_percentage,
                    "drought_risk_score": drought_risk_score,
                    "gradcam_img": gradcam_satellite_img,
                    "status_tier": status_tier,
                    "status_color": status_color,
                    "probs": probs,
                    "next_steps": next_steps
                }

        if "sat_results" in st.session_state:
            s_res = st.session_state["sat_results"]
            
            with col2:
                st.subheader("Model Diagnostics")
                st.metric(label="Calculated Drought Risk Index", value=f"{s_res['drought_percentage']:.1f}%")
                st.progress(float(s_res['drought_risk_score']))

                class_labels = [
                    "Class 0: Barren / Desert (High Risk)",
                    "Class 1: Sparse Vegetation (Moderate Risk)",
                    "Class 2: Moderate Growth (Low Risk)",
                    "Class 3: Dense Pasture (Minimal Risk)",
                ]

                if s_res['status_color'] == "error":
                    st.error(f"**Status:** {s_res['status_tier']}")
                elif s_res['status_color'] == "warning":
                    st.warning(f"**Status:** {s_res['status_tier']}")
                else:
                    st.success(f"**Status:** {s_res['status_tier']}")

                st.markdown("---")
                st.subheader("Class Probability Distribution")
                for label, prob in zip(class_labels, s_res['probs']):
                    st.write(f"**{label}:** `{float(prob)*100:.1f}%`")
                    st.progress(float(prob))
        
            st.markdown("---")
            st.subheader("Corresponding Heatmap")
            st.image(s_res["gradcam_img"], use_container_width=True)

            st.markdown("---")
            st.subheader("📋 Recommended Next Steps")
            for step in s_res['next_steps']:
                st.markdown(f"* {step}")

            sat_pdf_bytes = generate_pdf_report(
                "Satellite Tile Assessment", 
                s_res['status_tier'], 
                s_res['drought_percentage'], 
                s_res['next_steps'],
            )
            st.download_button(
                label="📄 Export Satellite Assessment PDF",
                data=sat_pdf_bytes,
                file_name="satellite_drought_report.pdf",
                mime="application/pdf"
            )
with tab3:
    st.header("Real-Time Environmental & Vegetation Trends")

    st.subheader("6-Month Field Trend (Real Environmental Data)")
    col1, col2 = st.columns(2)
    lat = col1.number_input("Latitude", value=45.4215, format="%.4f")
    lon = col2.number_input("Longitude", value=-75.6972, format="%.4f")

    if st.button("Load 6-Month Open-Meteo Data"):
        with st.spinner("Fetching historical soil moisture & rainfall..."):
            hist_df = fetch_open_meteo_history(lat, lon)
            if not hist_df.empty:
                st.line_chart(hist_df.set_index("date")[["soil_moisture"]])
                st.bar_chart(hist_df.set_index("date")[["precip_mm"]])

                x = np.arange(len(hist_df))
                slope, _ = np.polyfit(x, hist_df["soil_moisture"].values, 1)
                st.metric("Soil Moisture Trend (per day)", f"{slope:+.6f} m³/m³")
                st.caption("Source: Open-Meteo Historical Weather Archive")

    st.divider()

    st.subheader("Historical Satellite Tile Trend (Real NDVI Slope)")
    tile_files = st.file_uploader(
        "Upload 2 to 6 dated 10-band Sentinel-2 tiles (.tif)",
        type=["tif", "tiff"],
        accept_multiple_files=True,
    )
    if tile_files and 2 <= len(tile_files) <= 6:
        records = []
        for i, f in enumerate(tile_files):
            arr = tifffile.imread(f).astype(np.float32)
            if arr.ndim == 3 and arr.shape[-1] == 10 and arr.shape[0] != 10:
                arr = np.transpose(arr, (2, 0, 1))
            if arr.shape[0] != 10:
                st.warning(f"Skipping {f.name}: expected 10 bands, got {arr.shape}.")
                continue

            red = arr[2]   # B4 (Red)
            nir = arr[6]   # B8 (Near-Infrared)
            ndvi = (nir - red) / (nir + red + 1e-6)
            mean_ndvi = float(np.nanmean(np.clip(ndvi, -1.0, 1.0)))

            d = st.date_input(f"Capture date for {f.name}", value=date.today() - timedelta(days=30 * (len(tile_files) - i)), key=f"date_{i}")
            records.append({"date": pd.to_datetime(d), "file": f.name, "mean_ndvi": mean_ndvi})

        if len(records) >= 2:
            ndvi_df = pd.DataFrame(records).sort_values("date")
            st.line_chart(ndvi_df.set_index("date")[["mean_ndvi"]])

            days = (ndvi_df["date"] - ndvi_df["date"].min()).dt.days.values
            if days.max() > 0:
                ndvi_slope, _ = np.polyfit(days, ndvi_df["mean_ndvi"].values, 1)
                st.metric("NDVI Slope (per 30 days)", f"{ndvi_slope * 30:+.4f}")
    elif tile_files:
        st.info("Please upload between 2 and 6 .tif tiles to compute a real multi-date trend.")