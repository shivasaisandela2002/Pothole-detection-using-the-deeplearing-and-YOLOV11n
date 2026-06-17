import streamlit as st
import cv2
import numpy as np
import time
import os
import requests
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS, IFD
import pillow_heif
from ultralytics import YOLO
from streamlit_geolocation import streamlit_geolocation

# --- INITIALIZE APPLE IMAGE SUPPORT ---
pillow_heif.register_heif_opener()

# --- CONFIGURATION & SECURITY ---
st.set_page_config(page_title="Smart City Hazard Reporter", layout="wide")

try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except KeyError:
    st.error("🚨 Security Alert: GEMINI_API_KEY not found in Streamlit secrets. Please configure your credentials.")
    st.stop()

# --- AI VISION ENGINE INITIALIZATION ---
@st.cache_resource
def load_model():
    CUSTOM_MODEL = "best.pt"
    FALLBACK_MODEL = "yolo11n.pt"
    if os.path.exists(CUSTOM_MODEL):
        return YOLO(CUSTOM_MODEL)
    else:
        st.warning(f"Custom '{CUSTOM_MODEL}' not found. Falling back to base YOLO.")
        return YOLO(FALLBACK_MODEL) 

model = load_model()

# --- SECURITY & LOCALIZATION ENGINE ---
def get_decimal_from_dms(dms, ref):
    """Converts GPS Degrees, Minutes, Seconds into Decimal format robustly."""
    try:
        degrees = float(dms[0])
        minutes = float(dms[1])
        seconds = float(dms[2])
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref in ['S', 'W']:
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None

def extract_gps_from_image(image):
    """Aggressively extracts GPS EXIF using the modern IFD mapping technique."""
    try:
        exif = image.getexif()
        if not exif:
            return None, None
            
        # specifically target the GPS Image File Directory (IFD)
        gps_ifd = exif.get_ifd(IFD.GPSInfo)
        if not gps_ifd:
            return None, None
            
        gps_info = {}
        for key, val in gps_ifd.items():
            tag_name = GPSTAGS.get(key, key)
            gps_info[tag_name] = val
            
        if "GPSLatitude" in gps_info and "GPSLongitude" in gps_info:
            lat = get_decimal_from_dms(gps_info["GPSLatitude"], gps_info.get("GPSLatitudeRef", "N"))
            lon = get_decimal_from_dms(gps_info["GPSLongitude"], gps_info.get("GPSLongitudeRef", "E"))
            if lat and lon:
                return str(lat), str(lon)
        return None, None
    except Exception as e:
        return None, None

# --- MOCK TRAFFIC DATA API ---
def fetch_traffic_data(lat, lon):
    time.sleep(1) 
    return {
        "current_congestion": "Severe",
        "historical_peak_hours": "08:00 - 10:30 and 17:30 - 20:30",
        "accident_risk_index": 8.8 
    }

# --- CLOUD LLM INTEGRATION ---
def generate_ghmc_report(pothole_count, traffic_data, lat, lon):
    LLM_MODEL_NAME = "gemini-2.5-flash"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL_NAME}:generateContent?key={API_KEY}"
    
    prompt = f"""
    You are an automated civic infrastructure AI analyst. Write a brief, formal 3-paragraph report to the GHMC.
    Telemetry Data:
    - Hazard: {pothole_count} Pothole(s) detected via Edge AI
    - Location: GPS {lat}, {lon}
    - Current Traffic Congestion: {traffic_data['current_congestion']}
    - Historical Peak Hours: {traffic_data['historical_peak_hours']}
    - Calculated Accident Risk: {traffic_data['accident_risk_index']}/10
    Instructions: Explain the risk this poses to two-wheelers during peak hours. Request immediate road maintenance. Keep tone professional.
    """
    
    headers = {'Content-Type': 'application/json'}
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    
    max_retries = 3
    retry_delay = 2.0
    
    for attempt in range(max_retries):
        try:
            response = requests.post(url, headers=headers, json=payload)
            if response.status_code in [503, 429]:
                st.toast(f"⚠️ Cloud server overloaded. Retrying... (Attempt {attempt+1}/{max_retries})")
                time.sleep(retry_delay)
                retry_delay *= 2
                continue
            response.raise_for_status() 
            data = response.json()
            return data['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            return f"[NETWORK ERROR] Exception: {e}"
    return "[CRITICAL ERROR] Cloud API down."

# --- APPLICATION UI ---
st.title("🚧 Automated Infrastructure Risk Reporter")
st.markdown("Crowdsourced AI image analysis using Edge-to-Cloud architecture.")

# 1. Unified Session State Memory
if 'manual_lat' not in st.session_state: st.session_state.manual_lat = ""
if 'manual_lon' not in st.session_state: st.session_state.manual_lon = ""
if 'image_processed' not in st.session_state: st.session_state.image_processed = False
if 'report_generated' not in st.session_state: st.session_state.report_generated = False
if 'draft_report' not in st.session_state: st.session_state.draft_report = ""

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Incident Upload & Telemetry")
    uploaded_file = st.file_uploader("Upload Image of Road Damage", type=["jpg", "jpeg", "png", "heic"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image.convert("RGB"))
        
        # 1st Layer: Try EXIF Extraction
        if not st.session_state.image_processed:
            lat, lon = extract_gps_from_image(image)
            if lat and lon:
                # Inject directly into the text box memory
                st.session_state.manual_lat = lat
                st.session_state.manual_lon = lon
                st.toast("✅ Secure Image EXIF Location Extracted")
            else:
                st.toast("⚠️ Image has no EXIF data. Please use device location.")
            st.session_state.image_processed = True
            st.rerun() # Force UI refresh

    st.markdown("---")
    st.markdown("📍 **Fetch Live Device Location**")
    
    # 2nd Layer: Ask browser/mobile for live hardware location
    location = streamlit_geolocation()
    if location and location.get('latitude'):
        new_lat = str(round(location['latitude'], 6))
        new_lon = str(round(location['longitude'], 6))
        
        # Only update and refresh if the location is new (prevents infinite loop)
        if st.session_state.manual_lat != new_lat or st.session_state.manual_lon != new_lon:
            st.session_state.manual_lat = new_lat
            st.session_state.manual_lon = new_lon
            st.rerun() # Force UI refresh so the boxes populate instantly
            
        st.success("✅ Device GPS Location Captured")
        
    # The text inputs now automatically read from their designated session state keys
    manual_lat = st.text_input("Final Latitude", key="manual_lat")
    manual_lon = st.text_input("Final Longitude", key="manual_lon")

with col2:
    st.subheader("2. AI Analysis")
    if uploaded_file is not None:
        st.image(image, caption="Uploaded Evidence", width="stretch")
        
        if st.button("Initialize Threat Analysis & Generate Report", use_container_width=True):
            if not manual_lat or not manual_lon:
                st.error("🚨 Missing telemetry. Provide coordinates before transmitting.")
            else:
                with st.spinner("Running YOLO Vision Engine..."):
                    results = model.predict(img_array, conf=0.30)
                    res_plotted = results[0].plot()
                    st.image(res_plotted, caption="AI Detected Hazards", width="stretch")
                    detections = results[0].boxes
                    
                    if len(detections) > 0:
                        st.success(f"Critical Hazard Confirmed: {len(detections)} anomaly(s).")
                        with st.spinner("Fetching Traffic Telemetry..."):
                            traffic = fetch_traffic_data(manual_lat, manual_lon)
                        with st.spinner("Transmitting Data via HTTP REST API..."):
                            st.session_state.draft_report = generate_ghmc_report(len(detections), traffic, manual_lat, manual_lon)
                            st.session_state.final_lat = manual_lat
                            st.session_state.final_lon = manual_lon
                            st.session_state.report_generated = True
                    else:
                        st.warning("No hazard detected.")

if uploaded_file is None:
    st.session_state.image_processed = False
    st.session_state.report_generated = False

if st.session_state.report_generated:
    st.markdown("---")
    st.subheader("Official Draft Report")
    st.info(st.session_state.draft_report)
    if st.button("Transmit to GHMC Database"):
        db_folder = "GHMC_Database_Logs"
        os.makedirs(db_folder, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{db_folder}/Incident_{timestamp}.txt"
        with open(filename, "w") as file:
            file.write(f"LAT: {st.session_state.final_lat} | LON: {st.session_state.final_lon}\n")
            file.write("--- OFFICIAL REPORT ---\n")
            file.write(st.session_state.draft_report)
        st.success(f"✅ Data logged securely as `{filename}`")
        st.balloons()
