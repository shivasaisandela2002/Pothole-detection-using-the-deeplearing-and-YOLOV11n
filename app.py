import streamlit as st
import cv2
import numpy as np
import time
import os
import requests
from PIL import Image
from ultralytics import YOLO

# --- CONFIGURATION & SECURITY ---
st.set_page_config(page_title="Smart City Hazard Reporter", layout="wide")

# Securely load the API key from Streamlit Secrets
try:
    API_KEY = st.secrets["GEMINI_API_KEY"]
except KeyError:
    st.error("🚨 Security Alert: GEMINI_API_KEY not found in Streamlit secrets. Please configure your credentials.")
    st.stop()

# --- AI VISION ENGINE INITIALIZATION ---
@st.cache_resource
def load_model():
    """Loads the custom trained pothole model, falls back to base YOLO if missing."""
    # Explicitly defining the YOLO model names here
    CUSTOM_MODEL = "best.pt"
    FALLBACK_MODEL = "yolo11n.pt"
    
    if os.path.exists(CUSTOM_MODEL):
        return YOLO(CUSTOM_MODEL)
    else:
        st.warning(f"Custom '{CUSTOM_MODEL}' not found. Falling back to base YOLO.")
        return YOLO(FALLBACK_MODEL) 

model = load_model()

# --- MOCK TRAFFIC DATA API ---
def fetch_traffic_data(lat, lon):
    """Simulates pinging a historical GPS/Traffic API."""
    time.sleep(1) # Simulate network delay
    return {
        "current_congestion": "Severe",
        "historical_peak_hours": "08:00 - 10:30 and 17:30 - 20:30",
        "accident_risk_index": 8.8 
    }

# --- CLOUD LLM INTEGRATION (DIRECT HTTP REST API) ---
def generate_ghmc_report(pothole_count, traffic_data, lat, lon):
    """Sends a raw HTTP POST request to the Gemini API."""
    
    # Explicitly defining the Gemini model name here
    LLM_MODEL_NAME = "gemini-3.5-flash"
    
    prompt = f"""
    You are an automated civic infrastructure AI analyst. Write a brief, formal 3-paragraph report to the GHMC (Greater Hyderabad Municipal Corporation).
    
    Telemetry Data:
    - Hazard: {pothole_count} Pothole(s) detected via Edge AI
    - Location: GPS {lat}, {lon}
    - Current Traffic Congestion: {traffic_data['current_congestion']}
    - Historical Peak Hours: {traffic_data['historical_peak_hours']}
    - Calculated Accident Risk: {traffic_data['accident_risk_index']}/10
    
    Instructions: Explain the severe risk this poses to two-wheelers and heavy vehicles during peak hours. Request immediate road maintenance. Keep the tone highly professional, objective, and urgent. Do not include introductory filler words.
    """
    
    # Construct the exact API endpoint URL using the defined model name
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_MODEL_NAME}:generateContent?key={API_KEY}"
    
    # Package the prompt into a strict JSON payload
    headers = {'Content-Type': 'application/json'}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    
    try:
        # Transmit the data over the network
        response = requests.post(url, headers=headers, json=payload)
        
        # Check if the network response was successful
        if response.status_code == 200:
            data = response.json()
            return data['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"[API ERROR] Server returned HTTP {response.status_code}: {response.text}"
            
    except requests.exceptions.RequestException as e:
        return f"[NETWORK ERROR] Failed to transmit data packets. Details: {e}"

# --- APPLICATION UI ---
st.title("🚧 Automated Infrastructure Risk & Pothole Reporter")
st.markdown("Crowdsourced image analysis using Edge AI to automate municipal grievance reporting and traffic risk calculation.")

# 1. Initialize Streamlit Memory (Session State)
if 'report_generated' not in st.session_state:
    st.session_state.report_generated = False
if 'draft_report' not in st.session_state:
    st.session_state.draft_report = ""

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Incident Upload")
    uploaded_file = st.file_uploader("Upload Image of Road Damage", type=["jpg", "jpeg", "png"])
    
    st.text_input("GPS Latitude", value="17.4933", key="lat")
    st.text_input("GPS Longitude", value="78.3914", key="lon")

with col2:
    st.subheader("2. AI Analysis & Routing")
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        img_array = np.array(image)
        
        st.image(image, caption="Raw Uploaded Image", width="stretch")
        
        if st.button("Initialize Threat Analysis & Generate Report"):
            with st.spinner("Running YOLO Vision Engine locally..."):
                results = model.predict(img_array, conf=0.30)
                res_plotted = results[0].plot()
                st.image(res_plotted, caption="AI Detected Hazards", width="stretch")
                
                detections = results[0].boxes
                
                if len(detections) > 0:
                    st.success(f"Critical Infrastructure Hazard Confirmed: {len(detections)} anomaly(s) detected.")
                    
                    with st.spinner("Fetching GPS Traffic Telemetry..."):
                        traffic = fetch_traffic_data(st.session_state.lat, st.session_state.lon)
                        
                    with st.spinner("Transmitting Data via HTTP REST API..."):
                        # Save the generated report into Streamlit's memory
                        st.session_state.draft_report = generate_ghmc_report(len(detections), traffic, st.session_state.lat, st.session_state.lon)
                        st.session_state.report_generated = True
                else:
                    st.warning("No hazard detected in this image. Please upload a clearer angle.")

# 3. The Transmission Panel (Stays visible because of Session State)
if st.session_state.report_generated:
    st.markdown("---")
    st.subheader("Official Draft Report")
    st.info(st.session_state.draft_report)
    
    # 4. The Database Logging Logic
    if st.button("Transmit to GHMC & Local Traffic Police Database"):
        
        # Create a local folder to act as your secure database
        db_folder = "GHMC_Database_Logs"
        os.makedirs(db_folder, exist_ok=True)
        
        # Create a unique filename using a timestamp
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f"{db_folder}/Incident_{timestamp}.txt"
        
        # Write the data to the file
        with open(filename, "w") as file:
            file.write(f"LATITUDE: {st.session_state.lat}\n")
            file.write(f"LONGITUDE: {st.session_state.lon}\n")
            file.write("--- OFFICIAL REPORT ---\n")
            file.write(st.session_state.draft_report)
            
        st.success(f"✅ Data securely transmitted and logged to the central server! (Saved locally as `{filename}`)")
        st.balloons() # Adds a nice visual flair for your presentation