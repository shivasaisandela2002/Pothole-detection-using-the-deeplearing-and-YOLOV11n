# Pothole-detection-using-the-deeplearning-and-YOLOV11n

readme_content = Pothole-detection-using-the-deeplearning-and-YOLOV11n

### **📖 Simple Project Overview**
This project is an automated smart city tool that finds road hazards and reports them to the government. 

When a user uploads a photo of a damaged road, the system uses an AI vision model (YOLOv11) to instantly detect the pothole. It then automatically grabs the exact GPS location from the photo and sends those details to a cloud AI (Google Gemini). Gemini immediately writes a professional, ready-to-send complaint report for the municipal authorities so the road can be fixed faster.

---

### **🚀 Local Setup Instructions (Step-by-Step)**

## **Step 1: Download the Project**
Download this code to your computer or use Git to clone it into a new folder:
```
git clone https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n.git

cd SmartCity-Pothole-Detection
```
## **Step 2: Install the Required Software**
Open your terminal inside the project folder and tell Python to install the necessary libraries:
```
pip install -r requirements.txt

```
## Step 3: Add the AI "Brain"
Make sure your custom-trained YOLOv11 weights file (named best.pt) is placed directly inside the main project folder.

## Step 4: Connect to Google Gemini
The app needs your Google Gemini API key to write the official reports. You can quickly set it in your terminal before running the app:

For Windows: set GEMINI_API_KEY=your_api_key_here

For Mac/Linux: export GEMINI_API_KEY="your_api_key_here"

## Step 5: Run the Application!
Start the Streamlit dashboard by typing this command:
```
streamlit run app.py
```
### 📸 System Output & Results

Below is an example of the YOLOv11 Edge Vision Engine successfully detecting a road hazard and generating the spatial telemetry:
![YOLOv11 Pothole Detection Result](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n/blob/main/outputs/Screenshot%202026-06-24%20112321.png)

![YOLOv11 Pothole Detection Result](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n/blob/main/outputs/Screenshot%202026-06-24%20112420.png?raw=true)

![YOLOv11 Pothole Detection Result](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n/blob/main/outputs/Screenshot%202026-06-24%20112918.png?raw=true)

![YOLOv11 Pothole Detection Result](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n/blob/main/outputs/Screenshot%202026-06-24%20113008.png?raw=true)

![YOLOv11 Pothole Detection Result](https://github.com/shivasaisandela2002/Pothole-detection-using-the-deeplearing-and-YOLOV11n/blob/main/outputs/Screenshot%202026-06-24%20113032.png?raw=true)

