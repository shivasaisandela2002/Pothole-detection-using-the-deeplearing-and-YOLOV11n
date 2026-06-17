from ultralytics import YOLO
import torch

def main():
    # 1. Load the base YOLOv11 nano model
    model = YOLO("yolo11n.pt") 

    # 2. Start the training process
    # The RTX 5000 will crush through these epochs extremely fast
    results = model.train(
        data="data.yaml",   # Points to your downloaded dataset
        epochs=50,          # 50 passes through the data is a good start
        imgsz=640,          # Standard image size
        batch=16,           # How many images the GPU processes at once
        device=0,           # Forces it to use your CUDA GPU
        name="ghmc_pothole_model" 
    )
    print("\n[SUCCESS] Training complete! Your custom weights are saved in the 'runs/detect/' folder.")

if __name__ == "__main__":
    main()