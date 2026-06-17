from ultralytics import YOLO

def generate_academic_metrics():
    print("🚀 Initializing CNIS Model Evaluation Sequence...\n")
    
    # 1. Load your custom trained model
    model = YOLO("best.pt")
    
    # 2. Run the validation sequence
    # This automatically tests the model against the unseen validation dataset
    print("Evaluating model against validation dataset...")
    metrics = model.val(data="data.yaml", split="val", plots=True, verbose=False)
    
    # 3. Extract the core metrics from the results object
    # The metrics are stored in arrays; we pull the first index (the pothole class)
    precision = metrics.results_dict['metrics/precision(B)']
    recall = metrics.results_dict['metrics/recall(B)']
    map50 = metrics.results_dict['metrics/mAP50(B)']
    
    # 4. Calculate the F1-Score mathematically
    if (precision + recall) > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0

    # 5. Print the Official Dossier for your project documentation
    print("\n" + "="*50)
    print(" 📊 OFFICIAL YOLOv11 EVALUATION METRICS")
    print("="*50)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-Score:  {f1_score:.3f}")
    print(f"mAP@0.5:   {map50:.3f}")
    print("-" * 50)
    print("✅ Run complete. Use these exact values in your project table.")
    print("="*50)

if __name__ == "__main__":
    generate_academic_metrics()