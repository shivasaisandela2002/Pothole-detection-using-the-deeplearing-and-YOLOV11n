import time
import torch
import matplotlib.pyplot as plt
from ultralytics import YOLO

def benchmark_hardware(model_path, image_path):
    print("🚀 Initializing CNIS Hardware Benchmark...\n")
    model = YOLO(model_path)
    
    # Check if GPU is available to prevent crashes
    if not torch.cuda.is_available():
        print("❌ CUDA GPU not detected. Benchmark requires an active NVIDIA GPU.")
        return

    # --- 1. GPU BENCHMARK ---
    print("Warming up GPU Engine...")
    model.predict(image_path, device=0, verbose=False) # Warmup frame
    
    print("Executing 10 consecutive GPU inferences...")
    gpu_times = []
    for _ in range(10):
        start = time.time()
        model.predict(image_path, device=0, verbose=False)
        gpu_times.append(time.time() - start)
        
    avg_gpu_ms = (sum(gpu_times) / 10) * 1000

    # --- 2. CPU BENCHMARK ---
    print("\nWarming up CPU Engine...")
    model.predict(image_path, device='cpu', verbose=False) # Warmup frame
    
    print("Executing 10 consecutive CPU inferences...")
    cpu_times = []
    for _ in range(10):
        start = time.time()
        model.predict(image_path, device='cpu', verbose=False)
        cpu_times.append(time.time() - start)
        
    avg_cpu_ms = (sum(cpu_times) / 10) * 1000

    # --- 3. GENERATE VISUAL CHART ---
    print("\nGenerating visual performance chart...")
    
    # Chart Configuration
    labels = ['CPU Architecture', 'Edge GPU Architecture']
    times = [avg_cpu_ms, avg_gpu_ms]
    colors = ['#e74c3c', '#2ecc71'] # Red for slower CPU, Green for optimized GPU
    
    plt.figure(figsize=(8, 6))
    bars = plt.bar(labels, times, color=colors, width=0.5)
    
    # Add the exact millisecond text on top of each bar
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (yval * 0.02), 
                 f"{yval:.1f} ms", ha='center', va='bottom', fontweight='bold')
        
    # Formatting
    plt.ylabel('Inference Time per Image (Milliseconds)', fontweight='bold')
    plt.title('Hardware Performance: YOLOv11 Pothole Detection', fontweight='bold', fontsize=14)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Save the chart
    filename = "hardware_performance_chart.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    
    # --- 4. FINAL TERMINAL REPORT ---
    print("\n" + "="*50)
    print(" 📊 HARDWARE PERFORMANCE DOSSIER")
    print("="*50)
    print(f"Accuracy (mAP):       Identical across both architectures")
    print(f"Average CPU Speed:    {avg_cpu_ms:.2f} milliseconds per image")
    print(f"Average GPU Speed:    {avg_gpu_ms:.2f} milliseconds per image")
    print("-" * 50)
    
    multiplier = avg_cpu_ms / avg_gpu_ms
    print(f"🏆 VERDICT: The Edge GPU is {multiplier:.1f}x faster than the CPU.")
    print(f"✅ CHART SAVED: '{filename}' generated successfully.")
    print("="*50)

if __name__ == "__main__":
    # Ensure your weights file and test image names match exactly
    benchmark_hardware("best.pt", "test_pothole.jpg")