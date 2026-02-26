# Lab 2.3: Model Architecture Comparison

## Overview
This project benchmarks three popular CNN architectures (VGG16, ResNet50, and MobileNetV2) to determine the best model for edge deployment on resource-constrained devices like Raspberry Pi.

## Objective
Compare inference speed, model size, and computational efficiency to recommend the optimal architecture for edge deployment scenarios.

## Requirements
```bash
pip install -r requirements.txt
```

Dependencies:
- tensorflow>=2.10
- numpy
- pandas

## Usage
Run the benchmark script:
```bash
python benchmark.py
```

This will:
1. Load all three pre-trained models with ImageNet weights
2. Count parameters for each model
3. Measure inference latency over 100 runs
4. Generate comparison table and recommendation

## Results

### Comparison Table

| Model Name   | Parameters (Millions) | Inference Time (ms) | Estimated FPS |
|--------------|----------------------|---------------------|---------------|
| VGG16        | 138.36               | 180.96              | 5.53          |
| ResNet50     | 25.64                | 110.90              | 9.02          |
| MobileNetV2  | 3.54                 | 76.83               | 13.02         |

### Recommendation

For edge deployment on a Raspberry Pi, **MobileNetV2** is the best choice. It has significantly fewer parameters and lower inference latency compared to VGG16 and ResNet50. Its lightweight architecture provides a strong balance between accuracy and speed, making it ideal for CPU-only environments.

## Output Files
- `output/comparison_table.csv` - Detailed benchmark results
- `output/recommendation.txt` - Deployment recommendation

## Key Findings
- **MobileNetV2** is 39x smaller than VGG16 and 2.4x faster
- Achieves 13 FPS on CPU, suitable for real-time applications
- Best choice for memory-constrained edge devices

## Lab Information
- **Time**: 60 minutes
- **Type**: Individual
- **Scenario**: Edge deployment optimization for Raspberry Pi
