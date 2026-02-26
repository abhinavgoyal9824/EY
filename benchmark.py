import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import VGG16, ResNet50, MobileNetV2
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess


# ----------------------------
# Create Output Directory
# ----------------------------
os.makedirs("output", exist_ok=True)

# ----------------------------
# Dummy Image (224x224x3)
# ----------------------------
dummy_image = np.random.rand(1, 224, 224, 3).astype(np.float32)

# ----------------------------
# Models Dictionary
# ----------------------------
models = {
    "VGG16": {
        "model": VGG16(weights="imagenet"),
        "preprocess": vgg_preprocess
    },
    "ResNet50": {
        "model": ResNet50(weights="imagenet"),
        "preprocess": resnet_preprocess
    },
    "MobileNetV2": {
        "model": MobileNetV2(weights="imagenet"),
        "preprocess": mobilenet_preprocess
    }
}

results = []

# ----------------------------
# Benchmark Each Model
# ----------------------------
for name, config in models.items():
    print(f"\nBenchmarking {name}...")

    model = config["model"]
    preprocess = config["preprocess"]

    # Count Parameters
    total_params = model.count_params()
    total_params_millions = total_params / 1e6

    # Preprocess Image
    processed_image = preprocess(dummy_image.copy())

    # Warm-up Run
    model.predict(processed_image)

    # Measure Latency (100 runs)
    start_time = time.time()

    for _ in range(100):
        model.predict(processed_image, verbose=0)

    end_time = time.time()

    avg_time = (end_time - start_time) / 100
    avg_time_ms = avg_time * 1000
    fps = 1 / avg_time

    results.append([
        name,
        round(total_params_millions, 2),
        round(avg_time_ms, 2),
        round(fps, 2)
    ])

# ----------------------------
# Create Comparison Table
# ----------------------------
df = pd.DataFrame(results, columns=[
    "Model Name",
    "Parameters (Millions)",
    "Inference Time (ms)",
    "Estimated FPS"
])

print("\n=== Comparison Table ===")
print(df)

# Save CSV
df.to_csv("output/comparison_table.csv", index=False)

# ----------------------------
# Recommendation
# ----------------------------
recommendation = """
For edge deployment on a Raspberry Pi, MobileNetV2 is the best choice.
It has significantly fewer parameters and lower inference latency compared to VGG16 and ResNet50.
Its lightweight architecture provides a strong balance between accuracy and speed, making it ideal for CPU-only environments.
"""

with open("output/recommendation.txt", "w") as f:
    f.write(recommendation)

print("\nRecommendation saved to output/recommendation.txt")
print("Comparison table saved to output/comparison_table.csv")