import importlib.util
import os
import pickle

# 1. Check if m2cgen is installed
if importlib.util.find_spec("m2cgen") is None:
    raise ImportError("m2cgen is required. Run: pip install m2cgen")

import m2cgen

# 2. Define file paths
MODEL_PICKLE = "asl_model_lite.p"
JAVA_OUTPUT = "ASLClassifier.java"

if not os.path.exists(MODEL_PICKLE):
    raise FileNotFoundError(f"Model file not found: {MODEL_PICKLE}. Run train_model.py first.")

# 3. Load your trained model
with open(MODEL_PICKLE, "rb") as f:
    model_data = pickle.load(f)
    model = model_data['model'] if isinstance(model_data, dict) else model_data

# 4. Convert to Java with a specific Class Name
print("Converting model to Java... this may take a moment.")

# CRITICAL FIX: class_name="ASLClassifier" ensures the Java file matches its filename
java_code = m2cgen.export_to_java(model, class_name="ASLClassifier")

# 5. Save the output
with open(JAVA_OUTPUT, "w", encoding="utf-8") as f:
    f.write(java_code)

print(f"SUCCESS: Java model exported to {JAVA_OUTPUT}")