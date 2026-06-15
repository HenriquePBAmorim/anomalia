import zipfile
import json
import os
import shutil

model_path = "../models/autoencoder.keras"
temp_dir = "temp_keras_unzip"

# Unzip
os.makedirs(temp_dir, exist_ok=True)
with zipfile.ZipFile(model_path, 'r') as zip_ref:
    zip_ref.extractall(temp_dir)

# Read config.json
config_path = os.path.join(temp_dir, "config.json")
with open(config_path, "r") as f:
    config = json.load(f)

# The config has a complex structure, let's walk through it and remove quantization_config
def remove_quantization(obj):
    if isinstance(obj, dict):
        if "quantization_config" in obj:
            del obj["quantization_config"]
        for k, v in obj.items():
            remove_quantization(v)
    elif isinstance(obj, list):
        for item in obj:
            remove_quantization(item)

remove_quantization(config)

# Write it back
with open(config_path, "w") as f:
    json.dump(config, f)

# Re-zip
fixed_model_path = "../models/autoencoder_fixed.keras"
with zipfile.ZipFile(fixed_model_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for root, dirs, files in os.walk(temp_dir):
        for file in files:
            file_path = os.path.join(root, file)
            arcname = os.path.relpath(file_path, temp_dir)
            zipf.write(file_path, arcname)

print("Fixed model saved to", fixed_model_path)
