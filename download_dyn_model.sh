#!/bin/bash
# Download official Libero10 Dynamics Model

URL="https://drive.google.com/drive/folders/1NPyj9grvmY1vJ9PMUOePleD4LQ5geJU_?usp=sharing"
OUTPUT_DIR="data/libero10/model_ckpt/dyn_model_downloaded"

echo "Downloading Dynamics Model to $OUTPUT_DIR..."
# Ensure gdown is installed
if ! command -v gdown &> /dev/null; then
    echo "gdown could not be found. Please install it with 'pip install gdown'"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Download using gdown
# The --folder flag is required for folder links
gdown --folder "$URL" -O "$OUTPUT_DIR"

echo "Download complete. Checking contents..."
ls -R "$OUTPUT_DIR"
