#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status

# Define cache and model directories
CACHE_DIR="/cache/models"
MODELS_DIR="/models"

# Ensure necessary directories exist
mkdir -p /root/.cache/torch/hub/checkpoints

# Download function with caching
download() {
  local file_url="$1"
  local destination_path="$2"
  local cache_path="${CACHE_DIR}/${destination_path##*/}"

  mkdir -p "$(dirname "$cache_path")"
  mkdir -p "$(dirname "$destination_path")"

  if [ ! -e "$cache_path" ]; then
    echo "Downloading $file_url to cache..."
    wget -O "$cache_path" "$file_url"
  else
    echo "Using cached version of ${cache_path##*/}"
  fi

  cp "$cache_path" "$destination_path"
}

# ===============================
# Download Faster Whisper Model
# ===============================
faster_whisper_model_dir="${MODELS_DIR}/faster-whisper-large-v3"
mkdir -p "$faster_whisper_model_dir"
faster_whisper_rev=$(cd / && python3 -c "import model_pins; print(model_pins.PINS['Systran/faster-whisper-large-v3'])")

download "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/${faster_whisper_rev}/config.json"              "$faster_whisper_model_dir/config.json"
download "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/${faster_whisper_rev}/model.bin"              "$faster_whisper_model_dir/model.bin"
download "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/${faster_whisper_rev}/preprocessor_config.json" "$faster_whisper_model_dir/preprocessor_config.json"
download "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/${faster_whisper_rev}/tokenizer.json"          "$faster_whisper_model_dir/tokenizer.json"
download "https://huggingface.co/Systran/faster-whisper-large-v3/resolve/${faster_whisper_rev}/vocabulary.json"         "$faster_whisper_model_dir/vocabulary.json"

echo "Faster Whisper model downloaded."

# ===================================
# VAD and wav2vec2 are Docker-handled
# ===================================

# ===================================
# Python block: Hugging Face downloads using secret
# ===================================
cd / && python3 -c "
import os
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print('WARNING: python-dotenv not installed, skipping .env loading')

import model_pins

# Try to read HF token from BuildKit secret file.
hf_token = None
try:
    with open('/run/secrets/hf_token', 'r') as f:
        hf_token = f.read().strip()
except Exception as e:
    print('No secret file found, falling back to environment variable:', e)
    hf_token = os.environ.get('HF_TOKEN')

model_pins.download_all(hf_token)
"
echo "All models downloaded successfully."