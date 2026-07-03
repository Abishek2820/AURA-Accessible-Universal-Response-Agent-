"""
Download all required models for AURA
Run once: python src/download_models.py
"""
import os
import urllib.request
import zipfile
import shutil

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

def download_file(url, dest, desc=""):
    """Download with progress."""
    if os.path.exists(dest):
        print(f"✅ {desc} already exists")
        return
    
    print(f"⬇️  Downloading {desc}...")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urllib.request.urlretrieve(url, dest)
    print(f"✅ {desc} downloaded")

def setup_piper_voices():
    """Download Piper TTS voices."""
    voices_dir = os.path.join(MODELS_DIR, "piper-voices")
    os.makedirs(voices_dir, exist_ok=True)
    
    # English voice
    base_url = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/"
    files = [
        "en_US-lessac-medium.onnx",
        "en_US-lessac-medium.onnx.json"
    ]
    
    for f in files:
        download_file(base_url + f, os.path.join(voices_dir, f), f"Piper voice: {f}")

def setup_whisper():
    """Whisper auto-downloads on first use."""
    print("ℹ️  Whisper models auto-download on first transcription")

def setup_ollama():
    """Instructions for Ollama."""
    print("""
    ⚠️  Ollama must be installed separately:
    
    Linux/Mac: curl -fsSL https://ollama.com/install.sh | sh
    Windows: Download from https://ollama.com/download
    
    Then run: ollama pull llama3.2
    """)

def main():
    print("🎵 AURA Model Setup")
    print("=" * 50)
    
    setup_piper_voices()
    setup_whisper()
    setup_ollama()
    
    print("\n✅ Setup complete! Run: streamlit run app.py")

if __name__ == "__main__":
    main()