$PROJECT_DIR = "C:\Users\abi20\Downloads\AURA"
Set-Location $PROJECT_DIR

Write-Host "AURA Minimal Setup (No Big Datasets)" -ForegroundColor Cyan

# Activate venv
& "$PROJECT_DIR\venv\Scripts\Activate.ps1"

# Only download ASL MNIST (80MB)
$aslMnistCsv = "$PROJECT_DIR\data\asl_mnist\sign_mnist_train.csv"
if (-not (Test-Path $aslMnistCsv)) {
    Write-Host "Downloading ASL MNIST (~80MB)..." -ForegroundColor Cyan
    
    # Try Kaggle
    kaggle datasets download -d datamunge/sign-language-mnist --force
    
    $zipFile = "$PROJECT_DIR\sign-language-mnist.zip"
    if (Test-Path $zipFile) {
        Expand-Archive -Path $zipFile -DestinationPath "$PROJECT_DIR\data\asl_mnist" -Force
        Remove-Item $zipFile
        Write-Host "✅ ASL MNIST ready" -ForegroundColor Green
    } else {
        Write-Host "❌ Download failed. Get manually from:" -ForegroundColor Red
        Write-Host "https://www.kaggle.com/datasets/datamunge/sign-language-mnist" -ForegroundColor White
    }
} else {
    Write-Host "✅ ASL MNIST already exists" -ForegroundColor Green
}

# Skip ASL Alphabet (too big)
Write-Host "⏩ Skipping ASL Alphabet (1.2GB - optional)" -ForegroundColor Yellow

# Skip LibriSpeech (optional for now)
Write-Host "⏩ Skipping LibriSpeech (optional)" -ForegroundColor Yellow

# Download small stuff
# SQuAD
if (-not (Test-Path "$PROJECT_DIR\data\knowledge_base\train-v2.0.json")) {
    New-Item -ItemType Directory -Path "$PROJECT_DIR\data\knowledge_base" -Force | Out-Null
    Invoke-WebRequest -Uri "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json" -OutFile "$PROJECT_DIR\data\knowledge_base\train-v2.0.json"
}

# Piper voices
$piperDir = "$PROJECT_DIR\models\piper-voices"
New-Item -ItemType Directory -Path $piperDir -Force | Out-Null
if (-not (Test-Path "$piperDir\en_US-lessac-medium.onnx")) {
    Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx" -OutFile "$piperDir\en_US-lessac-medium.onnx"
    Invoke-WebRequest -Uri "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" -OutFile "$piperDir\en_US-lessac-medium.onnx.json"
}

# Haar cascade
if (-not (Test-Path "$PROJECT_DIR\models\haarcascade_frontalface_default.xml")) {
    Invoke-WebRequest -Uri "https://github.com/opencv/opencv/raw/4.x/data/haarcascades/haarcascade_frontalface_default.xml" -OutFile "$PROJECT_DIR\models\haarcascade_frontalface_default.xml"
}

Write-Host "`n✅ Minimal setup complete!" -ForegroundColor Green
Write-Host "Run: streamlit run app.py" -ForegroundColor Cyan