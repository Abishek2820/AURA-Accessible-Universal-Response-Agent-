#!/bin/bash
# AURA Dataset Downloader
# Downloads only required datasets (smallest first)

set -e

DATA_DIR="$(dirname "$0")/../data"
mkdir -p "$DATA_DIR"/{asl_mnist,librispeech,knowledge_base}

echo "🎵 AURA Dataset Downloader"
echo "=========================="

# Check for kaggle
if ! command -v kaggle &> /dev/null; then
    echo "Installing kaggle CLI..."
    pip install kaggle
fi

# 1. ASL MNIST (Required, ~80MB)
echo ""
echo "⬇️  Downloading ASL MNIST..."
if [ ! -f "$DATA_DIR/asl_mnist/sign_mnist_train.csv" ]; then
    kaggle datasets download -d datamunge/sign-language-mnist -p /tmp
    unzip -q /tmp/sign-language-mnist.zip -d "$DATA_DIR/asl_mnist/"
    rm /tmp/sign-language-mnist.zip
    echo "✅ ASL MNIST ready"
else
    echo "✅ ASL MNIST already exists"
fi

# 2. LibriSpeech dev-clean (Required, ~300MB)
echo ""
echo "⬇️  Downloading LibriSpeech (dev-clean)..."
if [ ! -d "$DATA_DIR/librispeech/LibriSpeech/dev-clean" ]; then
    wget -q --show-progress https://www.openslr.org/resources/12/dev-clean.tar.gz -P /tmp
    tar -xzf /tmp/dev-clean.tar.gz -C "$DATA_DIR/librispeech/"
    rm /tmp/dev-clean.tar.gz
    echo "✅ LibriSpeech ready"
else
    echo "✅ LibriSpeech already exists"
fi

# 3. SQuAD (Required, ~50MB)
echo ""
echo "⬇️  Downloading SQuAD..."
if [ ! -f "$DATA_DIR/knowledge_base/train-v2.0.json" ]; then
    wget -q https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json -P "$DATA_DIR/knowledge_base/"
    echo "✅ SQuAD ready"
else
    echo "✅ SQuAD already exists"
fi

echo ""
echo "=========================="
echo "✅ Core datasets complete!"
echo ""
echo "Optional downloads (run manually):"
echo "  - ASL Alphabet:    kaggle datasets download -d grassknoted/asl-alphabet"
echo "  - COCO 2017:       wget http://images.cocodataset.org/zips/train2017.zip"
echo "  - MS-ASL:          git clone https://github.com/microsoft/MS-ASL.git"
echo ""
echo "Next step: make models"