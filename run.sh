#!/usr/bin/env bash
set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

echo "============================================================"
echo "              PureGrain IR (Image Restoration)              "
echo "============================================================"
echo ""

if [ ! -d "venv" ]; then
    echo "[*] Creating virtual environment..."
    python3 -m venv venv
    source venv/bin/activate
    echo "[*] Installing PyTorch and dependencies..."
    pip install --upgrade pip
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 \
        || pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 \
        || pip install torch torchvision
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo ""
echo "============================================================"
echo " Starting PureGrain IR Studio..."
echo " Local URL:    http://localhost:8501"
echo " Network URL:  http://0.0.0.0:8501"
echo "============================================================"
echo ""

streamlit run app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --browser.serverAddress localhost \
    --browser.serverPort 8501 \
    --browser.gatherUsageStats false \
    --server.headless false
