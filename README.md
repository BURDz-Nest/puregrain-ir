# PureGrain IR ✨
**Pure Grain Image Restoration & Deblurring Studio**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![CUDA Accelerated](https://img.shields.io/badge/CUDA-FP16%20%2F%20BF16-green.svg)](https://developer.nvidia.com/cuda-zone)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**PureGrain IR** is an open-source, neural image restoration studio built for photographers and digital creators. Powered by modern deep-learning architectures (**SwinIR** Transformer and **NAFNet** CNN), PureGrain IR removes sensor noise, grain, and high-frequency digital artifacts while restoring shutter blur and edge crispness.

---

## ⚡ 1-Click Auto Launch

### Windows:
Simply clone or download this repository and double-click **`run.bat`**:
```cmd
git clone https://github.com/BURDz-Nest/puregrain-ir.git
cd puregrain-ir
run.bat
```
> **Note**: `run.bat` automatically configures the Python virtual environment, installs PyTorch with CUDA acceleration, downloads required dependencies, opens your default web browser, and launches the studio at `http://localhost:8501`.

### Linux / macOS:
```bash
git clone https://github.com/BURDz-Nest/puregrain-ir.git
cd puregrain-ir
chmod +x run.sh
./run.sh
```

---

## 🚀 Key Features

* **🎚️ Real-Time "Amount" Blending (0% – 100%)**:  
  Never get stuck with "over-cooked", plastic, or clay-like textures. The AI model runs once to produce the restored tensor, after which you can adjust the blend slider in real-time ($<5\text{ ms}$ latency) between $0\%$ (Original) and $100\%$ (Full AI). Recommended range: $60\% - 75\%$ for natural skin and texture retention.

* **🥞 Sequential Pipeline Stacking (Chain Deblur + Denoise)**:  
  Chain multiple restoration passes together in a non-destructive pipeline:
  $$\text{Original Photo} \longrightarrow \text{SwinIR Denoise (70\%)} \longrightarrow \text{NAFNet Deblur (40\%)}$$
  One-click **"🥞 Use This Blended Result as Base for Step 2"** lets you eliminate sensor grain first, then sharpen fine outlines (eyes, hair, helmet, spokes) right on top.

* **🔍 100% Pixel Zoom & 1:1 Inspector**:  
  Inspect native, uncompressed sensor pixels before and after restoration. Includes interactive X/Y pan controls and an **A/B Blink Test** toggle to see exact pixel recovery without web browser downsampling blur.

* **⚡ Fast ROI Preview Mode (~12s)**:  
  Don't wait for massive 10MP–60MP photos just to test slider values. Select **Fast Preview (1024×1024)** with universal quadrant/custom presets to preview fine details in seconds before rendering the full photo.

* **🧱 Seamless 2D Overlap Tiling**:  
  Process images of any resolution (10MP to 100MP+) on standard GPUs without CUDA Out-Of-Memory (OOM) errors. Cosine-tapered weight blending ensures zero visible tile boundary seams.

* **📁 Batch Processing Tab**:  
  Point to any directory to automatically denoise or deblur an entire photoshoot with your preferred blend strength.

---

## 🧠 AI Model Architectures

1. **SwinIR Color Denoise** (Multi-Level Noise Profiles):
   * Image Restoration Transformer with shifted window self-attention ($128\times128$, window size 8).
   * **🟢 Mild ($\sigma=15$)**: Best for daytime photos, subtle grain, and fine textures (ISO 100–800).
   * **🟡 Medium ($\sigma=25$)**: Best for shaded areas, indoor lighting, and moderate sensor grain (ISO 1600–3200).
   * **🔴 Heavy ($\sigma=50$)**: Maximum noise removal for high-ISO night shots, dark shadows, and severe sensor blotches (ISO 6400+).

2. **SwinIR JPEG De-Artifact (SwinIR-CAR)**:
   * Compression Artifact Reduction Transformer ($126\times126$, window size 7).
   * **Standard (Quality 40)**: Cleans up compressed web photos from Instagram, Facebook, and messaging apps without blurring details.
   * **Aggressive (Quality 10)**: Rescues heavily compressed video frame stills and eliminates $8\times8$ DCT blocking artifacts.

3. **NAFNet Motion Deblur** (`NAFNet-GoPro-width64`):
   * Nonlinear Activation Free Network.
   * Recovers motion blur from camera shake or fast-moving action subjects, sharpening fine edges, eyes, hair, and outlines.

*(All model weights are downloaded automatically on first run and cached in the `models/` directory).*

---

## 🌐 Remote GPU Hosting (e.g. RTX 3090 / Headless Server)

You can run PureGrain IR on a powerful desktop or server with an RTX 3090/4090 and edit photos from a laptop, iPad, or phone across your home network:

1. Launch `run.bat` or `./run.sh` on the host PC.
2. The server binds to `0.0.0.0:8501`.
3. Open your browser on any device on your local network:
   * **Local Network**: `http://<desktop-local-ip>:8501`
   * **Tailscale / VPN**: `http://<desktop-tailscale-ip>:8501`

---

## 🛠️ Manual Installation (Optional)

If you prefer managing your own Python environment manually:

```bash
# 1. Clone repository
git clone https://github.com/BURDz-Nest/puregrain-ir.git
cd puregrain-ir

# 2. Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install dependencies
pip install -r requirements.txt

# 5. Launch
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

---

## 📄 License

MIT License. Free for personal and commercial use.
