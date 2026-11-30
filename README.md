# PhotoRestore AI Studio ✨

An open-source, neural image restoration and photo development tool powered by **NAFNet** and **SwinIR**, designed for high-resolution photo recovery, deblurring, and noise reduction.

---

## Key Features

* **Real-Time "Amount" Blending (0% – 100%)**:  
  Never get stuck with "over-cooked" or plastic-looking skin/asphalt. The neural inference runs once, after which you can slide between 0% (Original) and 100% (AI) in real time with 0ms lag.
* **Dual AI Architecture**:
  * **NAFNet Motion Deblur**: Recovers camera shake, high-speed shutter softness, and restores fine textures (facial features, eyes, spokes, license/race plates).
  * **SwinIR Color Denoise**: Transformer-based noise reduction for grain removal and smooth tonal transitions.
* **Seamless 2D Overlap Tiling**:
  * Handles full 10MP – 60MP+ images without CUDA Out-Of-Memory errors.
  * Uses cosine-tapered weight blending so there are never visible tile seams.
* **Network Hostable**:
  * Run on your desktop GPU (e.g. RTX 3090) and edit photos from your laptop, iPad, or phone across your home Wi-Fi or securely over **Tailscale**.
* **100% Crop Inspector**:
  * Compare 1:1 pixel crops side-by-side to judge texture and sharpness before exporting.
* **Batch Processing Tab**:
  * Point to any folder and batch-process an entire photoshoot automatically.

---

## Quick Start (Windows)

1. Double-click `run.bat`
2. Open your browser to `http://localhost:8501`

---

## Hosting on Your RTX 3090 Desktop (Remote Access)

1. Run `run.bat` on your RTX 3090 machine.
2. From your laptop (or phone):
   * Over Home Wi-Fi: Navigate to `http://<desktop-local-ip>:8501`
   * Over Tailscale: Navigate to `http://<desktop-tailscale-name-or-ip>:8501`
3. Enjoy RTX 3090 inference speeds on any remote device!

---

## Installation from Scratch (for RTX 3090 or new PCs)

```bash
# 1. Clone repository
git clone <your-repo-url>
cd Denoisetool

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate

# 3. Install PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 4. Install requirements
pip install -r requirements.txt

# 5. Launch
streamlit run app.py
```
