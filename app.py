import os
import sys
import time
import io
import streamlit as st
import numpy as np
from PIL import Image

# Ensure project root is on path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import importlib
import core.engine
importlib.reload(core.engine)

from core.engine import (
    MODEL_REGISTRY,
    get_device_info,
    get_optimal_tile_size,
    restore_image,
    blend_images
)

MODELS_DIR = os.path.join(BASE_DIR, "models")
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")
os.makedirs(EXPORTS_DIR, exist_ok=True)

# Page configuration
st.set_page_config(
    page_title="PureGrain IR — Pure Grain Image Restoration",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .stApp {
        background-color: #0e1117;
        color: #e6edf3;
    }
    .metric-card {
        background-color: #161b22;
        padding: 14px 18px;
        border-radius: 8px;
        border: 1px solid #30363d;
        margin-bottom: 12px;
    }
    .pipeline-card {
        background-color: #1f242c;
        padding: 12px 16px;
        border-radius: 8px;
        border-left: 4px solid #58a6ff;
        margin-bottom: 14px;
    }
    .stButton>button {
        background-color: #238636;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 8px 16px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #2ea043;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Detect Hardware
device, gpu_name, vram_gb = get_device_info()

# Initialize Session State
if "pipeline_history" not in st.session_state:
    st.session_state.pipeline_history = []
if "stacked_base_img" not in st.session_state:
    st.session_state.stacked_base_img = None
if "stacked_base_name" not in st.session_state:
    st.session_state.stacked_base_name = None
if "ai_result" not in st.session_state:
    st.session_state.ai_result = None
if "orig_np" not in st.session_state:
    st.session_state.orig_np = None
if "last_processed_file" not in st.session_state:
    st.session_state.last_processed_file = None
if "active_model_name" not in st.session_state:
    st.session_state.active_model_name = None
if "last_model_key" not in st.session_state:
    st.session_state.last_model_key = "swinir_denoise_15"
if "crop_box_used" not in st.session_state:
    st.session_state.crop_box_used = None

# Sidebar (Hardware + Quick Settings)
with st.sidebar:
    st.title("✨ PureGrain IR")
    st.caption("Pure Grain Image Restoration & Deblurring")
    
    # Hardware Status Widget
    st.markdown(f"""
    <div class="metric-card">
        <b>Hardware Accelerator</b><br/>
        <span style="color:#58a6ff;">{'⚡ ' + gpu_name if device == 'cuda' else '💻 CPU Mode'}</span><br/>
        <small style="color:#8b949e;">VRAM: {vram_gb} GB • FP16 Tensor Cores Active</small>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    **💡 Quick Speed Guide**:
    - **FP16 Autocast**: Speeds up tiles by ~35% on RTX cards.
    - **⚡ Fast ROI Preview**: Tests 1024×1024 crops in **~12s** instead of rendering the whole 10 MP photo!
    - **Slider Blending**: Runs in **<5ms** in NumPy. 50% vs 100% doesn't change model computation time, only the final mix.
    """)

    with st.expander("⚙️ Advanced Inference Settings"):
        use_auto = st.checkbox("Auto-tune Tile Size for GPU", value=True)
        if not use_auto:
            tile_size_custom = st.slider("Tile Size", 256, 2048, 512, step=128)
            tile_overlap_custom = st.slider("Tile Overlap", 32, 256, 64, step=16)
        else:
            tile_size_custom = None
            tile_overlap_custom = None

    st.subheader("Export Preferences")
    export_format = st.radio("Format:", ["JPEG", "PNG"], horizontal=True)
    jpeg_quality = 98
    if export_format == "JPEG":
        jpeg_quality = st.slider("JPEG Quality", 80, 100, 98)

# Tabs
tab_single, tab_batch = st.tabs(["🖼️ Interactive Studio & Pipeline", "📁 Batch Processing"])

# Tab 1: Single Photo Interactive Studio
with tab_single:
    # 1. Source Image Selection
    st.subheader("1️⃣ Source Photo")
    col_input, col_meta = st.columns([2, 1])
    
    with col_input:
        uploaded_file = st.file_uploader("Upload Image:", type=["jpg", "jpeg", "png", "webp", "tiff"])
        quick_path = st.text_input("Or enter local file path:", value=r"C:\Users\walma\Desktop\CustomEdit.jpg")

    raw_input_img = None
    source_filename = "photo.jpg"

    if uploaded_file is not None:
        raw_input_img = Image.open(uploaded_file).convert("RGB")
        source_filename = uploaded_file.name
    elif quick_path and os.path.exists(quick_path):
        raw_input_img = Image.open(quick_path).convert("RGB")
        source_filename = os.path.basename(quick_path)

    if raw_input_img is not None:
        # Check if pipeline was reset or newly loaded
        if st.session_state.stacked_base_img is None or st.session_state.stacked_base_name != source_filename:
            st.session_state.stacked_base_img = raw_input_img
            st.session_state.stacked_base_name = source_filename
            st.session_state.pipeline_history = [f"Original: {source_filename}"]

        working_img = st.session_state.stacked_base_img
        W, H = working_img.size

        with col_meta:
            history_str = " ➔ ".join(st.session_state.pipeline_history)
            st.markdown(f"""
            <div class="metric-card">
                <b>Photo Metadata</b><br/>
                Resolution: <b>{W} × {H}</b> ({W*H/1e6:.1f} MP)<br/>
                File: <code>{source_filename}</code><br/>
                <small style="color:#58a6ff;">{history_str}</small>
            </div>
            """, unsafe_allow_html=True)

        # 2. Main Page Model Selection
        st.subheader("2️⃣ Choose AI Model & Scope")
        col_model, col_scope = st.columns([1.3, 1])

        with col_model:
            task_category = st.radio(
                "Restoration Task:",
                ["🟢 Color Denoise (SwinIR)", "🔵 Motion Deblur (NAFNet)", "🟠 JPEG De-Artifact (SwinIR-CAR)"],
                index=0 if "denoise" in st.session_state.last_model_key else (1 if "deblur" in st.session_state.last_model_key else 2),
                help="SwinIR smooths grain and sensor noise. NAFNet fixes optical/motion blur. SwinIR-CAR rescues compressed JPEG/social media photos."
            )

            if "Color Denoise" in task_category:
                denoise_strength = st.selectbox(
                    "Denoise Intensity Profile:",
                    ["🟢 Mild (σ=15) — Daytime / Subtle Grain (ISO 100–800)",
                     "🟡 Medium (σ=25) — Moderate Noise / Indoor (ISO 1600–3200)",
                     "🔴 Heavy (σ=50) — Severe Grain / Night Shots (ISO 6400+)"],
                    index=0 if st.session_state.last_model_key.endswith("15") else (1 if st.session_state.last_model_key.endswith("25") else (2 if st.session_state.last_model_key.endswith("50") else 0))
                )
                if "Mild" in denoise_strength:
                    selected_model_key = "swinir_denoise_15"
                elif "Medium" in denoise_strength:
                    selected_model_key = "swinir_denoise_25"
                else:
                    selected_model_key = "swinir_denoise_50"

            elif "JPEG De-Artifact" in task_category:
                car_strength = st.selectbox(
                    "Compression Rescue Level:",
                    ["Standard (Quality 40) — Instagram, Facebook & Web Photos",
                     "Aggressive (Quality 10) — Heavy Blockiness & Video Frame Stills"],
                    index=0 if "jpeg40" in st.session_state.last_model_key else 1
                )
                if "Standard" in car_strength:
                    selected_model_key = "swinir_car_jpeg40"
                else:
                    selected_model_key = "swinir_car_jpeg10"

            else:
                selected_model_key = "nafnet_deblur"

            desc = MODEL_REGISTRY.get(selected_model_key, {}).get("description", "Neural restoration model.")
            st.caption(f"ℹ️ {desc}")

        with col_scope:
            scope_mode = st.radio(
                "Processing Scope:",
                ["⚡ Fast ROI Preview (1024×1024 ~12s)", "🖼️ Full Image (~2.5min)"],
                index=0,
                help="Fast Preview processes a 1024×1024 region in ~12 seconds so you can dial in sliders immediately."
            )

            focus_preset = "🎯 Center Frame"
            custom_x, custom_y = 50, 50
            if "Fast ROI Preview" in scope_mode:
                focus_preset = st.selectbox(
                    "Preview Region:",
                    ["🎯 Center Frame", "↖️ Top-Left", "↗️ Top-Right", "↙️ Bottom-Left", "↘️ Bottom-Right", "⚙️ Custom Position"]
                )
                if focus_preset == "⚙️ Custom Position":
                    cx_col, cy_col = st.columns(2)
                    with cx_col:
                        custom_x = st.slider("X Position (%)", 0, 100, 50)
                    with cy_col:
                        custom_y = st.slider("Y Position (%)", 0, 100, 50)

        # Calculate crop coordinates if in preview mode
        active_crop_box = None
        if "Fast ROI Preview" in scope_mode:
            crop_sz = 1024
            if focus_preset == "🎯 Center Frame":
                cx, cy = W // 2, H // 2
            elif focus_preset == "↖️ Top-Left":
                cx, cy = int(W * 0.25), int(H * 0.25)
            elif focus_preset == "↗️ Top-Right":
                cx, cy = int(W * 0.75), int(H * 0.25)
            elif focus_preset == "↙️ Bottom-Left":
                cx, cy = int(W * 0.25), int(H * 0.75)
            elif focus_preset == "↘️ Bottom-Right":
                cx, cy = int(W * 0.75), int(H * 0.75)
            else:
                cx, cy = int(W * (custom_x / 100.0)), int(H * (custom_y / 100.0))

            left = max(0, min(W - crop_sz, cx - crop_sz // 2))
            top = max(0, min(H - crop_sz, cy - crop_sz // 2))
            active_crop_box = (left, top, left + crop_sz, top + crop_sz)

        # Run Button
        run_btn = st.button("🚀 Run AI Restoration", type="primary", use_container_width=True)

        if run_btn:
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            
            def on_progress(current, total):
                progress_bar.progress(current / total)
                status_text.text(f"Processing tile {current} of {total} on {gpu_name} (FP16)...")

            target_img_to_run = working_img
            if active_crop_box is not None:
                target_img_to_run = working_img.crop(active_crop_box)

            meta = MODEL_REGISTRY[selected_model_key]
            def_tile, def_overlap = get_optimal_tile_size(meta["type"], vram_gb)
            use_tile = tile_size_custom or def_tile
            use_overlap = tile_overlap_custom or def_overlap

            t0 = time.time()
            status_text.text(f"Running {meta['name']}...")
            ai_out_np = restore_image(
                target_img_to_run,
                selected_model_key,
                MODELS_DIR,
                tile_size=use_tile,
                tile_overlap=use_overlap,
                progress_callback=on_progress
            )
            elapsed = time.time() - t0
            progress_bar.progress(1.0)
            status_text.success(f"Restoration finished in {elapsed:.2f} seconds!")

            st.session_state.ai_result = ai_out_np
            st.session_state.orig_np = np.array(target_img_to_run)
            st.session_state.last_processed_file = source_filename
            st.session_state.active_model_name = meta["name"]
            st.session_state.last_model_key = selected_model_key
            st.session_state.crop_box_used = active_crop_box

        # 3. Interactive Blending & Zoom Inspector
        if st.session_state.ai_result is not None:
            st.divider()
            active_name = st.session_state.get("active_model_name", "AI Model")
            is_preview_crop = st.session_state.crop_box_used is not None
            
            st.subheader(f"3️⃣ Real-Time Restoration Amount & Fullscreen 1:1 Inspector")
            
            # Restoration Amount Slider
            amount = st.slider(
                f"**Restoration Amount (%):**",
                min_value=0,
                max_value=100,
                value=70,
                step=1,
                help="0% = 100% Original | 100% = Full AI Restoration. 60%-75% is often ideal to preserve natural texture."
            )

            # Instantaneous NumPy blend calculation (<5 ms)
            blended_np = blend_images(st.session_state.orig_np, st.session_state.ai_result, amount)
            blended_img = Image.fromarray(blended_np)
            current_orig_img = Image.fromarray(st.session_state.orig_np)

            # View Mode Tabs: Fullscreen 1:1 Pixel Zoom vs Full Overview
            inspect_mode = st.radio(
                "Inspection Mode:",
                ["🔍 100% Pixel Zoom (1:1 Native Resolution)", "🖼️ Full Photo View (Side-by-Side)", "⚡ Instant Compare (A/B Blink Test)"],
                horizontal=True
            )

            if inspect_mode == "🔍 100% Pixel Zoom (1:1 Native Resolution)":
                st.caption("Inspecting true unscaled sensor pixels (1:1). Move the slider above to see noise/blur adjust live!")
                
                # Pan navigation if we have the full image
                if not is_preview_crop:
                    pan_c1, pan_c2, pan_c3 = st.columns([1, 1, 1])
                    with pan_c1:
                        zoom_box_size = st.selectbox("Zoom Window Size:", [600, 800, 1000, 1200], index=1)
                    with pan_c2:
                        pan_x_pct = st.slider("Pan Horizontal (X):", 0, 100, 50)
                    with pan_c3:
                        pan_y_pct = st.slider("Pan Vertical (Y):", 0, 100, 50)

                    # Compute crop window
                    img_w, img_h = current_orig_img.size
                    cx = int(img_w * (pan_x_pct / 100.0))
                    cy = int(img_h * (pan_y_pct / 100.0))
                    c_left = max(0, min(img_w - zoom_box_size, cx - zoom_box_size // 2))
                    c_top = max(0, min(img_h - zoom_box_size, cy - zoom_box_size // 2))
                    c_box = (c_left, c_top, c_left + zoom_box_size, c_top + zoom_box_size)

                    disp_orig = current_orig_img.crop(c_box)
                    disp_blended = blended_img.crop(c_box)
                else:
                    disp_orig = current_orig_img
                    disp_blended = blended_img

                col_z1, col_z2 = st.columns(2)
                with col_z1:
                    st.caption(f"📷 **Original (100% Pixel Crop)**")
                    st.image(disp_orig, use_container_width=True)
                with col_z2:
                    st.caption(f"✨ **Restored with {active_name} ({amount}% Blend)**")
                    st.image(disp_blended, use_container_width=True)

            elif inspect_mode == "🖼️ Full Photo View (Side-by-Side)":
                col_f1, col_f2 = st.columns(2)
                with col_f1:
                    st.caption(f"📷 Original ({'Preview Region' if is_preview_crop else 'Full Photo'})")
                    st.image(current_orig_img, use_container_width=True)
                with col_f2:
                    st.caption(f"✨ Restored ({amount}% Blend)")
                    st.image(blended_img, use_container_width=True)

            else:  # Instant Compare (A/B Blink Test)
                compare_toggle = st.toggle("Click / Toggle to inspect Restored (Off = Original, On = Restored)", value=True)
                if compare_toggle:
                    st.caption(f"✨ Restored ({amount}% Blend)")
                    st.image(blended_img, use_container_width=True)
                else:
                    st.caption("📷 Original Photo")
                    st.image(current_orig_img, use_container_width=True)

            # 4. Model Stacking / Pipeline Chaining
            st.divider()
            st.subheader("🥞 Pipeline Stacking (Chain Deblur + Denoise)")
            st.markdown("""
            Want to combine multiple models? For example, **De-Artifact compression first**, **Denoise the grain**, then **Deblur fine details**!
            """)
            
            col_stack1, col_stack2 = st.columns([1.5, 1])
            with col_stack1:
                if "denoise" in st.session_state.last_model_key:
                    next_suggested = "nafnet_deblur"
                    next_label = "NAFNet Deblur"
                elif "car" in st.session_state.last_model_key:
                    next_suggested = "swinir_denoise_15"
                    next_label = "SwinIR Denoise"
                else:
                    next_suggested = "swinir_denoise_15"
                    next_label = "SwinIR Denoise"
                
                if is_preview_crop:
                    st.info("⚠️ Note: You are currently previewing a 1024×1024 crop. Switch Scope to 'Full Image' and run once to stack the full image.")
                else:
                    if st.button(f"🥞 Use This Blended Result as Base for Step 2 ({next_label})", use_container_width=True):
                        st.session_state.stacked_base_img = blended_img
                        st.session_state.pipeline_history.append(f"{st.session_state.active_model_name} ({amount}%)")
                        st.session_state.last_model_key = next_suggested
                        st.session_state.ai_result = None
                        st.session_state.orig_np = None
                        st.session_state.crop_box_used = None
                        st.rerun()

            with col_stack2:
                if len(st.session_state.pipeline_history) > 1:
                    if st.button("↺ Reset Pipeline to Original Photo", use_container_width=True):
                        st.session_state.stacked_base_img = raw_input_img
                        st.session_state.pipeline_history = [f"Original: {source_filename}"]
                        st.session_state.ai_result = None
                        st.session_state.orig_np = None
                        st.session_state.crop_box_used = None
                        st.rerun()

            # 5. Exporting
            st.divider()
            st.subheader("💾 Export Photo")
            col_save1, col_save2 = st.columns(2)
            
            base_name, _ = os.path.splitext(source_filename)
            pipeline_tag = f"{st.session_state.last_model_key}_amt{amount}"
            if len(st.session_state.pipeline_history) > 1:
                pipeline_tag = f"stacked_pass{len(st.session_state.pipeline_history)}_amt{amount}"
            save_filename = f"{base_name}_{pipeline_tag}.{export_format.lower()}"
            save_path = os.path.join(os.path.expanduser("~"), "Desktop", save_filename)

            with col_save1:
                if st.button(f"💾 Save directly to Desktop ({save_filename})", use_container_width=True):
                    if export_format == "JPEG":
                        blended_img.save(save_path, "JPEG", quality=jpeg_quality)
                    else:
                        blended_img.save(save_path, "PNG")
                    st.success(f"Successfully saved to: {save_path}")

            with col_save2:
                buf = io.BytesIO()
                if export_format == "JPEG":
                    blended_img.save(buf, format="JPEG", quality=jpeg_quality)
                    mime = "image/jpeg"
                else:
                    blended_img.save(buf, format="PNG")
                    mime = "image/png"
                buf.seek(0)
                st.download_button(
                    label=f"⬇️ Download to Browser ({save_filename})",
                    data=buf,
                    file_name=save_filename,
                    mime=mime,
                    use_container_width=True
                )

# Tab 2: Batch Processing
with tab_batch:
    st.subheader("📁 Batch Photo Restoration")
    batch_input_dir = st.text_input("Input Folder Path:", value=r"C:\Users\walma\Desktop")
    batch_output_dir = st.text_input("Output Folder Path:", value=os.path.join(os.path.expanduser("~"), "Desktop", "Restored_Batch"))
    
    col_b_mod, col_b_amt = st.columns(2)
    with col_b_mod:
        b_model_key = st.selectbox("Batch Model:", list(MODEL_REGISTRY.keys()), format_func=lambda k: MODEL_REGISTRY[k]["name"])
    with col_b_amt:
        batch_amount = st.slider("Restoration Amount (%):", 0, 100, 70)
    
    if st.button("Start Batch Processing", type="primary"):
        if os.path.exists(batch_input_dir):
            os.makedirs(batch_output_dir, exist_ok=True)
            valid_exts = (".jpg", ".jpeg", ".png", ".webp")
            files = [f for f in os.listdir(batch_input_dir) if f.lower().endswith(valid_exts) and not f.startswith("CustomEdit_")]
            
            if not files:
                st.warning("No image files found in folder.")
            else:
                b_progress = st.progress(0.0)
                b_status = st.empty()
                for i, fname in enumerate(files):
                    b_status.text(f"Processing ({i+1}/{len(files)}): {fname}")
                    in_p = os.path.join(batch_input_dir, fname)
                    raw = Image.open(in_p).convert("RGB")
                    orig_arr = np.array(raw)
                    ai_arr = restore_image(raw, b_model_key, MODELS_DIR)
                    final_arr = blend_images(orig_arr, ai_arr, batch_amount)
                    final_img = Image.fromarray(final_arr)
                    
                    out_p = os.path.join(batch_output_dir, f"{os.path.splitext(fname)[0]}_{b_model_key}_amt{batch_amount}.jpg")
                    final_img.save(out_p, "JPEG", quality=jpeg_quality)
                    b_progress.progress((i + 1) / len(files))
                b_status.success(f"Batch completed! Saved {len(files)} photos to: {batch_output_dir}")
        else:
            st.error("Input folder does not exist.")
