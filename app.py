import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
import io
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Chromify AI | Image Colorization",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. THEME SETTINGS
# ==========================================
if "theme" not in st.session_state:
    st.session_state.theme = "Light"
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.markdown("<h1 style='text-align: center; margin-bottom: 0;'>🎨 Chromify AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #6B7280; font-size: 14px;'>AI Image Colorization System</p>", unsafe_allow_html=True)
    st.divider()

    theme = st.radio(
        "Choose Appearance",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        horizontal=True
    )
    st.session_state.theme = theme
    
    st.divider()
    st.markdown("### ℹ️ About")
    st.info("Advanced U-Net Autoencoder with Skip Connections, trained on ImageNet 256x256 using MAE + SSIM + VGG16 Perceptual Loss. Note: Model predicts probable colors, not guaranteed realistic colors.")

if theme == "Dark":
    bg_color = "#0E1117"
    card_bg = "#1E232E"
    text_color = "#FAFAFA"
    muted_text = "#A0AABF"
    accent = "#8B5CF6"
    border_color = "#2D3748"
else:
    bg_color = "#F9FAFB"
    card_bg = "#FFFFFF"
    text_color = "#111827"
    muted_text = "#6B7280"
    accent = "#6D28D9"
    border_color = "#E5E7EB"

# ==========================================
# 3. CUSTOM CSS
# ==========================================
st.markdown(f"""
<style>
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header {{visibility: hidden;}}

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    .stApp {{
        background-color: {bg_color};
        color: {text_color};
    }}

    .block-container {{
        max-width: 1150px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }}

    h1, h2, h3 {{
        color: {text_color};
        font-weight: 700;
        letter-spacing: -0.02em;
    }}
    p, label {{
        color: {muted_text};
        font-size: 16px;
    }}

    .hero-container {{
        background: linear-gradient(135deg, {card_bg} 0%, {bg_color} 100%);
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 40px 30px;
        text-align: center;
        margin-bottom: 40px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }}
    .hero-title {{
        font-size: 48px;
        font-weight: 800;
        background: -webkit-linear-gradient({accent}, {text_color});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 10px;
    }}
    .hero-subtitle {{
        font-size: 18px;
        font-weight: 500;
        color: {muted_text};
        margin-bottom: 20px;
    }}

    .modern-card {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }}

    [data-testid="stFileUploader"] {{
        background-color: {card_bg} !important;
        border: 2px dashed {border_color} !important;
        border-radius: 12px;
        padding: 20px !important;
        transition: all 0.3s ease;
    }}
    [data-testid="stFileUploader"]:hover {{
        border-color: {accent} !important;
    }}
    [data-testid="stFileUploader"] div {{
        color: {text_color} !important;
    }}
    [data-testid="stFileUploader"] button {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 8px !important;
    }}
    [data-testid="stFileUploader"] button:hover {{
        border-color: {accent} !important;
        color: {accent} !important;
    }}

    .stButton > button {{
        background-color: {accent};
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        font-size: 16px;
        padding: 12px 24px;
        transition: all 0.3s ease;
        width: 100%;
    }}
    .stButton > button:hover {{
        background-color: {text_color};
        color: {card_bg};
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.3);
    }}

    .stDownloadButton > button {{
        background-color: transparent;
        color: {accent};
        border: 2px solid {accent};
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }}
    .stDownloadButton > button:hover {{
        background-color: {accent};
        color: white;
    }}

    [data-testid="stImage"] img {{
        border-radius: 8px;
        border: 1px solid {border_color};
        object-fit: cover;
    }}
</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. LOAD MODEL (Strictly final model)
# ==========================================
@st.cache_resource(show_spinner=False)
def load_model():
    base_path = Path(__file__).parent
    final_model = base_path / "final_colorization_model.keras"
    
    if not final_model.exists():
        raise FileNotFoundError("⚠️ 'final_colorization_model.keras' not found. Please place the trained model file in the project folder.")
    
    # compile=False important hai taake custom loss functions ki wajah se error na aaye
    return tf.keras.models.load_model(final_model, compile=False)

# ==========================================
# 5. HEADER
# ==========================================
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Chromify AI</div>
    <div class="hero-subtitle">Bring your black-and-white memories to life.</div>
    <p style="font-size: 14px; margin-top: 15px;">Advanced U-Net Autoencoder + Skip Connections + VGG16 Perceptual Loss</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. INTRODUCTION
# ==========================================
st.markdown("### 📖 How it works")
st.markdown(f"""
<div class="modern-card">
    <p style="margin: 0;">
        This application uses an advanced <b>U-Net style Convolutional Autoencoder</b> with <b>Skip Connections</b>, 
        trained on ImageNet 256x256 using a combined loss of <b>MAE + SSIM + VGG16 Perceptual Loss</b>. 
        Upload a grayscale image and our AI will predict probable colors for every pixel. 
        <i>Note: Colorization results are model predictions, not guaranteed to be perfectly realistic.</i>
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 7. UPLOAD SECTION (Multiple Images)
# ==========================================
st.markdown("### 📤 Upload Image(s)")
uploaded_files = st.file_uploader(
    "Drag and drop your grayscale images here",
    type=["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "jfif", "heic"],
    help="Supported formats: JPG, JPEG, PNG, WEBP, BMP, TIFF. You can upload multiple images.",
    accept_multiple_files=True
)

# Reset button
if st.button("🔄 Reset / Clear Uploads"):
    st.session_state.history = []
    st.rerun()

# ==========================================
# 8. PROCESSING
# ==========================================
if uploaded_files:
    # Enhancement controls
    st.markdown("### 🎚️ Post-Processing Adjustments (Optional)")
    col_e1, col_e2, col_e3 = st.columns(3)
    with col_e1:
        sharpness = st.slider("Sharpness", 0.5, 3.0, 1.5, 0.1)
    with col_e2:
        contrast = st.slider("Contrast", 0.5, 2.0, 1.1, 0.05)
    with col_e3:
        color_sat = st.slider("Color Saturation", 0.5, 2.0, 1.2, 0.05)

    if st.button("✨ Generate Colorized Image(s)", use_container_width=True):
        try:
            model = load_model()
            
            for uploaded_file in uploaded_files:
                start_time = time.time()
                
                image = Image.open(uploaded_file)
                
                # Transparent images ko white background pe le aao
                if image.mode in ("RGBA", "P"):
                    background = Image.new("RGB", image.size, (255, 255, 255))
                    background.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)
                    image = background

                grayscale_image = image.convert("L")
                original_size = grayscale_image.size
                
                resized_image = grayscale_image.resize((256, 256))
                image_array = np.array(resized_image, dtype=np.float32) / 255.0
                model_input = np.expand_dims(image_array, axis=(0, -1))

                with st.spinner(f"🎨 AI is painting {uploaded_file.name}..."):
                    prediction = model.predict(model_input, verbose=0)
                    
                    output_image = np.clip(prediction[0] * 255, 0, 255).astype(np.uint8)
                    colorized_image = Image.fromarray(output_image).resize(original_size)

                    # Enhancement
                    colorized_image = ImageEnhance.Sharpness(colorized_image).enhance(sharpness)
                    colorized_image = ImageEnhance.Contrast(colorized_image).enhance(contrast)
                    colorized_image = ImageEnhance.Color(colorized_image).enhance(color_sat)

                elapsed = time.time() - start_time
                
                # History save karo
                st.session_state.history.append({
                    "name": uploaded_file.name,
                    "time": elapsed,
                    "original_size": original_size,
                    "format": image.format if hasattr(image, 'format') else 'N/A'
                })

                st.success(f"✅ {uploaded_file.name} colorized in {elapsed:.2f} seconds!")

                st.markdown("### 🖼️ Results")
                
                # Side by side comparison
                col1, col2 = st.columns(2, gap="medium")

                with col1:
                    st.markdown(f"<p style='text-align: center; font-weight: 600; color: {text_color};'>Original (Grayscale)</p>", unsafe_allow_html=True)
                    st.image(grayscale_image, use_container_width=True)

                with col2:
                    st.markdown(f"<p style='text-align: center; font-weight: 600; color: {text_color};'>AI Generated (Colorized)</p>", unsafe_allow_html=True)
                    st.image(colorized_image, use_container_width=True)

                # Before & After Slider
                st.markdown("**🔄 Before & After Comparison**")
                blend_ratio = st.slider("Move slider to compare", 0.0, 1.0, 0.5, 0.01, key=f"blend_{uploaded_file.name}")
                
                blended = Image.blend(grayscale_image.convert("RGB"), colorized_image, blend_ratio)
                st.image(blended, use_container_width=True)

                # Download buttons
                st.write("")
                col_d1, col_d2 = st.columns(2)
                
                buffer_png = io.BytesIO()
                colorized_image.save(buffer_png, format="PNG")
                
                buffer_jpg = io.BytesIO()
                colorized_image.convert("RGB").save(buffer_jpg, format="JPEG", quality=95)
                
                with col_d1:
                    st.download_button(
                        label="⬇️ Download PNG",
                        data=buffer_png.getvalue(),
                        file_name=f"chromify_{uploaded_file.name.split('.')[0]}.png",
                        mime="image/png",
                        use_container_width=True
                    )
                with col_d2:
                    st.download_button(
                        label="⬇️ Download JPG",
                        data=buffer_jpg.getvalue(),
                        file_name=f"chromify_{uploaded_file.name.split('.')[0]}.jpg",
                        mime="image/jpeg",
                        use_container_width=True
                    )

                st.markdown("---")

        except FileNotFoundError as e:
            st.error(f"❌ {e}")
        except Exception as error:
            st.error(f"❌ Unable to process image. Error: {error}")

# ==========================================
# 9. IMAGE HISTORY
# ==========================================
if st.session_state.history:
    st.markdown("### 📜 Image History")
    st.markdown(f"""
    <div class="modern-card">
        <p style='margin: 0;'>Total images processed in this session: <b>{len(st.session_state.history)}</b></p>
    </div>
    """, unsafe_allow_html=True)
    
    for item in st.session_state.history:
        st.markdown(f"- **{item['name']}** | Size: {item['original_size']} | Time: {item['time']:.2f}s | Format: {item['format']}")

# ==========================================
# 10. FOOTER
# ==========================================
st.divider()
st.markdown(f"""
<div style="text-align:center; padding:20px; color: {muted_text}; font-size: 14px;">
    <b>Chromify AI</b> &copy; 2024<br>
    Built with Python, TensorFlow and Streamlit<br>
    <i>Model: Advanced U-Net Autoencoder (MAE + SSIM + VGG16 Perceptual Loss)</i>
</div>
""", unsafe_allow_html=True)
