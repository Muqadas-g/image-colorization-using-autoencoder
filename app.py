import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
import io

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
    st.info("Upload a grayscale image and let our Deep Learning model bring it to life with vibrant colors.")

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
        max-width: 1100px;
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
# 4. LOAD MODEL
# ==========================================
@st.cache_resource(show_spinner=False)
def load_model():
    base_path = Path(__file__).parent
    best_model = base_path / "best_colorization_model.keras"
    saved_model = base_path / "colorization_autoencoder.keras"

    if best_model.exists():
        model_path = best_model
    elif saved_model.exists():
        model_path = saved_model
    else:
        raise FileNotFoundError("⚠️ Trained model file not found.")

    return tf.keras.models.load_model(model_path)

# ==========================================
# 5. HEADER
# ==========================================
st.markdown("""
<div class="hero-container">
    <div class="hero-title">Chromify AI</div>
    <div class="hero-subtitle">Bring your black-and-white memories to life.</div>
    <p style="font-size: 14px; margin-top: 15px;">Powered by Deep Learning & Convolutional Autoencoders</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 6. INTRODUCTION
# ==========================================
st.markdown("### 📖 How it works")
st.markdown(f"""
<div class="modern-card">
    <p style="margin: 0;">
        This application uses a <b>Convolutional Autoencoder</b> to convert grayscale images into vibrant RGB images. 
        Simply upload a black-and-white photo, and our AI will predict the most likely colors for every pixel.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# 7. UPLOAD SECTION
# ==========================================
st.markdown("### 📤 Upload Image")
uploaded_file = st.file_uploader(
    "Drag and drop your grayscale image here",
    type=["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "jfif", "heic"],
    help="Supported formats: JPG, JPEG, PNG, WEBP, BMP, TIFF."
)

# ==========================================
# 8. PROCESSING
# ==========================================
if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        
        if image.mode in ("RGBA", "P"):
            background = Image.new("RGB", image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[3] if image.mode == "RGBA" else None)
            image = background

        grayscale_image = image.convert("L")
        original_size = grayscale_image.size
        
        resized_image = grayscale_image.resize((256, 256))
        image_array = np.array(resized_image, dtype=np.float32) / 255.0
        model_input = np.expand_dims(image_array, axis=(0, -1))

        st.success(f"✅ Image uploaded successfully! ({uploaded_file.name})")
        
        if st.button("✨ Generate Colorized Image", use_container_width=True):
            with st.spinner("🎨 AI is painting your image... Please wait."):
                model = load_model()
                prediction = model.predict(model_input, verbose=0)
                
                output_image = np.clip(prediction[0] * 255, 0, 255).astype(np.uint8)
                colorized_image = Image.fromarray(output_image).resize(original_size)

                # --- POST-PROCESSING (Enhancement) ---
                # Yahan hum image ko thoda sharp aur vibrant bana rahe hain
                # taake model ki blurriness thodi kam ho
                
                # 1. Sharpness barhao
                enhancer_sharpness = ImageEnhance.Sharpness(colorized_image)
                colorized_image = enhancer_sharpness.enhance(2.0) # 2.0 ka matlab double sharp
                
                # 2. Contrast barhao (rangon ko ubharne ke liye)
                enhancer_contrast = ImageEnhance.Contrast(colorized_image)
                colorized_image = enhancer_contrast.enhance(1.2)
                
                # 3. Saturation barhao (colors ko vibrant karne ke liye)
                enhancer_color = ImageEnhance.Color(colorized_image)
                colorized_image = enhancer_color.enhance(1.3)
                # -------------------------------------

            st.success("🎉 Your colorized image is ready!")

            st.markdown("### 🖼️ Results")
            col1, col2 = st.columns(2, gap="medium")

            with col1:
                st.markdown(f"<p style='text-align: center; font-weight: 600; color: {text_color};'>Original (Grayscale)</p>", unsafe_allow_html=True)
                st.image(grayscale_image, use_container_width=True)

            with col2:
                st.markdown(f"<p style='text-align: center; font-weight: 600; color: {text_color};'>AI Generated (Enhanced)</p>", unsafe_allow_html=True)
                st.image(colorized_image, use_container_width=True)

            st.write("") 
            buffer = io.BytesIO()
            colorized_image.save(buffer, format="PNG")
            
            st.download_button(
                label="⬇️ Download Colorized Image",
                data=buffer.getvalue(),
                file_name="chromify_colorized.png",
                mime="image/png",
                use_container_width=True
            )

    except Exception as error:
        st.error(f"❌ Unable to process image. Error: {error}")

# ==========================================
# 9. FOOTER
# ==========================================
st.divider()
st.markdown(f"""
<div style="text-align:center; padding:20px; color: {muted_text}; font-size: 14px;">
    <b>Chromify AI</b> &copy; 2024<br>
    Built with Python, TensorFlow and Streamlit
</div>
""", unsafe_allow_html=True)
