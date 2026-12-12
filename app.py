import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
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
    st.title("🎨 Chromify AI")
    st.caption("AI Image Colorization System")
    st.divider()

    theme = st.radio(
        "Choose Appearance",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1
    )

    st.session_state.theme = theme


if theme == "Dark":
    bg = "#0F172A"
    card = "#1E293B"
    text = "#F8FAFC"
    muted = "#CBD5E1"
    accent = "#A78BFA"
else:
    bg = "#F8FAFC"
    card = "#FFFFFF"
    text = "#172033"
    muted = "#64748B"
    accent = "#7C3AED"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {bg};
    color: {text};
}}

.block-container {{
    max-width: 1150px;
    padding-top: 2rem;
}}

.hero {{
    background: {card};
    border: 1px solid {accent};
    border-radius: 20px;
    padding: 35px 20px;
    text-align: center;
    margin-bottom: 30px;
}}

.hero h1 {{
    color: {accent};
    font-size: 42px;
    font-weight: 800;
}}

.hero p {{
    color: {muted};
    font-size: 17px;
}}

.info-card {{
    background: {card};
    padding: 22px;
    border-radius: 15px;
    border: 1px solid {accent};
    margin-bottom: 20px;
}}

h2, h3, p, label {{
    color: {text};
}}

.stButton button {{
    background-color: {accent};
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
    min-height: 45px;
}}

.stButton button:hover {{
    border: 1px solid {accent};
    color: {text};
}}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED AUTOENCODER MODEL
# ==========================================

@st.cache_resource
def load_model():

    base_path = Path(__file__).parent

    best_model = base_path / "best_colorization_model.keras"
    saved_model = base_path / "colorization_autoencoder.keras"

    if best_model.exists():
        model_path = best_model
    elif saved_model.exists():
        model_path = saved_model
    else:
        raise FileNotFoundError("Trained model file not found.")

    return tf.keras.models.load_model(model_path)


# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>🎨 Chromify AI</h1>

    <p><b>AI-Powered Image Colorization</b></p>

    <p>
    Bring black-and-white images to life with
    Deep Learning technology.
    </p>

    <p>Developed by Muqadas-g</p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# 6. PROJECT INTRODUCTION
# ==========================================

st.markdown("## Welcome to Chromify AI")

st.markdown("""
<div class="info-card">

This application uses a Convolutional Autoencoder
to convert grayscale images into colorful RGB images.

Upload a black-and-white image, generate its colorized
version, and download the result.

</div>
""", unsafe_allow_html=True)


# ==========================================
# 7. IMAGE UPLOAD SECTION
# ==========================================

st.markdown("## 📤 Upload Your Image")

uploaded_file = st.file_uploader(
    "Drop your grayscale image here or browse files",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG"
)


# ==========================================
# 8. IMAGE COLORIZATION
# ==========================================

if uploaded_file is not None:

    grayscale_image = Image.open(uploaded_file).convert("L")

    original_size = grayscale_image.size

    resized_image = grayscale_image.resize((256, 256))

    image_array = np.array(
        resized_image,
        dtype=np.float32
    ) / 255.0

    model_input = np.expand_dims(
        image_array,
        axis=(0, -1)
    )

    st.success("Image uploaded successfully!")

    if st.button(
        "✨ Generate Colorized Image",
        use_container_width=True
    ):

        try:

            with st.spinner("Chromify AI is processing your image..."):

                model = load_model()

                prediction = model.predict(
                    model_input,
                    verbose=0
                )

                output_image = np.clip(
                    prediction[0] * 255,
                    0,
                    255
                ).astype(np.uint8)

                colorized_image = Image.fromarray(output_image)

                colorized_image = colorized_image.resize(
                    original_size
                )

            st.success("Your colorized image is ready!")

            # Display Results

            st.markdown("## 🖼️ Colorization Results")

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### Original Image")

                st.image(
                    grayscale_image,
                    use_container_width=True
                )

            with col2:

                st.markdown("### AI Generated Image")

                st.image(
                    colorized_image,
                    use_container_width=True
                )

            # Download Result

            buffer = io.BytesIO()

            colorized_image.save(
                buffer,
                format="PNG"
            )

            st.download_button(
                label="⬇️ Download Colorized Image",
                data=buffer.getvalue(),
                file_name="chromify_colorized.png",
                mime="image/png",
                use_container_width=True
            )

        except Exception as error:

            st.error(f"Unable to process image: {error}")


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:15px;">

    <b>Chromify AI</b><br>
    AI-Powered Image Colorization Application<br>
    Built with Python, TensorFlow and Streamlit

    </div>
    """,
    unsafe_allow_html=True
)
