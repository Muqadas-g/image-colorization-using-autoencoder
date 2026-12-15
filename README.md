

```markdown
# 🎨 Chromify AI
### AI-Powered Black and White Image Colorization

Chromify AI is an advanced Deep Learning-based image colorization application designed to convert black-and-white (grayscale) images into colorful RGB images using a **U-Net style Convolutional Autoencoder** with **Skip Connections** and **VGG16 Perceptual Loss**.

The application allows users to upload single or multiple grayscale images, generate colorized versions, compare results with a before/after slider, adjust post-processing parameters, preview history, and download the generated images in PNG or JPG format.

---

## 🎯 Project Purpose

The main purpose of this project is to bring black-and-white images to life by automatically predicting and applying realistic colors through Artificial Intelligence and Deep Learning.

## ✨ Features

- Upload single or multiple grayscale images (supports JPG, JPEG, PNG, WEBP, BMP, TIFF).
- Generate colorful RGB images using a trained Advanced U-Net Autoencoder.
- Preview original and colorized images side by side.
- **Before & After Comparison Slider** to compare grayscale and colorized outputs interactively.
- **Batch Image Colorization** for processing multiple images at once.
- **Post-Processing Enhancement Controls** (Sharpness, Contrast, Color Saturation).
- **Processing Time Display** for each colorized image.
- **Image History** to track previously processed images in the current session.
- Download the generated colorized image in **PNG and JPG** formats.
- Professional Streamlit user interface with **Light and Dark themes**.
- Reset / Clear uploads option.

## 🧠 Model Architecture

This project uses an **Advanced U-Net style Convolutional Autoencoder**.

The architecture consists of:

- **Encoder:** Extracts important spatial features from grayscale images using Convolutional layers.
- **Bottleneck:** Represents compressed image information in latent space.
- **Skip Connections:** Preserve important details (edges, textures) from encoder to decoder.
- **Decoder:** Reconstructs the image and generates a three-channel RGB output using Transposed Convolutional layers.

### Workflow

Grayscale Image → Preprocessing → Encoder → Bottleneck → Decoder (with Skip Connections) → Colorized RGB Image

### Loss Function

The model was trained using a **Combined Advanced Loss**:

- **MAE (Mean Absolute Error):** Pixel-level accuracy.
- **SSIM (Structural Similarity Index):** Structural and perceptual similarity.
- **VGG16 Perceptual Loss:** Compares high-level visual features extracted from a pretrained VGG16 network.

## 📂 Dataset

The model was trained using the **ImageNet 256×256** dataset.

- Dataset images: Approximately 540,000
- Image resolution: 256 × 256
- Image format: RGB
- Dataset split:
  - Training: 80%
  - Validation: 10%
  - Testing: 10%

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep Learning framework and model development |
| OpenCV | Image preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Image visualization and graphs |
| Pillow (PIL) | Image handling and post-processing |
| Streamlit | Web application interface |
| VGG16 | Feature extractor for Perceptual Loss |
| ImageNet | Training dataset |

## 📊 Model Evaluation

The model was evaluated on the test set using multiple metrics.

| Evaluation Metric | Baseline Autoencoder | Improved U-Net Autoencoder | Advanced VGG16 Model |
|---|---:|---:|---:|
| Test MAE | 0.0825 | 0.0571 | **0.0560** |
| Average PSNR | 19.2793 dB | 23.2689 dB | **23.3440 dB** |
| Average SSIM | 0.5694 | 0.9309 | **0.9326** |

### Model Performance Summary

- **MAE:** Improved from 0.0825 to 0.0560.
- **PSNR:** Improved from 19.28 dB to 23.34 dB.
- **SSIM:** Improved from 0.5694 to 0.9326 (significant structural improvement).

**Note:** Generated colors are model predictions based on learned features. They may differ from the original colors of an image. Achieving photo-realistic colorization requires GAN-based architectures (e.g., Pix2Pix, DeOldify), which is beyond the scope of this Autoencoder assignment.

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Muqadas-g/image-colorization-using-autoencoder.git
```

### 2. Open the project folder

```bash
cd image-colorization-using-autoencoder
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## 📁 Repository Structure

```text
image-colorization-using-autoencoder/
│
├── Image_Colorization_Using_Convolutional_Autoencoder.ipynb
├── app.py
├── final_colorization_model.keras   # Final Advanced VGG16 U-Net Model (11.31 MB)
├── requirements.txt
└── README.md
```

## 🧪 How to Use the Application

1. **Upload Image(s):** Drag and drop one or multiple grayscale images.
2. **Adjust Enhancements (Optional):** Use sliders to adjust Sharpness, Contrast, and Color Saturation.
3. **Generate:** Click "✨ Generate Colorized Image(s)".
4. **Compare:** View side-by-side results and use the Before & After slider.
5. **Download:** Download the colorized image in PNG or JPG format.
6. **History:** View the list of processed images and processing times.

## 👩‍💻 Developer

**Muqadas Imtiaz**

GitHub: [@Muqadas-g](https://github.com/Muqadas-g)

## 🎓 Project Category

Deep Learning | Computer Vision | Image Processing | Artificial Intelligence
```
