# 🎨 Chromify AI
### AI-Powered Black and White Image Colorization

Chromify AI is a Deep Learning-based image colorization application designed to convert black-and-white (grayscale) images into colorful RGB images using a Convolutional Autoencoder.

The application allows users to upload a grayscale image, generate its colorized version, preview the result, and download the generated image.

---

## 🎯 Project Purpose

The main purpose of this project is to bring black-and-white images to life by automatically adding colors through Artificial Intelligence and Deep Learning.

## ✨ Features

- Upload grayscale images.
- Generate colorful RGB images using a trained Autoencoder.
- Preview original and colorized images side by side.
- Download the generated colorized image.
- Professional Streamlit user interface.
- Light and Dark themes.

## 🧠 Model Architecture

This project uses a **Convolutional Autoencoder (CNN Autoencoder)**.

The architecture consists of:

- **Encoder:** Extracts important features from grayscale images.
- **Bottleneck:** Represents compressed image information.
- **Decoder:** Reconstructs the image and generates a three-channel RGB output.

### Workflow

Grayscale Image → Preprocessing → Encoder → Bottleneck → Decoder → Colorized RGB Image

## 📂 Dataset

The model was trained using the ImageNet 256×256 dataset.

- Dataset images: Approximately 539,826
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
| TensorFlow | Deep Learning framework |
| Keras | Autoencoder model development |
| OpenCV | Image preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Image visualization and graphs |
| Streamlit | Web application interface |
| ImageNet | Training dataset |

## 📊 Model Evaluation

The model was evaluated on 2,000 test images.

| Evaluation Metric | Result |
|---|---:|
| Test MAE | 0.0825 |
| Average PSNR | 19.2793 dB |
| Average SSIM | 0.5694 |

These results represent the performance of the current trained model. Generated colors may differ from the original colors of an image.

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
├── best_colorization_model.keras
├── colorization_autoencoder.keras
├── requirements.txt
└── README.md
```

## 👩‍💻 Developer

**Muqadas Imtiaz**

GitHub: [@Muqadas-g](https://github.com/Muqadas-g)

## 🎓 Project Category

Deep Learning | Computer Vision | Image Processing | Artificial Intelligence
