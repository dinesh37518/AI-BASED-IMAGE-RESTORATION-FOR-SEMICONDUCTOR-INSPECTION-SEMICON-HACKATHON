# 🚀 AI-Based Semiconductor Inspection Image Restoration

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge&logo=pytorch"/>
  <img src="https://img.shields.io/badge/Google%20Colab-GPU-orange?style=for-the-badge&logo=googlecolab"/>
  <img src="https://img.shields.io/badge/Status-Working-success?style=for-the-badge"/>
</p>

<p align="center">
  <b>Deep Learning based restoration of noisy semiconductor inspection images using U-Net and PyTorch</b>
</p>

---

## 📌 Overview

Semiconductor inspection images often contain **noise, blur, low contrast, and acquisition artifacts** that make automated defect analysis difficult.

This project implements a **U-Net based restoration pipeline** that enhances grayscale semiconductor inspection images by removing noise while preserving critical structural details.

---

## 🖼️ Workflow

```text
┌──────────────────┐
│  Noisy Image     │
└─────────┬────────┘
          ↓
┌──────────────────┐
│  Preprocessing   │
│ • Normalize      │
│ • Resize 128×128 │
│ • Tensor Convert │
└─────────┬────────┘
          ↓
┌──────────────────┐
│ U-Net Restoration│
│ • Encoder        │
│ • Bottleneck     │
│ • Decoder        │
└─────────┬────────┘
          ↓
┌──────────────────┐
│ Post-processing  │
│ • Clipping       │
│ • Contrast Boost │
│ • Visualization  │
└─────────┬────────┘
          ↓
┌──────────────────┐
│ Restored Output  │
└──────────────────┘
```

---

## ✨ Features

* 🔍 **Automatic Noise Reduction**
* 🧠 **U-Net Deep Learning Architecture**
* ⚡ **Fast GPU Inference in Google Colab**
* 🖤 **Single-channel Grayscale Support**
* 🏭 **Suitable for Semiconductor Inspection**
* 📊 **Easy Visualization & Export**

---

## 🧰 Technology Stack

| Technology      | Usage                    |
| --------------- | ------------------------ |
| 🐍 Python       | Core programming         |
| 🔥 PyTorch      | Deep learning framework  |
| 📦 NumPy        | Numerical processing     |
| 📈 Matplotlib   | Visualization            |
| ☁️ Google Colab | GPU training & inference |

---

## 📂 Project Structure

```text
RESTORE AI/
├── checkpoints/        # Trained model weights
├── data/               # Dataset
├── losses/             # Loss functions
├── models/             # U-Net architecture
├── notebooks/          # Colab notebooks
├── results/            # Restored outputs
├── train.py            # Training script
├── eval.py             # Evaluation script
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/anguabishek17/AI-BASED-IMAGE-RESTORATION-FOR-SEMICONDUCTOR-INSPECTION-SEMICON-HACKATHON.git
cd RESTORE-AI

pip install -r requirements.txt
```

---

## 🚀 Usage

### ▶️ Train

```bash
python train.py
```

### 🧪 Evaluate

```bash
python eval.py
```

### 🔎 Test a `.npy` Image

```python
import numpy as np
img = np.load("sample.npy")
```

---

## 📊 Example Results

### Noisy → Restored

<img width="452" height="623" alt="image" src="https://github.com/user-attachments/assets/bd5780ec-ff95-4606-a642-a4630c49694d" />


### Restoration Comparison

<p align="center">
  <img src="results/restoration_comparison.png" width="700"/>
</p>

> 📌 Replace the images above with the screenshots generated from your Colab outputs.

<img width="1026" height="502" alt="image" src="https://github.com/user-attachments/assets/b4fc120f-e472-400d-b1f5-385530123cd4" />


## 📈 Performance Highlights

| Metric               | Result                        |
| -------------------- | ----------------------------- |
| Noise Reduction      | **60–70%**                    |
| Inference Resolution | **128×128**                   |
| Runtime              | **Real-time on Colab T4 GPU** |
| Output Format        | **PNG / NumPy**               |

---

## 🏭 Industrial Applications

* 🏭 Semiconductor fabrication plants
* 🔬 IC manufacturing analysis
* 📷 Automated optical inspection (AOI)
* 📊 Quality monitoring systems
* ⚠️ Defect detection pipelines

---

## 🎯 Impact

✔️ Improved image quality for inspection

✔️ Reduced manual verification effort

✔️ Better defect visibility

✔️ More reliable automated inspection

✔️ Faster quality analysis workflows

---

## 🔮 Future Improvements

* ESRGAN based super-resolution
* Transformer restoration networks
* Higher resolution support (256×256 / 512×512)
* ONNX / TensorRT deployment
* Integrated defect classification module

---

## 👨‍💻 Author

<p align="center">
  <b>Angu Abishek M</b><br/>
  Electronics and Communication Engineering<br/>
  V.S.B Engineering College, Karur
</p>



---

## 📜 License

This project is developed for **educational, research, and hackathon purposes**. Feel free to use and modify it for learning and experimentation.

---

<p align="center">
  ⭐ If you found this project useful, consider giving it a <b>star</b> on GitHub!
</p>
