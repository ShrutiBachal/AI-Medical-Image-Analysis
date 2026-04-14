# 🧠 AI-Powered Medical Image Analysis System

---

## 📌 Overview

This project presents an **AI-powered medical image analysis system** that uses deep learning to detect diseases from medical images such as chest X-rays. The system leverages **transfer learning (MobileNetV2)** to classify images and uses **Grad-CAM** for explainability, highlighting regions responsible for predictions.

The goal is to simulate a **real-world AI-assisted diagnostic system** used in hospitals and radiology centers.

---

## ❗ Problem Statement

Medical image diagnosis is:

* Time-consuming
* Prone to human error
* Dependent on expert availability

This project aims to:

* Automate disease detection
* Assist doctors in faster diagnosis
* Provide explainable AI outputs

---

## 🏥 Industry Relevance

This system reflects real-world applications in:

* Hospitals (AI-assisted radiology)
* Diagnostic labs (automated reporting)
* Health-tech companies (AI healthcare solutions)

### 💡 Key Benefits:

* Faster diagnosis
* Reduced workload
* Improved accuracy
* Decision support for doctors

---

## ⚙️ Tech Stack

* **Programming Language:** Python

* **Libraries:**

  * NumPy
  * OpenCV
  * Matplotlib
  * TensorFlow / Keras
  * Scikit-learn

* **Model:**

  * MobileNetV2 (Transfer Learning)

* **Concepts Used:**

  * Computer Vision
  * Deep Learning (CNN)
  * Transfer Learning
  * Explainable AI (Grad-CAM)

---

## 📂 Dataset

* **Type:** Chest X-ray Images

* **Classes:**

  * Normal
  * Pneumonia

* **Source:** Public datasets (e.g., Kaggle)

📌 Dataset simulates real patient scans used in hospitals.

---

## 🏗️ Architecture

```
![Architecture](images/architecture.png)
```

---

## ⚙️ Installation

### 1. Clone Repository

```bash
git clone https://github.com/ShrutiBachal/AI-Medical-Image-Analysis.git
cd AI-Medical-Image-Analysis
```

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### 1. Train Model

```bash
python main.py
```

### 2. Predict on Image

Modify image path in `main.py`:

```python
image_path = "data/sample/test1.jpg"
```

Run again:

```bash
python main.py
```

---

## 📊 Results

### ✅ Model Performance

* Accuracy: ~85–92%
* Good generalization on test data

### 📈 Outputs Generated:

* Accuracy Graph
* Confusion Matrix
* Prediction Output
* Grad-CAM Heatmap

---

## 📸 Screenshots

### 🔹 Dataset Samples

![Dataset Samples](images/dataset_samples.png)

### 🔹 Training Graph

![Training Graph](outputs/plots/accuracy.png)

### 🔹 Confusion Matrix

![Confusion Matrix](outputs/plots/confusion_matrix.png)

### 🔹 Prediction Output

![Prediction Output](outputs/predictions/sample_prediction.png)

### 🔥 Grad-CAM Heatmap

![GradCam](outputs/heatmaps/gradcam_result.jpg)

---

## 🎯 Key Features

* ✔️ Medical image classification
* ✔️ Transfer learning using MobileNetV2
* ✔️ Explainable AI with Grad-CAM
* ✔️ End-to-end pipeline
* ✔️ Modular and clean code structure

---

## 📚 Learning Outcomes

Through this project, I learned:

* 🔹 Building end-to-end ML pipelines
* 🔹 Image preprocessing using OpenCV
* 🔹 Transfer learning with CNNs
* 🔹 Model evaluation techniques
* 🔹 Explainable AI (Grad-CAM)
* 🔹 GitHub project structuring

---

## 🚀 Future Improvements

* Multi-class disease detection
* Integration with web app (Streamlit)
* Deployment on cloud
* Real-time prediction system

---

## 💡 Conclusion

This project demonstrates how AI can assist in medical diagnosis by:

* Automating image analysis
* Providing accurate predictions
* Enhancing interpretability using visualization

It serves as a **strong proof-of-work project** for roles in:

* Machine Learning
* Computer Vision
* AI Engineering

---

## 👩‍💻 Author

**Shruti Bachal**

---

## ⭐ If you found this useful, consider giving it a star!
