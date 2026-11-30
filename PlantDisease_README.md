# 🌿 Plant Disease Recognition System (CNN & Computer Vision)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Daniyal-Raza507/plant-disease-recognition/blob/main/PlantDisease_Polished.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20CNN-FF6F00?logo=tensorflow&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-90.67%25-brightgreen)

An end-to-end **Computer Vision** and **Deep Learning** image classification pipeline built with **TensorFlow / Keras** to detect and classify plant leaf diseases (**Healthy**, **Powdery Mildew**, and **Rust**) from leaf imagery.

---

## ✨ Key Features & Architecture

* **4-Block Custom Convolutional Neural Network:** Progressive feature extractor (`32 → 64 → 128 → 256` `3x3` filters) stabilized with `BatchNormalization` and `2x2` `MaxPooling2D`, followed by a `128`-unit dense classifier with `Dropout(0.3)` (`6,813,379` total parameters).
* **Real-Time Data Augmentation:** Uses `ImageDataGenerator` with rescaling (`1./255`), random rotation (`25°`), width/height shifts, shear, zoom (`0.2`), and horizontal flipping across `1,322` training images.
* **Regularized Training & Early Stopping:** Trained with the `Adam` optimizer, `categorical_crossentropy` loss, and `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`—achieving **93.33% peak validation accuracy** and **90.67% test accuracy** across 150 unseen test images.
* **Evaluation & Inference:** Plots training/validation accuracy and loss curves, computes a multi-class confusion matrix via `seaborn`, exports the trained model (`plant_disease_model.keras`), and runs single-image disease inference.

---

## 📂 Repository Structure

```text
plant-disease-recognition/
├── PlantDisease_Polished.ipynb   # Complete CNN training, evaluation, and inference notebook
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Quickstart

### Option 1: Run in Google Colab (Recommended)
1. Click the **Open in Colab** badge above.
2. Enable a GPU runtime (**Runtime > Change runtime type > T4 GPU**).
3. Enter your Kaggle API credentials in Section 2 (`KAGGLE_USERNAME` and `KAGGLE_KEY`) to download the dataset, then run all cells sequentially.

### Option 2: Local Installation
```bash
git clone https://github.com/Daniyal-Raza507/plant-disease-recognition.git
cd plant-disease-recognition
pip install -r requirements.txt
jupyter notebook PlantDisease_Polished.ipynb
```

---

## 📊 Dataset & Results

* **Dataset:** [Plant Disease Recognition Dataset (Kaggle)](https://www.kaggle.com/datasets/rashikrahmanpritom/plant-disease-recognition-dataset) — 3 classes (`Healthy`, `Powdery`, `Rust`), `224×224` RGB resolution (`1,322` train / `60` validation / `150` test).
* **Test Set Performance:** **90.67% accuracy** (`loss: 0.3290`).

---

## 🛠️ Tech Stack

* **Deep Learning:** `tensorflow`, `keras` (`Sequential`, `Conv2D`, `BatchNormalization`, `MaxPooling2D`, `Dropout`, `EarlyStopping`)
* **Data Pipeline:** `ImageDataGenerator`, `opendatasets`, `numpy`, `Pillow`
* **Evaluation & Visualization:** `scikit-learn` (`confusion_matrix`), `matplotlib`, `seaborn`
