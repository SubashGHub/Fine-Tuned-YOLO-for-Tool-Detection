
# 🔧 Fine-Tuned YOLO for Tool Detection

This project implements a **fine-tuned YOLO11m object detection model** optimized for accurate tool detection, especially for visually similar tools. The solution focuses on **high precision, robustness, and CPU-efficient inference**.

---

## 🚀 Training & Optimization

- Fine-tuned **YOLO11m** on a custom tool dataset  
- Optimized learning using tuned hyperparameters (`lr0`, `lrf`)  
- Applied **early stopping (patience)** to prevent overfitting  
- Used **layer freezing** to preserve pre-trained features  
- Validated on a **dedicated validation set at every epoch**  
- Enabled `plots=True` to save training and validation metrics  
- Increased `imgsz` to capture fine-grained visual differences  
- Used **checkpoint saving (`save_period`)** to resume training  

---

## 🧠 Dataset & Augmentation

- Collected and annotated dataset using **Label Studio**  
- Created balanced **train / validation splits**  
- Applied **advanced augmentations** to improve robustness against:
  - Lighting variations  
  - Background clutter  
  - Orientation and scale changes  

---

## ⚡ Inference Optimization

- Exported the trained model to **OpenVINO**
- Optimized inference for **Intel CPU**
- Benchmarked and documented **CPU-only inference latency**

---

## 🖥 Training Environment

- Training performed on **Google Colab (GPU)** for faster experimentation  
- Inference tested on **Intel CPU** for deployment readiness  

---

## 📦 Experiment Tracking & Versioning

Each training run includes:

- Training configuration (`train.yaml`)
- Hyperparameters (`hyp.yaml`)
- Dataset splits and class order
- Precision, Recall, mAP@50, mAP@50–95
- Confusion matrix
- CPU inference latency
- Sample inference images
- Training logs and setup notes
- Ultralytics and Python version details

---

## 📊 Key Metrics

- Precision / Recall  
- mAP@50, mAP@50–95  
- Confusion Matrix  
- CPU Inference Latency  

---

## 📌 Highlights

- Accurate detection of **look-alike tools**
- Optimized for **CPU deployment**
- Fully reproducible and well-tracked training pipeline

## 📊 Results

- **mAP50 :** 0.9950000000000002
- **mAP50-95 :** 0.9301472865046186
- **precision :**  0.992148730811924
- **recall :** 0.9976674365563255
- **inference time:** 700-740ms (CPU-only)


