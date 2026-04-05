# 🎭 Real-Time Facial Emotion Recognition System

## 📌 Overview

This project implements an **end-to-end facial emotion recognition system** using deep learning.
It compares a **custom CNN (trained from scratch)** with a **MobileNetV2 model (transfer learning)** and deploys the best model for **real-time emotion detection via webcam**.

---

## 🚀 Features

* 🧠 Custom CNN built from scratch
* ⚡ Transfer learning with MobileNetV2
* ⚖️ Class imbalance handling using WeightedRandomSampler
* 📊 Model evaluation (confusion matrix, classification report)
* 🎥 Real-time emotion detection using OpenCV
* 📈 FPS counter + prediction smoothing

---

## 📂 Dataset

* **FER-2013 dataset**
* ~35,000 grayscale facial images
* 7 emotion classes:

  * Angry
  * Disgust
  * Fear
  * Happy
  * Neutral
  * Sad
  * Surprise

---

## 🧠 Models

### 🔹 Custom CNN

* Built from scratch using PyTorch
* Baseline model for comparison
* Learns features directly from dataset

### 🔹 MobileNetV2

* Pretrained on ImageNet
* Fine-tuned for emotion classification
* Faster and more accurate

---

## 📊 Results

| Model       | Train Accuracy | Validation Accuracy |
| ----------- | -------------- | ------------------- |
| Custom CNN  | ~42%           | ~49%                |
| MobileNetV2 | **~58%**       | **~52%**            |

---

## 🧠 Key Insights

* Transfer learning significantly improves performance on small datasets
* Class imbalance affects minority emotions like *Disgust*
* Models perform well on clear emotions (Happy, Surprise)
* Confusion exists between similar emotions (Fear vs Surprise)

---

## ⚙️ Tech Stack

* Python
* PyTorch
* OpenCV
* NumPy
* Scikit-learn
* MediaPipe (optional)

---

## 📁 Project Structure

```
FER/
│── data/
│── models/
│   ├── cnn.py
│   ├── mobilenet.py
│── train.py
│── train_mobilenet.py
│── realtime.py
│── requirements.txt
│── README.md
```

---

## 🛠️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/facial-emotion-recognition.git
cd facial-emotion-recognition
pip install -r requirements.txt
```

---

## ▶️ Usage

### Train MobileNet model

```bash
python train_mobilenet.py
```

### Run real-time detection

```bash
python realtime.py
```

---

## 🎥 Demo

(Add a screenshot or GIF here)

---

## 📈 Future Improvements

* Improve accuracy using Focal Loss
* Use MediaPipe for better face detection
* Deploy as web app (Streamlit/Flask)
* Optimize for mobile devices

---

## 🧾 License

This project is open-source and available under the MIT License.

---

## 🙌 Acknowledgements

* FER-2013 dataset
* PyTorch team
* OpenCV contributors
