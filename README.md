# 🌿 LeafCare AI

LeafCare AI is a Deep Learning based web application that detects diseases in tomato leaves using CNN (Convolutional Neural Network).

## Features

- Upload Tomato Leaf Image
- Detect Disease
- Display Confidence Score
- Disease Description
- Symptoms
- Prevention Tips

## Technologies Used

- Python
- Flask
- TensorFlow
- OpenCV
- NumPy
- HTML
- CSS

## Dataset

PlantVillage Dataset

Classes:

- Tomato Healthy
- Tomato Early Blight
- Tomato Late Blight

## Installation

Clone Repository

```bash
git clone <repository-link>
```

Go to project folder

```bash
cd LeafCare-AI
```

Create Virtual Environment

```bash
python -m venv env
```

Activate Environment

Linux

```bash
source env/bin/activate
```

Windows

```bash
env\Scripts\activate
```

Install Libraries

```bash
pip install -r requirements.txt
```

Run Project

```bash
python app.py
```

Open Browser

```
http://127.0.0.1:5000
```

## Folder Structure

```
LeafCare-AI
│
├── app.py
├── predict.py
├── disease_info.py
├── train_model.py
├── requirements.txt
├── README.md
│
├── dataset/
├── models/
├── templates/
├── static/
├── uploads/
└── utils/
```

## Team Members

- Member 1 – Frontend Development
- Member 2 – Backend Development
- Member 3 – AI/ML Development

## Model Accuracy

Training Accuracy : 99%

Validation Accuracy : 94.56%