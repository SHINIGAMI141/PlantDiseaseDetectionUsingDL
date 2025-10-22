# 🌿 Plant Disease Classification using Deep Learning

This project classifies plant leaf diseases using deep learning models.  
It includes a **Streamlit web app** that compares predictions from 4 different architectures.

---

## 🚀 Models Included
1. **Baseline CNN** – Custom 5-layer CNN
2. **ResNet50** – Pretrained on ImageNet, fine-tuned on PlantVillage
3. **EfficientNet-B0** – Lightweight and highly accurate
4. **MobileNetV2** – Optimized for mobile deployment

---

## 🧠 Dataset
**PlantVillage Dataset**  
Contains images of 38 plant classes (diseased and healthy leaves).

---

## 🛠️ Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd PlantDisease

# Create virtual environment
python -m venv .env

# Activate it
# Windows:
.env\Scripts\activate
# Mac/Linux:
source .env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the Web App
cd deployment
streamlit run app.py