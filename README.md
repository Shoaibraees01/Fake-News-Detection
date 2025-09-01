# 📰 Fake News Detection App

A Machine Learning powered **Fake News Detector** built using **Python, Scikit-learn, and Streamlit**.  
The app classifies news articles as **Fake** or **Real** with confidence scores.  

---

## 🚀 Features
- Preprocessing and cleaning of text data.  
- Training with **Logistic Regression** and **TF-IDF Vectorizer**.  
- Interactive **Streamlit web app** with styled UI.  
- Confidence percentage for predictions.  
- Ready-to-use `models/` folder for saved model and vectorizer.  

---

## 📂 Project Structure
Fake-News-Detection/
│── datasets/ # CSV files (fake.csv, true.csv, manual_testing.csv)
│── models/ # Saved ML model and vectorizer
│ ├── lr_tfidf.pkl
│ ├── tfidf_vectorizer.pkl
│── app.py # Streamlit app
│── Fake_News_Detector.ipynb # Jupyter Notebook (training + evaluation)
│── README.md # Project documentation

---

## ⚙️ Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Fake-News-Detection.git
   cd Fake-News-Detection

2.Install dependencies:
pip install -r requirements.txt

3.Run the Streamlit app:

streamlit run app.py

