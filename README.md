# Spam Email Classifier

This project is a Machine Learning application designed to classify emails as **Spam** or **Ham** (not spam) using Natural Language Processing (NLP) techniques.

🌐 Live Demo:
https://spamclassifier-rg9nna75d8n9tc7ta4vyzb.streamlit.app/

![Project Demo](demo.png) 
## Features
- **Preprocessing:** Cleans email text by removing punctuation, stop words, and converting to lowercase.
- **Modeling:** Uses a Naive Bayes classifier to achieve high accuracy.
- **Web App:** An interactive UI built with Streamlit to classify new emails in real-time.

## Project Structure
- `src/`: Contains preprocessing and model training scripts.
- `app/`: Contains the Streamlit web application.
- `data/`: Contains the SMS Spam Collection dataset.
- `model.pkl` & `vectorizer.pkl`: Saved machine learning artifacts.

## How to Run
1. Clone this repository.
2. Install the requirements: `pip install pandas numpy scikit-learn nltk streamlit joblib`
3. Run the app: `cd app` then `streamlit run streamlit_app.py`

## Technologies Used
- Python
- Scikit-learn
- NLTK
- Streamlit
