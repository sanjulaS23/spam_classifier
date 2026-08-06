import streamlit as st
import joblib
import string
import nltk

from nltk.corpus import stopwords

# Download NLTK stopwords
nltk.download('stopwords')


# Let's load the clean_text function we created earlier.
def clean_text(text):
    text = str(text).lower()
    text = "".join([char for char in text if char not in string.punctuation])
    stop_words = stopwords.words('english')
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

# Let's load the model and vectorizer we created earlier.
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.title("Spam Email Classifier")
user_input = st.text_area("Enter your email here:")

if st.button("Predict"):
    cleaned_input = clean_text(user_input)
    vectorized_input = vectorizer.transform([cleaned_input])
    prediction = model.predict(vectorized_input)
    
    if prediction[0] == 'spam':
        st.error("This is a SPAM email!")
    else:
        st.success("This is NOT SPAM (HAM).")
