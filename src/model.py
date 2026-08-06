import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import string
from nltk.corpus import stopwords
import nltk

# 1. Load the data
df = pd.read_csv('data/spam.csv', encoding='latin-1')

# 2. Clean the text (preprocess.py file)
nltk.download('stopwords', quiet=True)
def clean_text(text):
    text = str(text).lower()
    text = "".join([char for char in text if char not in string.punctuation])
    stop_words = stopwords.words('english')
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

df['cleaned_text'] = df['v2'].apply(clean_text)

# 3. Vectorization (Turning words into numbers)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['v1']

# 4. Train the model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = MultinomialNB()
model.fit(X_train, y_train)

# 5. Check the accuracy
predictions = model.predict(X_test)
print("Model Accuracy is:", accuracy_score(y_test, predictions))


# Save the model and vectorizer
joblib.dump(model, '../model.pkl')
joblib.dump(vectorizer, '../vectorizer.pkl')  
