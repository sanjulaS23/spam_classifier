import pandas as pd
import nltk
from nltk.corpus import stopwords
import string

# Let's download the necessary things in NLTK
nltk.download('stopwords')

def clean_text(text):
# 1. Convert to lowercase
    text = text.lower()
# 2. Removing punctuation
    text = "".join([char for char in text if char not in string.punctuation])
# 3. Removing unnecessary words (stopwords - the, is, a)
    stop_words = stopwords.words('english')
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

# Load the data file
df = pd.read_csv('data/spam.csv', encoding='latin-1')
print(df.head())

# 1. Let's clean the email text 
df['cleaned_text'] = df['v2'].apply(clean_text) 

# 2. Let's see the newly generated data 
print(df[['v2', 'cleaned_text']].head())


from sklearn.feature_extraction.text import TfidfVectorizer

# TF-IDF Vectorizer 
vectorizer = TfidfVectorizer()

# Let's turn the words into numbers.
X = vectorizer.fit_transform(df['cleaned_text'])

print("Shape of the data:", X.shape)
print("First row values:\n", X[0])