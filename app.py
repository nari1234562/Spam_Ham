import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

lemma = WordNetLemmatizer()
stop = set(stopwords.words('english'))

def corpus(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [lemma.lemmatize(word) for word in words if word not in stop]
    return ' '.join(words)

with open("Spam_pipeline.pkl", "rb") as file:
    model = pickle.load(file)

st.title("📩 Spam Message Classifier")

user_input = st.text_area("Enter your message:")

if st.button("Predict"):
    
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        prediction = model.predict([user_input])[0]
        prob = model.predict_proba([user_input])[0]

        if prediction == 0:
            st.error(f"🚨 Spam (Confidence: {prob[0]:.2f})")
        else:
            st.success(f"✅ Ham (Confidence: {prob[1]:.2f})")