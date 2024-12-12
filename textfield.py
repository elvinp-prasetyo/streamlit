import streamlit as st
from textblob import TextBlob
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Data CSV (gantilah dengan data yang sesuai)
df = pd.read_csv('labeled.csv')

# Bagi data menjadi set pelatihan dan pengujian
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['score'], test_size=0.2, random_state=42)

# Buat dan latih model Naive Bayes
model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

# Fungsi untuk klasifikasi sentimen
def classify_sentiment(text):
    return model.predict([text])[0]

# Tampilan Streamlit
def main():
    st.title("Aplikasi Klasifikasi Sentimen")
    st.write("Masukkan teks untuk diklasifikasikan:")

    # Input teks
    user_input = st.text_area("")

    # Tombol untuk melakukan klasifikasi
    if st.button("Klasifikasi"):
        try:
            result = classify_sentiment(user_input)
            st.success(f"Hasil klasifikasi: {result}")
        except Exception as e:
            st.error(f"Terjadi kesalahan: {str(e)}")

if __name__ == "__main__":
    main()
