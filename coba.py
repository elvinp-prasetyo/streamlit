import streamlit as st
import pandas as pd
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Load data CSV
@st.cache
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

# Load model Naive Bayes
@st.cache(allow_output_mutation=True)
def load_model():
    # Load data
    df = load_data('labeled.csv')

    # Bagi data menjadi set pelatihan dan pengujian
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['score'], test_size=0.2, random_state=42)

    # Buat dan latih model Naive Bayes
    model = make_pipeline(CountVectorizer(), MultinomialNB())
    model.fit(X_train.astype(str), y_train)  # Perlu mengonversi ke string jika ada nilai non-string
    return model

# Fungsi untuk melakukan klasifikasi sentimen
def classify_sentiment(text, model):
    analysis = TextBlob(text)
    if analysis.sentiment.polarity > 0:
        return "Positif"
    elif analysis.sentiment.polarity == 0:
        return "Netral"
    else:
        return "Negatif"

# Tampilan Streamlit
def main():
    st.title("Aplikasi Klasifikasi Sentimen")
    
    # Load data
    df = load_data('labeled.csv')

    # Input teks
    user_input = st.text_area("Masukkan teks untuk diklasifikasikan:")

    # Tombol untuk melakukan klasifikasi
    if st.button("Klasifikasi"):
        try:
            model = load_model()
            result = classify_sentiment(user_input, model)
            st.success(f"Hasil klasifikasi: {result}")
        except Exception as e:
            st.error(f"Terjadi kesalahan: {str(e)}")

if __name__ == "__main__":
    main()
