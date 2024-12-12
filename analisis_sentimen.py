import streamlit as st
from textblob import TextBlob
import pandas as pd
import numpy as np
import csv
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
from PIL import Image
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
    st.set_page_config(page_title="Analisis Sentimen", page_icon=":bar_chart:")

    selected_page = st.sidebar.radio("Pilih Halaman", ["Beranda", "Confusion Matrix", "Classification Report", "Hasil Data"])

    if selected_page == "Beranda":
        st.header("Beranda")
        st.subheader("Analisis Sentimen Video Pembatalan Piala Dunia U-20 Di Indonesia Ganjar Pranowo Menggunakan Naive Bayes Classifier")
        
        st.write("Sistem akan melakukan Klasifikasi Naive Bayes dengan memasukkan teks di bawah ini")
        user_input = st.text_input("Masukkan Teks:")
        if st.button("Klasifikasi"):
            try:
                result = classify_sentiment(user_input)
                st.success(f"Hasil klasifikasi: {result}")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {str(e)}")

    # Tambahkan kondisi untuk halaman-halaman lainnya di sini
    elif selected_page == "Confusion Matrix":
        st.header("Confusion Matrix")
        image = Image.open("confusion matrix.png")
        st.image(image, width = 400)
        st.markdown("""
        Dari Confusion Matrix di atas dapat diartikan bahwa:

        * Data bersentimen Negatif yang teridentifikasi dengan benar berjumlah 71 Data,data yang bersentimen Negatif teridentifikasi Netral berjumlah 13 Data dan data yang bersentimen Negatif teridentifikasi Positif berjumlah 42 Data.
        
        * Data bersentimen Netral yang teridentifikasi dengan benar berjumlah 134 data,data yang bersentimen Netral teridentifikasi Negatif berjumlah 15 Data dan data yang bersentimen Netral teridentifikasi Positif berjumlah 46 Data.
        
        * Data bersentimen Positif yang teridentifikasi dengan benar berjumlah 147 data,data yang bersentimen Positif teridentifikasi Negatif berjumlah 20 Data dan data yang bersentimen Positif teridentifikasi Netral berjumlah 21 Data.
        """)
         
    elif selected_page == "Classification Report":
        st.header("Classification Report")
        image = Image.open("classification report.png")
        st.image(image, width = 500)
        st.markdown("""
        Dari Classification Report di atas dapat diartikan bahwa:

        * Presisi = Nilai untuk kelas Negatif sebesar 0,67 (66,9%),Kelas Netral sebesar 0,80 (79,7%), dan kelas Positif sebesar 0,63 (62,5%).Angka ini menunjukkan bahwa model lebih sering mengklasifikasikan data dengan benar sebagai Netral dengan akurasi tertinggi untuk kelas Netral.

        * Recall = Nilai untuk kelas Negatif sebesar 0,56 (56%),Kelas Netral sebesar 0,69 (68,7%), dan kelas Positif sebesar 0,78 (78%).Angka ini menunjukkan bahwa performa yang baik dalam mengidentifikasi sampel di semua kelas dengan performa terbaik pada kelas Positif.

        * F1-Score = Score untuk kelas Negatif sebesar 0,61 (61%),Kelas Netral sebesar 0,74 (74%), dan kelas Positif sebesar 0,70 (69,7%).Angka ini menunjukkan bahwa model memiliki keseimbangan terbaik antara presisi dan recall serta memiliki kemampuan yang baik dalam mengidentifikasi dan mengklasifikasikan data dengan benar untuk kelas Netral.
         
        * Support = Jumlah sampel aktual dalam setiap kelas adalah 509 dataset, sehingga kelas negatif adalah 126 sampel data yang tergolong negatif pada kumpulan data,pada kelas netral adalah 195 sampel data yang tergolong netral dan pada kelas positif adalah 188 sampel data yang tergolong positif.Angka ini menunjukkan bahwa kelas dengan support yang lebih tinggi memiliki lebih banyak data yang digunakan untuk pelatihan model karena model lebih akurat untuk kelas tersebut.
                        """)
        
    elif selected_page == "Hasil Data":
        st.header("Hasil Data")
        image = Image.open("sebaran.png")
        st.image(image, width = 400)
        st.markdown("Dari 2.542 data yang ditampilkan dalam bentuk diagram lingkaran dan diagram batang,Data bersentimen Netral sebesar 975 data(38,4%) menjadi yang terbanyak dalam jumlah data diikuti data bersentimen Positif sebesar 937 data(36,9%) dan data bersentimen Negatif sebesar 630 data(24,8%).")

if __name__ == "__main__":
    main()
