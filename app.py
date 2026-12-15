# ==========================================
# 🔧 SETUP: Import Library
# ==========================================
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 📦 LOAD DATA & TRAIN MODEL
# ==========================================
@st.cache_data
def load_data_and_train():
    android_df = pd.read_csv("[7(GP)]Data_Labelling_ML.csv")
    ios_df = pd.read_csv("[6(iOS)]Data_Labelling_ML.csv")

    # Convert 'date' column to datetime
    android_df["date"] = pd.to_datetime(android_df["date"])
    ios_df["date"] = pd.to_datetime(ios_df["date"])

    # Pastikan label berupa angka
    le = LabelEncoder()
    android_df["label_encoded"] = le.fit_transform(android_df["sentimen_ML"])
    ios_df["label_encoded"] = le.fit_transform(ios_df["sentimen_ML"])

    # TF-IDF & SVM - Android
    tfidf_android = TfidfVectorizer()
    X_android = tfidf_android.fit_transform(android_df["review"])
    y_android = android_df["label_encoded"]
    model_android = SVC(probability=True, random_state=42)
    model_android.fit(X_android, y_android)

    # TF-IDF & SVM - iOS
    tfidf_ios = TfidfVectorizer()
    X_ios = tfidf_ios.fit_transform(ios_df["review"])
    y_ios = ios_df["label_encoded"]
    model_ios = SVC(probability=True, random_state=42)
    model_ios.fit(X_ios, y_ios)

    return android_df, ios_df, tfidf_android, tfidf_ios, model_android, model_ios, le, X_android, y_android, X_ios, y_ios

android_df, ios_df, vectorizer_android, vectorizer_ios, model_android, model_ios, label_encoder, X_android, y_android, X_ios, y_ios = load_data_and_train()

# ==========================================
# 🧠 FUNGSI REKOMENDASI UNTUK PERUSAHAAN
# ==========================================
list_rekomendasi_perusahaan = {
    # ✅ Transaksi & Saldo
    "Optimalkan sistem top up dan saldo digital": "Beberapa pengguna mengalami kendala saldo yang tidak masuk, top up gagal, atau dana tertahan. Diperlukan peningkatan stabilitas sistem transaksi agar proses pengisian saldo berjalan lancar dan transparan.",
    "Tingkatkan keandalan proses tarik tunai": "Keluhan terkait tarik tunai yang gagal, saldo terpotong tanpa pencairan, atau transaksi dibatalkan menunjukkan perlunya perbaikan integrasi sistem dengan jaringan ATM.",
    "Perjelas biaya dan potongan transaksi": "Pengguna mengeluhkan potongan yang tidak transparan serta biaya admin yang tidak konsisten. Penting untuk memperjelas skema biaya dan menyediakan informasi yang mudah diakses.",
  
    # ✅ Login & Verifikasi
    "Sempurnakan sistem login dan pengamanan akun": "Terdapat laporan akun terkunci atau diblokir tanpa alasan yang jelas. Diperlukan evaluasi sistem autentikasi dan penanganan kendala login agar proses masuk akun lebih aman dan user-friendly.",
    "Permudah proses registrasi dan verifikasi identitas": "Verifikasi KTP yang gagal, OTP yang tidak terkirim, atau proses registrasi yang berlarut menjadi hambatan. Perlu penyederhanaan alur dan peningkatan akurasi sistem verifikasi digital.",    
   
    # ✅ Performa & Bug
    "Tingkatkan stabilitas dan kinerja aplikasi": "Aplikasi yang sering error, lambat, atau force close menjadi isu utama pengguna. Penguatan performa back-end dan pengujian menyeluruh perlu dilakukan secara berkala.",
    "Percepat siklus rilis dan perbaikan bug": "Pengguna mengeluhkan update versi yang terlambat dan bug yang tidak segera diperbaiki. Strategi pengembangan agile dan feedback loop dari pengguna perlu diperkuat.",  
   
    # ✅ Layanan & Bantuan
    "Tingkatkan respons customer service": "Keterlambatan tanggapan dari CS atau kurangnya solusi atas keluhan membuat kepercayaan pengguna menurun. Evaluasi SOP pelayanan dan pelatihan petugas perlu ditingkatkan.",  
    "Perbaiki sistem notifikasi transaksi": "Transparansi transaksi terganggu akibat notifikasi yang tidak muncul, delay, atau tidak akurat. Perlu optimasi sistem notifikasi real-time demi kenyamanan pengguna.",  
   
    # ✅ Fitur Spesifik
    "Stabilkan fitur QRIS dan pemindaian kode": "Banyak keluhan terkait QRIS yang gagal dibuka atau transaksi ditolak saat saldo mencukupi. Perlu peningkatan kompatibilitas dan deteksi kode QR yang lebih andal.", 
    "Kembangkan fitur pelacakan kiriman secara real-time": "Pengguna mengalami kesulitan melacak kiriman atau melihat status terkini. Sistem tracking perlu ditingkatkan akurasinya serta ditampilkan secara informatif.",
    "Perbaiki integrasi pembayaran tagihan": "Pembayaran listrik, token PLN, dan layanan lainnya sering mengalami kendala. Perlu audit teknis dan optimalisasi kanal pembayaran.",
    "Permudah pengiriman dokumen dan e-materai": "Keluhan terkait keterlambatan pengiriman, kesulitan akses tanda tangan digital, dan dokumen tertahan menunjukkan perlunya perbaikan alur digitalisasi layanan dokumen.",
    "Optimalkan fitur reward dan program loyalitas": "Pengguna mengeluhkan poin tidak masuk atau reward yang tidak dapat diklaim. Program loyalitas perlu dipastikan berjalan sesuai ketentuan dan transparan.",
   
    # ✅ UX & Tampilan
    "Tingkatkan desain antarmuka dan pengalaman pengguna (UI/UX)": "Beberapa pengguna merasa tampilan membingungkan, tombol tidak berfungsi, atau fitur sulit ditemukan. Perlu pendekatan desain yang lebih intuitif dan konsisten.",
   
    # ✅ Aspirasi Pengguna
    "Responsif terhadap aspirasi dan kritik publik": "Review berisi kritik terhadap layanan, instansi, atau harapan publik mencerminkan perlunya transparansi dan komunikasi dua arah untuk memperkuat reputasi aplikasi.",
    "Selaraskan janji layanan dengan realita penggunaan": "Komentar yang menyindir slogan atau tagline aplikasi menunjukkan adanya kesenjangan persepsi. Perlu penguatan implementasi layanan agar sesuai dengan narasi yang disampaikan.",
    "Perkuat diferensiasi nilai dibanding kompetitor e-wallet": "Ada persepsi bahwa PosPay belum memiliki keunggulan kompetitif dibandingkan layanan e-wallet lain. Dibutuhkan analisis pasar secara menyeluruh dan pengembangan fitur yang dapat memperkuat proposisi nilai serta meningkatkan daya saing aplikasi di segmen digital payment.",
    "Tingkatkan persepsi manfaat dan relevansi aplikasi di mata pengguna": "Beberapa pengguna menganggap aplikasi ini tidak memberikan manfaat nyata atau sekadar mengikuti tren. Diperlukan upaya peningkatan komunikasi mengenai peran dan keunggulan aplikasi, termasuk optimalisasi fitur agar pengguna memahami relevansi dan fungsionalitas PosPay secara konkret.",
    "Lakukan penanganan aktif terhadap persepsi negatif di media sosial dan platform ulasan": "Sentimen seperti 'tidak berguna', 'jelek banget', atau perbandingan dengan kompetitor menunjukkan turunnya citra layanan. Perlu strategi respons yang cepat, profesional, dan terbuka di berbagai kanal, guna memitigasi reputasi negatif dan membangun kembali kepercayaan pengguna.",

    # 🆕 Kritik Pedas & Trust Issue
    "Evaluasi kembali urgensi dan dampak peluncuran aplikasi": "Beberapa ulasan mempertanyakan tujuan aplikasi. Perlu evaluasi strategis dan diseminasi informasi mengenai peran serta manfaat aplikasinya secara objektif.",
    "Bangun kepercayaan publik terhadap layanan digital BUMN": "Stigma terhadap layanan BUMN digital harus dijawab dengan kualitas layanan yang solid, konsistensi teknis, serta komunikasi yang terbuka dan profesional.",
    "Tunjukkan komitmen terhadap pengembangan jangka panjang": "Keluhan terkait kurangnya update berkualitas dan pengembangan fitur baru menunjukkan perlunya roadmap yang jelas dan komitmen berkelanjutan dari tim pengembang.",
    "Perkuat narasi manfaat dan akuntabilitas anggaran": "Pengguna menyoroti persepsi pemborosan anggaran. Transparansi mengenai penggunaan dana, dampak, serta manfaat aplikasi perlu ditingkatkan melalui media resmi."
}

def rekomendasi_perusahaan(input_review, rekomendasi_dict, top_n=3):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    corpus = [input_review] + list(rekomendasi_dict.values())
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    top_indices = similarities.argsort()[::-1][:top_n]

    hasil = []
    for idx in top_indices:
        judul = list(rekomendasi_dict.keys())[idx]
        deskripsi = rekomendasi_dict[judul]
        hasil.append((judul, deskripsi, similarities[idx]))
    return hasil

# ==========================================
# 🧭 SIDEBAR MENU
# ==========================================
st.sidebar.title("🔍 Menu")
menu = st.sidebar.radio("Pilih Halaman:", ["🏠 Home", "📊 Dashboard", "🤖 Prediksi & Rekomendasi", "🗂️ Dataset"])

with st.sidebar:
    st.markdown("---")
    st.caption("© Sabrina 2025")
    st.caption("Internship @ PT Pos Indonesia")

# ==========================================
# 🏠 HOME
# ==========================================
if menu == "🏠 Home":
    st.image("pospay_banner.png", use_container_width=True)
    st.title("📱 Dashboard Sentimen Pengguna Aplikasi PosPay (Android vs iOS)")
    st.markdown("Perbandingan sentimen pengguna antara platform Android dan iOS berdasarkan ulasan periode tahun 2020 - 2024.")

    st.subheader("📌 Deskripsi Proyek")
    st.write("""
    Dashboard ini menampilkan hasil analisis dan prediksi sentimen ulasan pengguna aplikasi PosPay dari Google Play Store dan App Store.
    """)

    st.subheader("📂 Dataset")
    col1, col2 = st.columns(2)
    col1.metric("Jumlah Review Android", len(android_df))
    col2.metric("Jumlah Review iOS", len(ios_df))

    st.subheader("🧪 Metodologi")
    st.markdown("""
    - Preprocessing: lowercase, penghapusan karakter khusus & duplikat, normalisasi kata kerja & kata sifat, stopword removal, serta filtering data berdasarkan rentang waktu (2020 - 2024).
    - Model: Support Vector Machine (SVM) dengan representasi fitur menggunakan Term Frequency-Inverse Document Frequency (TF-IDF).
    """)

    # Android
    y_pred_android = model_android.predict(X_android)
    acc_android = accuracy_score(y_android, y_pred_android)
    f1_android = f1_score(y_android, y_pred_android, average='weighted')

    # iOS
    y_pred_ios = model_ios.predict(X_ios)
    acc_ios = accuracy_score(y_ios, y_pred_ios)
    f1_ios = f1_score(y_ios, y_pred_ios, average='weighted')

    # Tampilkan di table Home
    st.subheader("📈 Evaluasi Model")
    st.table(pd.DataFrame({
        "Platform": ["Android", "iOS"],
        "Akurasi": [f"{acc_android:.2%}", f"{acc_ios:.2%}"],
        "F1-Score": [f"{f1_android:.2f}", f"{f1_ios:.2f}"]
    }))


# ==========================================
# 📊 DASHBOARD
# ==========================================

elif menu == "📊 Dashboard":
    st.title("📊 Perbandingan Android vs iOS")

    # === Filter Berdasarkan Tahun ===
    st.markdown("### 🗓️ Filter Berdasarkan Tahun")

    available_years = sorted(android_df['date'].dt.year.unique(), reverse=True)
    selected_year = st.selectbox("Pilih Tahun", available_years)

    android_filtered = android_df[android_df['date'].dt.year == selected_year]
    ios_filtered = ios_df[ios_df['date'].dt.year == selected_year]

    if android_filtered.empty or ios_filtered.empty:
        st.warning("Tidak ada data ulasan untuk tahun ini. Silakan pilih tahun lain.")
        st.stop()

    # ====================
    # 🦩 STOPWORD & RULES
    # ====================
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import CountVectorizer
    import re
    import nltk
    from nltk.corpus import stopwords as sw
    from collections import Counter
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    nltk.download("stopwords")

    stopword_list = set(sw.words("indonesian"))
    custom_stopwords = set([
        'aplikasi', 'pengguna', 'fitur', 'pos', 'pospay', 'pakai', 'pakaiin',
        'gunakan', 'gunakanlah', 'saja', 'bikin', 'dengan', 'terlalu', 'cuma',
        'aja', 'nih', 'ya', 'dong', 'yg', 'nya', 'si', 'ok', 'oke', 'udh', 'udah',
        'ga', 'nggak', 'tidak', 'gak', 'dapat', 'sudah', 'masih', 'sering', 'bisa',
        'tetapi', 'karena', 'tetap', 'seperti', '1', '2', '3', 'dll', 'trs', 
        'banget', 'bang', 'min', 'mohon', 'terima', 'kasih', 'email', 'akun', 'teretimbu',
        'data', 'ganti', 'bagus', 'up', 'e', '000', 'masuk', 'buka'
    ])
    all_stopwords = stopword_list.union(custom_stopwords)
    stopwords = list(all_stopwords)  # Untuk CountVectorizer

    def extract_unique_words(df, sentiment_label):
        text = ' '.join(df[df['sentimen_ML'] == sentiment_label]['review'].astype(str).tolist()).lower()
        vectorizer = CountVectorizer(stop_words=stopwords)
        X = vectorizer.fit_transform([text])
        word_freq = dict(zip(vectorizer.get_feature_names_out(), X.toarray()[0]))
        return word_freq

    def tampilkan_review_dari_wordcloud(df, sentiment, result_dict, key_prefix):
        top_words = sorted(result_dict.items(), key=lambda x: x[1], reverse=True)[:10]
        word_list = [word for word, freq in top_words]

        selected_word = st.selectbox("🔍 Lihat review yang mengandung kata berikut:", word_list, key=key_prefix)

        if selected_word:
            filtered_reviews = df[
                (df["sentimen_ML"] == sentiment) &
                (df["review"].str.contains(selected_word, case=False, na=False))
            ]["review"].head(10)

            if not filtered_reviews.empty:
                st.markdown(f"**Contoh review dengan kata '{selected_word}':**")
                for r in filtered_reviews:
                    st.markdown(f"- {r}")
            else:
                st.info("Tidak ditemukan review yang mengandung kata tersebut.")

    # --- REVISI PENTING: Buat salinan khusus untuk WordCloud agar data asli tidak berubah ---
    android_wc = android_filtered.copy()
    ios_wc = ios_filtered.copy()

    results = {}
    for platform_name, df in {'android': android_wc, 'ios': ios_wc}.items():
        used_words = set()
        results[platform_name] = {}
        for sentiment in ['positif', 'negatif']:
            word_freq = extract_unique_words(df, sentiment)
            unique_words = {word: freq for word, freq in word_freq.items() if word not in used_words}
            used_words.update(unique_words.keys())
            results[platform_name][sentiment] = unique_words

    plotly_charts = {}
    for df, name in [(android_filtered, 'android'), (ios_filtered, 'ios')]:
        sentiment_dist = df['sentimen_ML'].value_counts().reset_index()
        sentiment_dist.columns = ['Sentimen', 'Jumlah']
        key = f'pie_{name}_sentimen_ML'
        plotly_charts[key] = px.pie(
            sentiment_dist,
            names='Sentimen',
            values='Jumlah',
            title=f'Distribusi Sentimen - {name.capitalize()}',
            color='Sentimen',
            color_discrete_map={
                'positif': "#327049",
                'netral': "#DFCFAD",
                'negatif': "#590909"
            },
            category_orders={"Sentimen": ["positif", "netral", "negatif"]}
        )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📱 Android")
        st.plotly_chart(plotly_charts.get('pie_android_sentimen_ML', None))

        with st.expander("☁️ Wordcloud Android"):
            tab_pos, tab_neg = st.tabs(["Positif", "Negatif"])

            with tab_pos:
                data = results['android']['positif']
                if data:
                    wc = WordCloud(width=500, height=300, background_color='white', colormap='Greens').generate_from_frequencies(data)
                    fig, ax = plt.subplots()
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    tampilkan_review_dari_wordcloud(android_filtered, 'positif', data, 'andro_pos')

            with tab_neg:
                data = results['android']['negatif']
                if data:
                    wc = WordCloud(width=500, height=300, background_color='white', colormap='Reds').generate_from_frequencies(data)
                    fig, ax = plt.subplots()
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    tampilkan_review_dari_wordcloud(android_filtered, 'negatif', data, 'andro_neg')

    with col2:
        st.subheader("🍏 iOS")
        st.plotly_chart(plotly_charts.get('pie_ios_sentimen_ML', None))

        with st.expander("☁️ Wordcloud iOS"):
            tab_pos, tab_neg = st.tabs(["Positif", "Negatif"])

            with tab_pos:
                data = results['ios']['positif']
                if data:
                    wc = WordCloud(width=500, height=300, background_color='white', colormap='Greens').generate_from_frequencies(data)
                    fig, ax = plt.subplots()
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    tampilkan_review_dari_wordcloud(ios_filtered, 'positif', data, 'ios_pos')

            with tab_neg:
                data = results['ios']['negatif']
                if data:
                    wc = WordCloud(width=500, height=300, background_color='white', colormap='Reds').generate_from_frequencies(data)
                    fig, ax = plt.subplots()
                    ax.imshow(wc, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    tampilkan_review_dari_wordcloud(ios_filtered, 'negatif', data, 'ios_neg')

# ==========================================
# 🤖 PREDIKSI & REKOMENDASI
# ==========================================
elif menu == "🤖 Prediksi & Rekomendasi":
    st.title("🤖 Prediksi Sentimen PosPay")

    platform = st.selectbox("Pilih Platform", ["Android", "iOS"])

    with st.form("form_prediksi"):
        user_input = st.text_area("Masukkan teks ulasan di sini:")
        submitted = st.form_submit_button("🔍 Prediksi Sentimen")

    if submitted:
        if user_input.strip() == "":
            st.warning("Masukkan teks ulasan terlebih dahulu.")
        else:
            if platform == "Android":
                input_vec = vectorizer_android.transform([user_input])
                prediction = model_android.predict(input_vec)[0]
                prob = model_android.predict_proba(input_vec).max()
            else:
                input_vec = vectorizer_ios.transform([user_input])
                prediction = model_ios.predict(input_vec)[0]
                prob = model_ios.predict_proba(input_vec).max()

            label = label_encoder.inverse_transform([prediction])[0]
            emoji_map = {
                "positif": "😊",
                "netral": "😐",
                "negatif": "🤬"
            }
            emoji = emoji_map.get(label.lower(), "❓")
            st.success(f"Hasil Prediksi Sentimen: **{label.capitalize()}** {emoji}")
            st.caption(f"Probabilitas model: `{prob:.2%}`")

            # =============================
            # 📌 REKOMENDASI BERDASARKAN SENTIMEN
            # =============================
            st.markdown("---")

            if label.lower() == "negatif":
                st.subheader("📌 Rekomendasi Tindakan untuk Perusahaan")
                rekomendasi = rekomendasi_perusahaan(user_input, list_rekomendasi_perusahaan, top_n=3)
                for i, (judul, deskripsi, skor) in enumerate(rekomendasi, 1):
                    st.markdown(f"**{i}. {judul}**")
                    st.write(deskripsi)
                    st.caption(f"🔎 Kemiripan dengan review: `{skor:.2f}`")

            elif label.lower() == "positif":
                st.subheader("🎁 Fitur & Reward untuk Kamu yang Positif!")
                st.success("Terima kasih atas ulasan positifmu! Yuk, manfaatkan fitur terbaik dari PosPay:")
                st.markdown("""
                - 🎉 **Program Cashback & Diskon**: Dapatkan cashback untuk transaksi tertentu.
                - 💎 **Tukar Poin Loyalty**: Kumpulkan poin dari transaksi dan tukarkan dengan hadiah menarik.
                - 🚀 **Gunakan QRIS dan Scan Cepat**: Transaksi jadi lebih gampang dan cepat.
                - 📦 **Lacak Kiriman Real-time**: Nikmati tracking pengiriman barang dengan notifikasi otomatis.
                """)

            elif label.lower() == "netral":
                st.subheader("🤔 Saran untuk Review Netral")
                st.info("Kami mencatat ulasanmu sebagai netral. Kalau kamu punya saran atau masukan lebih lanjut, silakan bagikan agar kami bisa terus memperbaiki layanan.")

# ==========================================
# 🗂️ DATASET
# ==========================================
elif menu == "🗂️ Dataset":
    st.title("📄 Lihat Dataset Ulasan")

    dataset_choice = st.radio("Pilih Platform", ["Android", "iOS"])
    selected_year = st.selectbox("🗓️ Pilih Tahun", [2024, 2023, 2022])
    search_query = st.text_input("🔍 Cari ulasan berdasarkan kata kunci")

    # Step 1: Ambil data tahunannya dulu
    if dataset_choice == "Android":
        st.subheader("📱 Dataset Android")
        data_tahunan = android_df[android_df['date'].dt.year == selected_year]
    else:
        st.subheader("🍏 Dataset iOS")
        data_tahunan = ios_df[ios_df['date'].dt.year == selected_year]

    # Step 2: Filter keyword (jika ada)
    if search_query:
        data_filtered = data_tahunan[data_tahunan["review"].str.contains(search_query, case=False, na=False)]
    else:
        data_filtered = data_tahunan

    # Step 3: Tampilkan tabel dan caption
    st.dataframe(data_filtered.head(25), height=400)
    st.caption(f"Menampilkan {min(len(data_filtered), 15)} dari total {len(data_tahunan)} ulasan untuk tahun {selected_year}.")