# app.py
import streamlit as st
import pandas as pd
from textblob import TextBlob
from google_play_scraper import reviews, Sort
import matplotlib.pyplot as plt
import time
import re
from io import StringIO

st.set_page_config(page_title="Analisis Sentimen + Scraper KFCKU", layout="wide", page_icon="🍗")
st.title("Scraper Review Google Play & Analisis Sentimen 🍗")

# -----------------------
# Utility
# -----------------------
def extract_app_id(input_str: str) -> str:
    """
    Ambil app_id dari URL atau kembalikan langsung jika user memasukkan app_id.
    Contoh URL: https://play.google.com/store/apps/details?id=com.kfc.mobile&hl=id
    """
    if not input_str:
        return ""
    # jika user memasukkan URL, cari parameter id=
    m = re.search(r"[?&]id=([A-Za-z0-9\._\-]+)", input_str)
    if m:
        return m.group(1)
    # kalau langsung app id (tanpa spasi), kembalikan
    if re.match(r"^[A-Za-z0-9\._\-]+$", input_str.strip()):
        return input_str.strip()
    return ""

def analyze_sentiment_series(series: pd.Series) -> pd.Series:
    def label(text):
        p = TextBlob(str(text)).sentiment.polarity
        if p > 0:
            return "Positif"
        elif p < 0:
            return "Negatif"
        else:
            return "Netral"
    return series.apply(label)

# -----------------------
# Sidebar - pilihan
# -----------------------
st.sidebar.header("Scraper Options")
app_input = st.sidebar.text_input("Masukkan app_id atau URL Google Play", help="Contoh app_id: com.kfc.mobile  — atau paste URL Google Play")
app_id = extract_app_id(app_input)
num_reviews = st.sidebar.number_input("Jumlah review total yang ingin diambil", min_value=10, max_value=2000, value=200, step=10)
batch_size = st.sidebar.number_input("Ukuran batch per permintaan (rekomendasi 100)", min_value=20, max_value=500, value=100, step=10)
lang = st.sidebar.text_input("Bahasa (kode)", value="id")
country = st.sidebar.text_input("Country (kode)", value="id")
st.sidebar.markdown("---")
st.sidebar.info("Gunakan fitur ini untuk mengambil review langsung dari Google Play.\nJangan ambil terlalu banyak sekaligus untuk menghindari pembatasan.")

# -----------------------
# Main UI: Upload atau Scrape
# -----------------------
st.markdown("### 1. Upload CSV atau Scrape langsung dari Google Play")
col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload file CSV review (opsional)", type="csv")
    st.caption("Format CSV minimal harus punya kolom 'Review'. Kalau kosong, gunakan fitur Scrape.")
with col2:
    st.write("atau")
    st.markdown("**Scrape review dari Google Play**")
    st.write(f"detected app_id: **{app_id or '- (masukkan app_id/url) -'}**")
    scrape_btn = st.button("🔎 Scrape Review Sekarang", key="scrape_btn")

# -----------------------
# Jika user upload CSV
# -----------------------
df = None
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file, encoding='utf-8')
    except Exception:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file, encoding='latin-1')
    st.success(f"Berhasil memuat CSV — {len(df)} baris.")
    st.dataframe(df.head())

# -----------------------
# Fungsi scraping batch
# -----------------------
def do_scrape(app_id, total=200, batch=100, lang='id', country='id'):
    results = []
    already = 0
    # google_play_scraper reviews() supports count and pagination internally.
    # We'll loop in batches to avoid timeouts / pembatasan.
    while already < total:
        take = min(batch, total - already)
        # reviews returns up to 'take' reviews per call
        result_batch, _ = reviews(
            app_id,
            lang=lang,
            country=country,
            sort=Sort.NEWEST,
            count=take,
        )
        if not result_batch:
            break
        for r in result_batch:
            results.append({
                "userName": r.get("userName"),
                "score": r.get("score"),
                "review": r.get("content"),
                "at": r.get("at"),
                "replyContent": r.get("replyContent"),
            })
        already += len(result_batch)
        # kecilkan kecepatan supaya ramah
        time.sleep(0.5)
        # jika jumlah jadi tidak bertambah, hentikan (safety)
        if len(result_batch) < take:
            break
    return pd.DataFrame(results)

# -----------------------
# Handle scraping action
# -----------------------
if scrape_btn:
    if not app_id:
        st.error("Masukkan app_id atau URL Google Play di sidebar terlebih dahulu.")
    else:
        st.info(f"Mulai scraping {num_reviews} review dari `{app_id}` ...")
        with st.spinner("Mengambil review..."):
            try:
                scraped_df = do_scrape(app_id, total=num_reviews, batch=batch_size, lang=lang, country=country)
                if scraped_df.empty:
                    st.warning("Tidak ditemukan review (kemungkinan app_id salah atau Google Play tidak mengizinkan).")
                else:
                    st.success(f"Selesai. Ditemukan {len(scraped_df)} review.")
                    df = scraped_df.rename(columns={"review": "Review", "score": "Score", "userName": "UserName", "at": "Date"})
                    # Tampilkan contoh
                    st.dataframe(df.head())
                    # Sediakan download raw
                    csv_raw = df.to_csv(index=False).encode('utf-8')
                    st.download_button("💾 Download CSV hasil scraping", csv_raw, file_name=f"{app_id}_reviews_raw.csv", mime="text/csv")
            except Exception as e:
                st.error(f"Gagal scraping: {e}")

# -----------------------
# Jika ada df (upload atau hasil scrape), jalankan analisis
# -----------------------
if df is not None and not df.empty:
    st.markdown("---")
    st.markdown("### 2. Analisis Sentimen")
    # pastikan kolom bernama 'Review'
    if 'Review' not in df.columns:
        # kalau kolom berisi 'review' kecil
        for c in df.columns:
            if c.lower() == 'review':
                df = df.rename(columns={c: 'Review'})
                break

    if 'Review' not in df.columns:
        st.error("Kolom 'Review' tidak ditemukan di dataset. Sebutkan kolom berisi teks review dengan nama 'Review'.")
    else:
        if st.button("🔍 Jalankan Analisis Sentimen"):
            with st.spinner("Menjalankan analisis..."):
                df['Polarity'] = df['Review'].astype(str).apply(lambda x: TextBlob(x).sentiment.polarity)
                df['Kategori'] = df['Polarity'].apply(lambda s: "Positif" if s > 0 else ("Negatif" if s < 0 else "Netral"))
                st.success("Analisis sentimen selesai.")

                # Statistik
                counts = df['Kategori'].value_counts()
                st.write("#### Ringkasan Sentimen")
                st.write(pd.DataFrame({
                    "Kategori": counts.index,
                    "Jumlah": counts.values
                }))

                # Pie chart
                fig1, ax1 = plt.subplots()
                ax1.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=90)
                ax1.axis('equal')
                st.pyplot(fig1)

                # Bar chart
                st.write("#### Grafik Batang Sentimen")
                st.bar_chart(counts)

                # Tabel hasil
                st.write("#### Sampel Hasil (Tabel)")
                st.dataframe(df[['UserName','Score','Review','Kategori','Polarity']].head(50))

                # Download hasil analisis
                csv_out = df.to_csv(index=False).encode('utf-8')
                st.download_button("💾 Download Hasil Analisis (CSV)", csv_out, file_name=f"{app_id or 'results'}_analisis_sentimen.csv", mime="text/csv")

# Footer / catatan
st.markdown("---")
st.caption("Catatan: scraping banyak konten dari Google Play dapat terkena pembatasan. Gunakan jumlah wajar, dan patuhi Terms of Service Google Play.")
