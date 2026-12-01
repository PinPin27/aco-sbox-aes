# 🔐 ACO S-Box & AES-128 Image Cryptosystem (Streamlit App)

Aplikasi web interaktif berbasis **Streamlit** untuk membangun, mengoptimasi, dan menguji **S-Box AES-128 dinamis** menggunakan algoritma **Ant Colony Optimization (ACO)** pada Galois Field $GF(2^8)$ dengan polinomial ireduksibel $x^8 + x^4 + x^3 + x + 1$ (`0x11B`).

## ✨ Fitur Utama
1. **Optimasi ACO Real-Time & Perbandingan Random Search:** Jalankan pencarian matriks afin $K_{8\times 8}$ dan konstanta $C$ dengan kurva konvergensi logaritmik interaktif serta tabel Top-5 kandidat.
2. **Evaluasi Properti Kriptografi Lengkap:** Menghitung *Nonlinearity (NL)*, *Strict Avalanche Criterion (SAC)*, *BIC-NL*, *BIC-SAC*, *LAP*, *DAP*, *Skor Objektif (S)*, dan *Strength Value (SV)* lengkap dengan heatmap interaktif dan tabel perbandingan literatur.
3. **Simulasi Blok & Teks AES-128:** Validasi vektor standar NIST FIPS-197 serta enkripsi/dekripsi pesan teks dalam mode `CTR` dan `ECB`.
4. **Enkripsi Citra & Uji Keamanan:** Visualisasi hasil enkripsi/dekripsi citra, uji kunci salah (*avalanche*), *Shannon Entropy*, korelasi piksel horizontal/vertikal, *NPCR*, *UACI*, *PSNR*, dan histogram piksel.

## 🚀 Cara Menjalankan Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Cara Deploy ke Streamlit Community Cloud
1. Buat repository baru di GitHub (misalnya `aco-sbox-aes`).
2. Upload seluruh file (`app.py`, `aco_engine.py`, `requirements.txt`, dan folder `.streamlit/config.toml`) ke repository tersebut.
3. Buka [share.streamlit.io](https://share.streamlit.io/), klik **New app**, pilih repository tersebut dengan Main file path `app.py`, lalu klik **Deploy**.
