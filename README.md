# 📈 Dashboard Prediksi Harga Saham Perbankan IDX (Random Forest & Gradio)

Aplikasi web interaktif berbasis **Python** dan **Gradio** untuk memantau kinerja historis lima tahun serta memprediksi harga penutupan hari bursa berikutnya pada tiga saham perbankan berkapitalisasi besar di Bursa Efek Indonesia (IDX): **BBCA**, **BMRI**, dan **BBRI**.

> **Disclaimer:** Seluruh hasil estimasi harga dan rentang galat yang dihasilkan oleh model ini ditujukan semata-mata untuk keperluan edukasi dan eksplorasi analitik kuantitatif (*Fintech Lab Project*), **bukan merupakan saran atau rekomendasi investasi**. Kalender hari libur nasional bursa tidak diperhitungkan secara otomatis.

---

## ✨ Fitur Utama

1. **Dual Sumber Data Fleksibel:**
   * **Yahoo Finance API (`yfinance`):** Penarikan otomatis data historis 5 tahun terakhir untuk ticker `BBCA.JK`, `BMRI.JK`, dan `BBRI.JK` dilengkapi mekanisme *in-memory caching* (`@lru_cache`).
   * **Unggah CSV Manual (`id.investing.com`):** Mendukung penguraian berkas CSV unduhan *Data Historis* dengan parser otomatis untuk format angka lokal Indonesia (`1.234,56`), format internasional (`1,234.56`), serta sufiks satuan volume (`K`, `M`, `B`, `T`).
2. **Rekayasa 15 Fitur Teknikal & Statistik (*Feature Engineering*):**
   * **Momentum Jangka Pendek & Menengah:** `ret_lag1` s.d. `ret_lag5`, `ret_10d`, dan `ret_20d`.
   * **Rasio Deviasi Tren:** `close_sma5`, `close_sma10`, `close_sma20`, dan `close_sma50`.
   * **Osilator & Kekuatan Relatif:** `macd` (ternormalisasi terhadap harga penutupan) dan `rsi14`.
   * **Risiko & Likuiditas:** `vol_20d` (volatilitas 20 hari) dan `volume_ratio`.
3. **Pemodelan Ensemble Random Forest Regressor:**
   * Memprediksi *daily return* hari bursa berikutnya ($r_{t+1}$) untuk menjaga stasioneritas target, lalu mengonversinya ke estimasi level harga Rupiah ($\hat{P}_{t+1} = P_t \times (1 + \hat{r}_{t+1})$).
   * Dilengkapi pengaturan interaktif hiperparameter **Jumlah Pohon (`n_estimators`)** dan **Kedalaman Maksimum (`max_depth`)**, serta menampilkan interval toleransi ketidakpastian **$\pm$ MAE data uji**.
4. **Visualisasi & Ringkasan Kinerja 5 Tahun (Plotly):**
   * Rekapitulasi KPI utama (*return* kumulatif periode, volatilitas tahunan berbasis 245 hari bursa, harga tertinggi dan terendah).
   * Grafik garis interaktif perbandingan kinerja relatif terindeks (**awal periode = 100**).

---

## 📂 Struktur Repositori

```text
├── dashboard_saham_colab.ipynb   # Notebook utama untuk eksekusi di Google Colaboratory
├── app.py                        # Skrip aplikasi Python standalone untuk dijalankan secara lokal
├── requirements.txt              # Daftar dependensi pustaka Python
└── README.md                     # Dokumentasi proyek
```

---

## 🛠️ Instalasi & Cara Menjalankan

### Opsi 1: Melalui Google Colaboratory (Direkomendasikan)
1. Unggah dan buka berkas `dashboard_saham_colab.ipynb` di Google Colab.
2. Jalankan **Sel 1** untuk menginstal dependensi:
   ```bash
   !pip install -q gradio yfinance plotly scikit-learn pandas numpy
   ```
3. Jalankan **Sel 2** untuk mengaktifkan server Gradio (`share=True`). Klik tautan publik sementara `https://xxxx.gradio.live` yang muncul di keluaran sel atau gunakan tampilan *inline* langsung di bawah sel.

### Opsi 2: Melalui Lingkungan Lokal (Localhost)
1. Kloning repositori ini dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/fndihilmi/dashboard-prediksi-saham-gradio.git
   cd dashboard-prediksi-saham-gradio
   ```
2. Pasang seluruh pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   python app.py
   ```

---

## 📦 Dependensi (`requirements.txt`)

```text
gradio>=4.0.0
yfinance>=0.2.36
plotly>=5.18.0
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
```

---

## 📊 Ringkasan Validasi Empiris

Pengujian *out-of-time* dilakukan pada saham **PT Bank Mandiri (Persero) Tbk (`BMRI.JK`)** dengan parameter `n_estimators=300` dan `max_depth=10`:

| Metrik Evaluasi | Nilai | Keterangan |
| :--- | :--- | :--- |
| **Close Acuan (08 Des 2026)** | Rp 3.960 | Harga penutupan hari bursa sebelumnya |
| **Prediksi Model (09 Des 2026)** | **Rp 3.964** (+0,10%) | Rentang toleransi ($\pm$ MAE uji): Rp 3.890 – Rp 4.038 |
| **Close Aktual (09 Des 2026)** | **Rp 3.930** (-0,76%) | Data resmi Yahoo Finance (`BMRI.JK`) |
| **Galat Absolut / APE** | **Rp 34 / 0,87%** | Harga aktual berada di dalam rentang estimasi uji |

---

## 👤 Penulis

* **Nama:** Muhammad Afandi Hilmi Nurudin
* **NIM:** 12010223140020
* **Program Studi:** S1 Bisnis Digital, Fakultas Ekonomika dan Bisnis, Universitas Diponegoro
* **Mata Kuliah:** Praktikum / Lab Fintech (2026)
