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

## 💻 Kode Sumber Lengkap (`app.py`)

```python
"""
Dashboard Prediksi Harga Saham - Random Forest (Gradio)
Saham default: BBCA, BMRI, BBRI (IDX) | Data: 5 tahun terakhir

Sumber data:
 1) Yahoo Finance (otomatis, via yfinance)  -> ticker XXXX.JK
 2) Upload CSV hasil download "Data Historis" dari id.investing.com
    (investing.com tidak menyediakan API publik & memblokir scraping,
     jadi cara resminya: buka halaman saham > Data Historis > Unduh Data)

Lokal : pip install -r requirements.txt && python app.py
Colab : pakai notebook dashboard_saham_colab.ipynb
"""
import re
from datetime import date, timedelta
from functools import lru_cache

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

STOCKS = {
    "BBCA": "Bank Central Asia (BBCA)",
    "BMRI": "Bank Mandiri (BMRI)",
    "BBRI": "Bank Rakyat Indonesia (BBRI)",
}
YEARS = 5


# ------------------------------------------------------------------ DATA
@lru_cache(maxsize=8)
def fetch_yahoo(code: str) -> pd.DataFrame:
    import yfinance as yf

    end = date.today()
    start = end - timedelta(days=365 * YEARS + 5)
    df = yf.download(
        f"{code}.JK", start=start, end=end, auto_adjust=False, progress=False
    )
    if df.empty:
        raise ValueError(f"Data Yahoo Finance untuk {code} kosong.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.sort_index()


def _num(s: pd.Series) -> pd.Series:
    """Parse angka format Indonesia (1.234,56) atau Inggris (1,234.56)."""
    s = s.astype(str).str.strip()
    out = []
    for v in s:
        if re.search(r",\d{1,2}$", v) and "." in v or re.fullmatch(r"[\d.]*,\d+", v):
            v = v.replace(".", "").replace(",", ".")
        else:
            v = v.replace(",", "")
        out.append(v)
    return pd.to_numeric(pd.Series(out, index=s.index), errors="coerce")


def _vol(s: pd.Series) -> pd.Series:
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
    res = []
    for v in s.astype(str).str.strip():
        m = re.fullmatch(r"([\d.,]+)\s*([KMBT]?)", v.upper())
        if not m:
            res.append(np.nan)
            continue
        num, suf = m.groups()
        if "," in num and "." in num:
            num = num.replace(".", "").replace(",", ".")
        elif "," in num:
            num = num.replace(",", ".")
        res.append(float(num) * mult.get(suf, 1))
    return pd.Series(res, index=s.index)


def parse_investing_csv(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    raw.columns = [c.strip().strip('"') for c in raw.columns]
    cmap = {
        "Tanggal": "Date",
        "Date": "Date",
        "Terakhir": "Close",
        "Price": "Close",
        "Close": "Close",
        "Pembukaan": "Open",
        "Open": "Open",
        "Tertinggi": "High",
        "High": "High",
        "Terendah": "Low",
        "Low": "Low",
        "Vol.": "Volume",
        "Volume": "Volume",
    }
    raw = raw.rename(columns={c: cmap[c] for c in raw.columns if c in cmap})
    need = {"Date", "Close"}
    if not need.issubset(raw.columns):
        raise ValueError(
            "Kolom CSV tidak dikenali. Gunakan file 'Data Historis' "
            "dari investing.com (Tanggal, Terakhir, Pembukaan, ...)."
        )
    df = pd.DataFrame(
        {"Date": pd.to_datetime(raw["Date"], dayfirst=True, errors="coerce")}
    )
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = _num(raw[c]) if c in raw else np.nan
    df["Volume"] = _vol(raw["Volume"]) if "Volume" in raw else np.nan
    df = df.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
    df["Volume"] = df["Volume"].fillna(df["Volume"].median()).fillna(0)
    cutoff = df.index.max() - pd.DateOffset(years=YEARS)
    return df[df.index >= cutoff]


def get_data(code: str, source: str, file) -> pd.DataFrame:
    if source.startswith("Upload"):
        if file is None:
            raise ValueError(
                f"Upload CSV history 5 tahun terakhir untuk {code} terlebih dahulu."
            )
        path = file if isinstance(file, str) else file.name
        return parse_investing_csv(path)
    return fetch_yahoo(code)


# -------------------------------------------------------------- FEATURES
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    r = c.pct_change()
    for k in (1, 2, 3, 4, 5):
        f[f"ret_lag{k}"] = r.shift(k - 1)
    for k in (10, 20):
        f[f"ret_{k}d"] = c.pct_change(k)
    for w in (5, 10, 20, 50):
        f[f"close_sma{w}"] = c / c.rolling(w).mean() - 1
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    f["macd"] = (ema12 - ema26) / c
    d = c.diff()
    up, dn = d.clip(lower=0).rolling(14).mean(), (-d.clip(upper=0)).rolling(14).mean()
    f["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    f["vol_20d"] = r.rolling(20).std()
    f["volume_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


def train_and_forecast(df, n_trees, max_depth, test_pct, horizon):
    feats = make_features(df)
    target = df["Close"].shift(-1) / df["Close"] - 1  # return hari berikutnya
    data = feats.assign(y=target).dropna()
    X, y = data.drop(columns="y"), data["y"]

    split = int(len(data) * (1 - test_pct / 100))
    Xtr, Xte, ytr, yte = (
        X.iloc[:split],
        X.iloc[split:],
        y.iloc[:split],
        y.iloc[split:],
    )

    rf = RandomForestRegressor(
        n_estimators=int(n_trees),
        max_depth=int(max_depth) or None,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    )
    rf.fit(Xtr, ytr)

    close_te = df["Close"].loc[Xte.index]
    pred_price = close_te * (1 + rf.predict(Xte))
    actual_next = close_te * (1 + yte)  # harga penutupan esok hari
    naive = close_te  # baseline: harga besok = hari ini

    def mape(a, p):
        return float(np.mean(np.abs((a - p) / a)) * 100)

    metrics = {
        "MAE (Rp)": mean_absolute_error(actual_next, pred_price),
        "RMSE (Rp)": float(np.sqrt(mean_squared_error(actual_next, pred_price))),
        "MAPE (%)": mape(actual_next, pred_price),
        "R² (harga)": r2_score(actual_next, pred_price),
        "Akurasi arah (%)": float(
            np.mean(np.sign(rf.predict(Xte)) == np.sign(yte)) * 100
        ),
        "MAPE baseline naive (%)": mape(actual_next, naive),
    }

    # Prediksi rekursif ke depan
    ext = df[["Close", "Volume"]].copy()
    vol_fill = float(df["Volume"].tail(20).median())
    future_dates = pd.bdate_range(
        df.index[-1] + pd.Timedelta(days=1), periods=int(horizon)
    )
    fc = []
    for dt in future_dates:
        x_last = make_features(ext).iloc[[-1]][X.columns]
        r_hat = float(rf.predict(x_last)[0])
        new_close = float(ext["Close"].iloc[-1]) * (1 + r_hat)
        ext.loc[dt] = [new_close, vol_fill]
        fc.append(new_close)
    forecast = pd.Series(fc, index=future_dates)

    # Interval kasar dari sebaran prediksi pohon + residu uji
    resid_std = float(np.std(actual_next - pred_price))
    band = resid_std * np.sqrt(np.arange(1, len(fc) + 1))
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
    return dict(
        metrics=metrics,
        close_te=close_te,
        pred_price=pred_price,
        actual_next=actual_next,
        forecast=forecast,
        band=band,
        imp=imp,
        split_date=Xte.index[0],
    )


def predict_tomorrow(df, n_trees=300, max_depth=10):
    """Latih di SEMUA data, prediksi harga penutupan hari bursa berikutnya."""
    feats = make_features(df)
    target = df["Close"].shift(-1) / df["Close"] - 1
    data = feats.assign(y=target).dropna()
    X, y = data.drop(columns="y"), data["y"]
    rf = RandomForestRegressor(
        n_estimators=int(n_trees),
        max_depth=int(max_depth) or None,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=42,
    ).fit(X, y)
    x_last = feats.iloc[[-1]][X.columns]
    r_hat = float(rf.predict(x_last)[0])
    last = float(df["Close"].iloc[-1])
    # galat tipikal dari evaluasi data uji (MAE) sebagai rentang
    mae = train_and_forecast(df, n_trees, max_depth, 20, 1)["metrics"]["MAE (Rp)"]
    next_day = pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=1)[0]
    return dict(
        last=last,
        last_date=df.index[-1],
        next_day=next_day,
        pred=last * (1 + r_hat),
        mae=mae,
    )


def on_tomorrow(code, source, f1, f2, f3, n_trees, max_depth):
    files = dict(zip(STOCKS, (f1, f2, f3)))
    codes = list(STOCKS) if code == "Semua saham" else [code]
    rows, md = [], ""
    for c in codes:
        try:
            df = get_data(c, source, files[c])
            if len(df) < 200:
                raise ValueError("Data terlalu sedikit (<200 baris).")
            r = predict_tomorrow(df, n_trees, max_depth)
        except Exception as e:
            raise gr.Error(f"{c}: {e}")
        chg = (r["pred"] / r["last"] - 1) * 100
        arrow = "🔼" if chg >= 0 else "🔽"
        md += (
            f"### {c} — prediksi penutupan {r['next_day']:%A, %d %B %Y}\n"
            f"## Rp {r['pred']:,.0f} {arrow} ({chg:+.2f}%)\n"
            f"Harga penutupan terakhir ({r['last_date']:%d %b %Y}): Rp {r['last']:,.0f}  \n"
            f"Perkiraan rentang (± MAE data uji): Rp {r['pred']-r['mae']:,.0f} – Rp {r['pred']+r['mae']:,.0f}\n\n"
        )
        rows.append(
            {
                "Saham": c,
                "Tanggal prediksi": f"{r['next_day']:%Y-%m-%d}",
                "Close terakhir (Rp)": round(r["last"]),
                "Prediksi besok (Rp)": round(r["pred"]),
                "Perubahan (%)": round(chg, 2),
            }
        )
    md += "_Perkiraan model, bukan saran investasi. Hari libur bursa tidak diperhitungkan._"
    return md, pd.DataFrame(rows)


# ----------------------------------------------------------------- PLOTS
def fig_overview(dfs: dict) -> go.Figure:
    fig = go.Figure()
    for code, df in dfs.items():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"] / df["Close"].iloc[0] * 100,
                name=code,
                mode="lines",
            )
        )
    fig.update_layout(
        title="Kinerja relatif 5 tahun (awal periode = 100)",
        template="plotly_white",
        hovermode="x unified",
        height=450,
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def fig_candle(df: pd.DataFrame, code: str) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.75, 0.25],
        vertical_spacing=0.03,
    )
    if df[["Open", "High", "Low"]].notna().all().all():
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=code,
            ),
            1,
            1,
        )
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name=code), 1, 1)
    for w in (20, 50):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"].rolling(w).mean(),
                name=f"SMA{w}",
                line=dict(width=1.2),
            ),
            1,
            1,
        )
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color="#9aa5b1"),
        2,
        1,
    )
    fig.update_layout(
        title=f"{STOCKS[code]} — harga & volume",
        template="plotly_white",
        xaxis_rangeslider_visible=False,
        height=550,
        legend=dict(orientation="h", y=1.06),
    )
    return fig


def fig_prediction(df, res, code) -> go.Figure:
    fig = go.Figure()
    hist = df["Close"].iloc[-250:]
    fig.add_trace(
        go.Scatter(
            x=hist.index, y=hist, name="Harga aktual", line=dict(color="#1f77b4")
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res["pred_price"].index[-250:],
            y=res["pred_price"].iloc[-250:],
            name="Prediksi (data uji)",
            line=dict(color="#ff7f0e", dash="dot"),
        )
    )
    fc, band = res["forecast"], res["band"]
    fig.add_trace(
        go.Scatter(
            x=list(fc.index) + list(fc.index[::-1]),
            y=list(fc + band) + list((fc - band)[::-1]),
            fill="toself",
            fillcolor="rgba(44,160,44,0.15)",
            line=dict(width=0),
            name="Rentang ±1σ",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[df.index[-1]] + list(fc.index),
            y=[df["Close"].iloc[-1]] + list(fc),
            name="Forecast",
            line=dict(color="#2ca02c", width=2.5),
        )
    )
    fig.update_layout(
        title=f"{code}: aktual vs prediksi & forecast",
        hovermode="x unified",
        template="plotly_white",
        height=520,
        yaxis_title="Harga (Rp)",
        legend=dict(orientation="h", y=1.08),
    )
    return fig


def fig_importance(imp: pd.Series) -> go.Figure:
    fig = go.Figure(
        go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#4c78a8")
    )
    fig.update_layout(title="Feature importance", template="plotly_white", height=450)
    return fig


# -------------------------------------------------------------- CALLBACKS
def load_all(source, f1, f2, f3):
    files = dict(zip(STOCKS, (f1, f2, f3)))
    try:
        return {c: get_data(c, source, files[c]) for c in STOCKS}
    except Exception as e:
        raise gr.Error(str(e))


def on_load(source, f1, f2, f3):
    dfs = load_all(source, f1, f2, f3)
    rows = []
    for c, df in dfs.items():
        ret = df["Close"].iloc[-1] / df["Close"].iloc[0] - 1
        dret = df["Close"].pct_change().dropna()
        rows.append(
            {
                "Saham": c,
                "Periode": f"{df.index[0]:%d %b %Y} – {df.index[-1]:%d %b %Y}",
                "Jumlah data": len(df),
                "Harga terakhir": round(df["Close"].iloc[-1], 0),
                "Return periode (%)": round(ret * 100, 1),
                "Volatilitas tahunan (%)": round(dret.std() * np.sqrt(245) * 100, 1),
                "Tertinggi": round(
                    df["High"].max() if df["High"].notna().any() else df["Close"].max(),
                    0,
                ),
                "Terendah": round(
                    df["Low"].min() if df["Low"].notna().any() else df["Close"].min(),
                    0,
                ),
            }
        )
    return pd.DataFrame(rows), fig_overview(dfs)


def on_predict(code, source, f1, f2, f3, n_trees, max_depth, test_pct, horizon):
    files = dict(zip(STOCKS, (f1, f2, f3)))
    try:
        df = get_data(code, source, files[code])
        if len(df) < 200:
            raise ValueError("Data terlalu sedikit (<200 baris).")
        res = train_and_forecast(df, n_trees, max_depth, test_pct, horizon)
    except Exception as e:
        raise gr.Error(str(e))
    m = pd.DataFrame(
        {
            "Metrik": list(res["metrics"]),
            "Nilai": [round(v, 3) for v in res["metrics"].values()],
        }
    )
    fc = res["forecast"]
    last = df["Close"].iloc[-1]
    table = pd.DataFrame(
        {
            "Tanggal": fc.index.strftime("%Y-%m-%d"),
            "Prediksi Close (Rp)": fc.round(0).values,
            "Perubahan vs terakhir (%)": ((fc / last - 1) * 100).round(2).values,
        }
    )
    return (
        fig_candle(df, code),
        fig_prediction(df, res, code),
        m,
        table,
        fig_importance(res["imp"]),
    )


# -------------------------------------------------------------------- UI
with gr.Blocks(title="Prediksi Saham — Random Forest") as demo:
    gr.Markdown(
        "# 📈 Dashboard Prediksi Harga Saham (Random Forest)\n"
        "3 saham IDX · data historis 5 tahun · model memprediksi *return* harian "
        "lalu dikonversi ke harga. **Bukan saran investasi.**"
    )

    with gr.Row():
        source = gr.Radio(
            ["Yahoo Finance (otomatis)", "Upload CSV history 5 tahun terakhir"],
            value="Yahoo Finance (otomatis)",
            label="Sumber data",
        )
    with gr.Row(visible=False) as upload_row:
        u1 = gr.File(label="CSV history 5 tahun BBCA", file_types=[".csv"])
        u2 = gr.File(label="CSV history 5 tahun BMRI", file_types=[".csv"])
        u3 = gr.File(label="CSV history 5 tahun BBRI", file_types=[".csv"])
    source.change(
        lambda s: gr.update(visible=s.startswith("Upload")), source, upload_row
    )

    with gr.Tab("Prediksi Besok"):
        with gr.Row():
            t_stock = gr.Dropdown(
                list(STOCKS) + ["Semua saham"], value="BMRI", label="Saham"
            )
            t_trees = gr.Slider(50, 600, value=300, step=50, label="Jumlah pohon")
            t_depth = gr.Slider(
                0, 30, value=10, step=1, label="Max depth (0 = tanpa batas)"
            )
        btn_tom = gr.Button("Prediksi harga besok", variant="primary")
        out_md = gr.Markdown()
        out_tbl = gr.Dataframe(label="Ringkasan")
        btn_tom.click(
            on_tomorrow,
            [t_stock, source, u1, u2, u3, t_trees, t_depth],
            [out_md, out_tbl],
        )

    with gr.Tab("Ringkasan"):
        btn_load = gr.Button("Muat data 3 saham", variant="primary")
        tbl_sum = gr.Dataframe(label="Ringkasan")
        plt_over = gr.Plot()
        btn_load.click(on_load, [source, u1, u2, u3], [tbl_sum, plt_over])

if __name__ == "__main__":
    # share=True -> link publik (wajib di Google Colab); debug=True -> log error tampil di sel
    demo.queue().launch(share=True, debug=True)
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