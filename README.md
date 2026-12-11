# DepoSight — Prediksi Keputusan Nasabah Berlangganan Deposito Berjangka (CRISP-DM)

Proyek Data Mining end-to-end berbasis metodologi **CRISP-DM (*Cross-Industry Standard Process for Data Mining*)** untuk memprediksi keputusan nasabah dalam berlangganan deposito berjangka pada **UCI Bank Marketing Dataset (`bank-full.csv`, 45.211 baris)** sekaligus menyajikan analisis faktor penentu pra-kampanye dan aplikasi web interaktif menggunakan **Streamlit**.

**Peneliti:** Muhammad Nafis Fadhil (`A11.2024.15837`)  
**Rujukan:** [Proposal Penelitian UTS - Prediksi Keputusan Nasabah Berlangganan Deposito Berjangka.md](Proposal%20Penelitian%20UTS%20-%20Prediksi%20Keputusan%20Nasabah%20Berlangganan%20Deposito%20Berjangka.md)

---

## Pemetaan 6 Fase CRISP-DM

| Fase CRISP-DM | Implementasi Modul / Halaman | Ringkasan Teknis |
| :--- | :--- | :--- |
| **1. Business Understanding** | `ui/page_beranda.py` | Isolasi model pra-kampanye (tanpa bias variabel `duration`), efisiensi biaya telemarketing, dan metrik target Recall/F1 kelas minoritas (`11,7%` `yes`). |
| **2. Data Understanding** | `src/data_understanding.py` & `ui/page_dataset.py` | Audit kualitas data (`45.211` baris, `0` NaN, `"unknown"` eksplisit, `pdays=-1` vs `previous=0`, `3.766` saldo negatif) dan visualisasi EDA interaktif. |
| **3. Data Preparation** | `src/data_preparation.py` | *Binary Label Encoding* (`default`, `housing`, `loan`, `y`), *One-Hot Encoding* (`job`, `marital`, `education`, `contact`, `month`, `poutcome`), tanpa scaling numerik, dan *Stratified Split* 80:20 (`36.168` train / `9.043` test). |
| **4. Modeling** | `src/modeling.py` & `ui/page_model.py` | Eksperimen 4 model inti (**1A** Decision Tree & **1B** Random Forest tanpa `duration`; **2A** & **2B** dengan `duration`) dengan `class_weight='balanced'` dan seleksi hyperparameter. |
| **5. Evaluation** | `src/evaluation.py` & `ui/page_model.py` | Evaluasi *Confusion Matrix*, *Accuracy, Precision, Recall, F1-Score, ROC-AUC*, pergeseran *Feature Importance*, ekstraksi aturan *IF-THEN*, dan cek *overfitting*. |
| **6. Deployment** | `app.py`, `ui/page_prediksi.py`, `ui/page_ai_studio.py` | Simulator nasabah real-time + *Local XAI*, *Batch Lead Scoring* CSV (Tier A/B/C), serta **AI Insight Studio** kontekstual. |

---

## Struktur Proyek

```text
project-bank-marketing/
├── app.py                              # Entry point aplikasi web Streamlit DepoSight
├── train.py                            # CLI untuk melatih ulang seluruh pipeline CRISP-DM
├── datasets/bank/bank-full.csv         # Dataset UCI Bank Marketing (45.211 × 17)
├── src/                                # Core CRISP-DM pipeline (understanding, prep, modeling, eval, AI)
├── ui/                                 # 5 halaman antarmuka Streamlit bergaya editorial modern
├── notebooks/CRISP_DM_Bank_Marketing.ipynb  # Notebook Jupyter reproducible (6 fase CRISP-DM)
├── artifacts/                          # Model terlatih (.joblib) & hasil evaluasi (.json)
└── tests/test_pipeline.py              # Pengujian otomatis pipeline & target proposal
```

---

## Cara Menjalankan

### 1. Instalasi Lingkungan
```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

### 2. Menjalankan Pipeline Training CRISP-DM
```bash
.venv/bin/python train.py
```

### 3. Menjalankan Aplikasi Web Streamlit
```bash
.venv/bin/streamlit run app.py
```

### 4. Menjalankan Pengujian Otomatis
```bash
.venv/bin/pytest -v tests/test_pipeline.py
```

### 5. Deploy ke Streamlit Community Cloud
1. Push repositori ini ke GitHub (`requirements.txt`, `app.py`, `.streamlit/config.toml`, `artifacts/`, dan `datasets/`).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori & branch `main`, lalu atur **Main file path** ke `app.py` dan **Python version** ke `3.13`.
