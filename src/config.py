"""Konfigurasi global, metadata proposal, palet tema, dan pemetaan fitur DepoSight."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "datasets" / "bank" / "bank-full.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "models_bundle.joblib"
RESULTS_PATH = ARTIFACTS_DIR / "results.json"
EDA_CACHE_PATH = ARTIFACTS_DIR / "eda_cache.json"

APP_NAME = "DepoSight"
APP_SUBTITLE = "DepoSight Predictive Engine · CRISP-DM v1.0"
RESEARCHER_NAME = "Muhammad Nafis Fadhil"
RESEARCHER_NIM = "A11.2024.15837"
COURSE_CONTEXT = "Riset Data Mining Akademis & Perbankan"

RANDOM_STATE = 42
TEST_SIZE = 0.20

TARGET_COL = "y"
BINARY_COLS = ["default", "housing", "loan"]
NOMINAL_COLS = ["job", "marital", "education", "contact", "month", "poutcome"]
NUMERIC_COLS_NO_DURATION = ["age", "balance", "day", "campaign", "pdays", "previous"]
NUMERIC_COLS_WITH_DURATION = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous",
]

FEATURES_SCENARIO_1 = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]
FEATURES_SCENARIO_2 = FEATURES_SCENARIO_1[:11] + ["duration"] + FEATURES_SCENARIO_1[11:]

FEATURE_LABELS_ID = {
    "age": "Usia Nasabah (Tahun)",
    "job": "Jenis Pekerjaan",
    "marital": "Status Pernikahan",
    "education": "Pendidikan Terakhir",
    "default": "Riwayat Kredit Macet",
    "balance": "Saldo Tahunan (€)",
    "housing": "Pinjaman KPR (Housing)",
    "loan": "Pinjaman Pribadi (Loan)",
    "contact": "Saluran Komunikasi",
    "day": "Tanggal Kontak Terakhir",
    "month": "Bulan Kontak",
    "duration": "Durasi Panggilan (Detik)",
    "campaign": "Frekuensi Kontak Kampanye Ini",
    "pdays": "Jeda Hari Kampanye Lalu",
    "previous": "Kontak Kampanye Sebelumnya",
    "poutcome": "Hasil Kampanye Sebelumnya",
}

FEATURE_GROUPS = {
    "Demografi": ["age", "job", "marital", "education"],
    "Kondisi Keuangan": ["balance", "housing", "loan", "default"],
    "Kontak Pemasaran": ["contact", "month", "day", "duration"],
    "Riwayat Kampanye": ["poutcome", "campaign", "previous", "pdays"],
}

CATEGORY_OPTIONS = {
    "job": [
        "admin.",
        "blue-collar",
        "entrepreneur",
        "housemaid",
        "management",
        "retired",
        "self-employed",
        "services",
        "student",
        "technician",
        "unemployed",
        "unknown",
    ],
    "marital": ["married", "single", "divorced"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"],
    "housing": ["no", "yes"],
    "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": [
        "jan",
        "feb",
        "mar",
        "apr",
        "may",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
    ],
    "poutcome": ["unknown", "failure", "other", "success"],
}

MONTH_ORDER = [
    "jan",
    "feb",
    "mar",
    "apr",
    "may",
    "jun",
    "jul",
    "aug",
    "sep",
    "oct",
    "nov",
    "dec",
]

PALETTE = {
    "bg_canvas": "#F8FAFC",
    "bg_card": "#FFFFFF",
    "primary": "#1E40AF",
    "primary_light": "#DBEAFE",
    "accent": "#0284C7",
    "teal": "#0D9488",
    "teal_soft": "#CCFBF1",
    "amber": "#D97706",
    "amber_soft": "#FEF3C7",
    "coral": "#DC2626",
    "coral_soft": "#FEE2E2",
    "text_dark": "#0F172A",
    "text_muted": "#475569",
    "border": "#E2E8F0",
}

EXPERIMENT_META = {
    "1B": {
        "code": "1B",
        "title": "Random Forest (Pra-Kampanye)",
        "subtitle": "15 atribut tanpa duration · Model Utama",
        "algorithm": "Random Forest",
        "scenario": "Tanpa duration",
        "badge": "🏆 JUARA UTAMA",
        "is_champion": True,
        "description": "Ensemble bagging pohon keputusan pada fitur pra-kampanye untuk memaksimalkan Recall & stabilitas peringkat faktor.",
    },
    "1A": {
        "code": "1A",
        "title": "Decision Tree (Pra-Kampanye)",
        "subtitle": "15 atribut tanpa duration · White-Box",
        "algorithm": "Decision Tree (CART)",
        "scenario": "Tanpa duration",
        "badge": "#2 · ATURAN BISNIS",
        "is_champion": False,
        "description": "Pohon keputusan tunggal untuk mengekstrak aturan logika IF-THEN yang mudah dipahami tim telemarketing.",
    },
    "2B": {
        "code": "2B",
        "title": "Random Forest (Dengan duration)",
        "subtitle": "16 atribut dengan duration · Benchmark",
        "algorithm": "Random Forest",
        "scenario": "Dengan duration",
        "badge": "#3 · BENCHMARK",
        "is_champion": False,
        "description": "Model pembanding pasca-panggilan untuk mengukur seberapa besar dominasi variabel duration menggeser fitur profil.",
    },
    "2A": {
        "code": "2A",
        "title": "Decision Tree (Dengan duration)",
        "subtitle": "16 atribut dengan duration · Benchmark",
        "algorithm": "Decision Tree (CART)",
        "scenario": "Dengan duration",
        "badge": "#4 · BENCHMARK",
        "is_champion": False,
        "description": "Pohon pembanding yang mengamati perpindahan simpul akar (root node) ke durasi panggilan saat duration disertakan.",
    },
}

PRESET_PROFILES = {
    "potensial": {
        "label": "🛡️ Profil Potensial",
        "age": 42,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 3450,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 14,
        "month": "oct",
        "duration": 420,
        "campaign": 1,
        "pdays": 92,
        "previous": 2,
        "poutcome": "success",
    },
    "berisiko": {
        "label": "⚠️ Profil Risiko Menolak",
        "age": 34,
        "job": "blue-collar",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": -120,
        "housing": "yes",
        "loan": "yes",
        "contact": "unknown",
        "day": 18,
        "month": "may",
        "duration": 95,
        "campaign": 5,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    },
    "tengah": {
        "label": "📋 Profil Rata-Rata",
        "age": 39,
        "job": "technician",
        "marital": "married",
        "education": "secondary",
        "default": "no",
        "balance": 450,
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "day": 16,
        "month": "aug",
        "duration": 180,
        "campaign": 2,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    },
}
