"""Engine AI Studio untuk DepoSight: Analis Lokal Berbasis Konteks Aktual + Opsi LLM Eksternal."""

from __future__ import annotations

import json
import time
from typing import Any, Generator

import requests


def build_system_context(
    results: dict[str, Any],
    eda: dict[str, Any],
    last_prediction: dict[str, Any] | None = None,
) -> str:
    """Menyusun ringkasan konteks faktual dataset, metrik model, dan prediksi terakhir."""
    audit = eda["audit"]
    exps = results["experiments"]
    e1b = exps["1B"]
    e1a = exps["1A"]
    e2b = exps["2B"]
    e2a = exps["2A"]

    top5_1b = ", ".join(
        f"{f['feature']} ({f['importance_pct']}%)" for f in e1b["feature_importance"]["aggregated"][:5]
    )
    top5_2b = ", ".join(
        f"{f['feature']} ({f['importance_pct']}%)" for f in e2b["feature_importance"]["aggregated"][:5]
    )

    pred_block = "Belum ada simulasi prediksi nasabah pada sesi ini."
    if last_prediction:
        p_factors = ", ".join(
            f"{f['feature']}={f['value']} ({f['signed_contrib_pct']:+.1f}%)"
            for f in last_prediction.get("top_factors", [])[:4]
        )
        pred_block = (
            f"Prediksi terakhir: y={last_prediction['prediction'].upper()} "
            f"(probabilitas YES {last_prediction['prob_yes']}%, "
            f"tier: {last_prediction['priority_tier']}). Faktor dominan: {p_factors}."
        )

    return (
        "Anda adalah DepoSight Analyst — asisten Data Mining XAI untuk proyek CRISP-DM "
        "Prediksi Keputusan Nasabah Deposito Berjangka (UCI Bank Marketing, Muhammad Nafis Fadhil / A11.2024.15837).\n"
        f"Dataset: {audit['total_rows']} baris, {audit['total_cols']} kolom, "
        f"kelas YES={audit['yes_count']} ({audit['yes_pct']}%), NO={audit['no_count']} ({audit['no_pct']}%).\n"
        f"Model Utama 1B (RF Tanpa duration): Recall={e1b['metrics']['recall']}%, "
        f"Precision={e1b['metrics']['precision']}%, F1={e1b['metrics']['f1_score']}%, "
        f"Accuracy={e1b['metrics']['accuracy']}%, ROC-AUC={e1b['metrics']['roc_auc']}%. "
        f"Top-5 Fitur 1B: {top5_1b}.\n"
        f"Model 1A (DT Tanpa duration): Recall={e1a['metrics']['recall']}%, "
        f"F1={e1a['metrics']['f1_score']}%, Accuracy={e1a['metrics']['accuracy']}%.\n"
        f"Model Benchmark 2B (RF Dengan duration): Recall={e2b['metrics']['recall']}%, "
        f"F1={e2b['metrics']['f1_score']}%, Accuracy={e2b['metrics']['accuracy']}%, "
        f"ROC-AUC={e2b['metrics']['roc_auc']}%. Top-5 Fitur 2B: {top5_2b}.\n"
        f"Model Benchmark 2A (DT Dengan duration): Recall={e2a['metrics']['recall']}%, "
        f"F1={e2a['metrics']['f1_score']}%.\n"
        f"{pred_block}\n"
        "Jawab ringkas, terstruktur, dalam Bahasa Indonesia yang akurat terhadap angka di atas."
    )


def generate_grounded_local_response(
    question: str,
    results: dict[str, Any],
    eda: dict[str, Any],
    last_prediction: dict[str, Any] | None = None,
) -> str:
    """Menjawab pertanyaan berbasis data nyata dari artefak CRISP-DM tanpa API eksternal."""
    q = question.lower().strip()
    audit = eda["audit"]
    exps = results["experiments"]
    e1b, e1a, e2b, e2a = exps["1B"], exps["1A"], exps["2B"], exps["2A"]
    fi_1b = e1b["feature_importance"]["aggregated"]
    fi_2b = e2b["feature_importance"]["aggregated"]

    # 1. Pertanyaan tentang prediksi terakhir (XAI)
    if any(k in q for k in ["prediksi terakhir", "mengapa prediksi", "nasabah ini", "profil tadi", "xai"]):
        if not last_prediction:
            return (
                "Belum ada profil nasabah yang dijalankan di tab **Prediksi** pada sesi ini.\n\n"
                "Silakan buka tab **Prediksi**, pilih salah satu preset cepat (misalnya **🛡️ Profil Potensial**) "
                "atau ubah slider profil nasabah, lalu kembali ke sini dan tanyakan lagi agar saya bisa merunut "
                "faktor pendorong dan penahan spesifiknya."
            )
        status = "BERLANGGANAN (YES)" if last_prediction["prediction"] == "yes" else "TIDAK BERLANGGANAN (NO)"
        lines = [
            f"### Analisis XAI Prediksi Terakhir: **{status}**",
            f"- **Probabilitas Berlangganan (`yes`):** `{last_prediction['prob_yes']}%` | **Prioritas:** `{last_prediction['priority_tier']}`",
            "",
            "**Rincian Faktor Penentu (Kontribusi Jalur Pohon):**",
        ]
        for idx, f in enumerate(last_prediction.get("top_factors", [])[:5], start=1):
            sign = "+" if f["signed_contrib_pct"] >= 0 else ""
            lines.append(
                f"{idx}. **{f['label']} (`{f['feature']} = {f['value']}`)** → `{sign}{f['signed_contrib_pct']}%` "
                f"({f['direction']}, {f['comparison']})"
            )
        rule = last_prediction.get("matched_rule_1a")
        if rule:
            lines.append("")
            lines.append(
                f"**Jejak Aturan Pohon Keputusan (Model 1A):**\n> `{rule['rule_text']}`\n"
                f"*(Probabilitas leaf YES: **{rule['leaf_prob_yes_pct']}%**, dukungan {rule['leaf_samples']:,} data latih)*"
            )
        return "\n".join(lines)

    # 2. Pertanyaan tentang dampak atribut duration / Skenario 1 vs 2
    if any(k in q for k in ["duration", "durasi", "skenario", "bias", "pra-kampanye", "leakage"]):
        top_dur_2b = fi_2b[0]
        top3_1b = ", ".join(f"**{f['feature']}** ({f['importance_pct']}%)" for f in fi_1b[:3])
        return (
            "### Analisis Pergeseran Faktor: Tanpa `duration` (Skenario 1) vs Dengan `duration` (Skenario 2)\n\n"
            "Mengeluarkan atribut `duration` pada Model Utama sangat krusial karena durasi panggilan telepon baru "
            "diketahui *setelah* telepon selesai—sehingga tidak tersedia saat bank menyusun daftar panggilan.\n\n"
            f"1. **Dominasi di Skenario 2 (Dengan `duration`):** Pada Random Forest `2B`, atribut **`{top_dur_2b['feature']}`** "
            f"mendominasi hingga **`{top_dur_2b['importance_pct']}%`** dari total *Gini Importance*, mendorong Recall menjadi "
            f"**`{e2b['metrics']['recall']}%`** dan F1-Score **`{e2b['metrics']['f1_score']}%`**.\n"
            f"2. **Realitas Pra-Kampanye di Skenario 1 (Tanpa `duration`):** Ketika `duration` dilepas pada Model Utama `1B`, "
            f"karakteristik asli nasabah muncul ke permukaan: {top3_1b}. Model `1B` tetap mampu menangkap "
            f"**`{e1b['metrics']['recall']}%` Recall** calon deposan aktual (ROC-AUC **`{e1b['metrics']['roc_auc']}%`**) "
            "sebelum satu panggilan pun dilakukan."
        )

    # 3. Pertanyaan tentang faktor penentu utama
    if any(k in q for k in ["faktor", "penting", "penentu", "feature importance", "fitur"]):
        top6 = "\n".join(
            f"{i}. **{f['label']} (`{f['feature']}`)** — `{f['importance_pct']}%`"
            for i, f in enumerate(fi_1b[:6], start=1)
        )
        top_1a = ", ".join(f"`{f['feature']}` ({f['importance_pct']}%)" for f in e1a["feature_importance"]["aggregated"][:3])
        return (
            "### Top-6 Faktor Penentu Keputusan Deposito (Pra-Kampanye / Model 1B)\n\n"
            f"{top6}\n\n"
            f"**Konsistensi Lintas Algoritma:** Pada pohon keputusan `1A`, simpul akar dan cabang teratas juga "
            f"ditempati oleh {top_1a}. Artinya, keberhasilan kampanye sebelumnya (`poutcome`), waktu penawaran (`month`), "
            "dan kondisi likuiditas/beban cicilan nasabah (`balance`, `housing`) konsisten menjadi penentu paling kuat."
        )

    # 4. Pertanyaan perbandingan algoritma Decision Tree vs Random Forest & Metrik
    if any(k in q for k in ["banding", "decision tree", "random forest", "metrik", "akurasi", "recall", "f1"]):
        return (
            "### Komparasi Kinerja: Decision Tree (1A) vs Random Forest (1B) pada Skenario Pra-Kampanye\n\n"
            f"| Model | Accuracy | Precision (YES) | Recall (YES) | F1-Score (YES) | ROC-AUC |\n"
            f"| :--- | :---: | :---: | :---: | :---: | :---: |\n"
            f"| **1B · Random Forest** | `{e1b['metrics']['accuracy']}%` | `{e1b['metrics']['precision']}%` | "
            f"`{e1b['metrics']['recall']}%` | `{e1b['metrics']['f1_score']}%` | `{e1b['metrics']['roc_auc']}%` |\n"
            f"| **1A · Decision Tree** | `{e1a['metrics']['accuracy']}%` | `{e1a['metrics']['precision']}%` | "
            f"`{e1a['metrics']['recall']}%` | `{e1a['metrics']['f1_score']}%` | `{e1a['metrics']['roc_auc']}%` |\n\n"
            "**Kesimpulan:** Random Forest `1B` unggul dalam stabilitas generalisasi dan F1-Score/ROC-AUC karena meredam "
            "varians melalui agregasi banyak pohon (*bagging*). Sementara itu, Decision Tree `1A` memberikan nilai tambah "
            "berupa aturan logika **IF-THEN** eksplisit dengan kedalaman terkontrol "
            f"(`max_depth={e1a['best_params']['max_depth']}`) dan selisih train-test F1 hanya "
            f"`{e1a['metrics']['train_test_f1_gap']}%`."
        )

    # 5. Pertanyaan kualitas dataset & ketimpangan kelas
    if any(k in q for k in ["dataset", "kualitas", "unknown", "imbalance", "duplikat", "pdays", "uji"]):
        unk_txt = ", ".join(f"`{u['kolom']}` ({u['jumlah_unknown']:,} / {u['persentase']}%)" for u in audit["unknown_stats"])
        return (
            "### Ringkasan Audit Kualitas Dataset UCI Bank Marketing\n\n"
            f"- **Ukuran & Split:** `{audit['total_rows']:,}` baris × `{audit['total_cols']}` kolom → dibagi *stratified* 80:20 menjadi "
            f"`{results['split_info']['train_rows']:,}` data latih dan `{results['split_info']['test_rows']:,}` data uji.\n"
            f"- **Ketimpangan Kelas:** Kelas `yes` hanya `{audit['yes_count']:,}` (`{audit['yes_pct']}%`) vs `no` `{audit['no_count']:,}` (`{audit['no_pct']}%`, rasio `1 : {audit['imbalance_ratio']}`). "
            "Diatasi menggunakan `class_weight='balanced'` agar model tidak sekadar menebak mayoritas.\n"
            f"- **Label `'unknown'`:** Ditemukan pada {unk_txt}. Dipertahankan sebagai kategori eksplisit agar tidak membuang >80% data.\n"
            f"- **Integritas Khusus:** `{audit['missing_nan_total']}` sel NaN teknis, `{audit['full_duplicates']}` duplikat penuh 17 kolom, "
            f"`{audit['pdays_prev_mismatch']}` ketidakkonsistenan `pdays=-1` vs `previous=0`, serta `{audit['negative_balance_count']:,}` saldo negatif (*overdraft* sah)."
        )

    # 6. Strategi bisnis & rekomendasi telemarketing (default / SOP)
    top_yes_rule = e1a["decision_rules"]["top_yes_rules"][0] if e1a.get("decision_rules") else None
    rule_snippet = f"\n- **Contoh Aturan Emas 1A:** `{top_yes_rule['rule_text']}` (keyakinan `{top_yes_rule['prob_yes_pct']}%`)" if top_yes_rule else ""
    return (
        "### Rekomendasi Strategi Telemarketing Berbasis Hasil CRISP-DM\n\n"
        "1. **Lead Scoring Pra-Kampanye (Model 1B):** Sebelum panggilan dimulai, hitung skor probabilitas seluruh daftar nasabah "
        "menggunakan model **Random Forest 1B** dan prioritaskan nasabah **Tier A (≥ 65%)** dan **Tier B (45%–64%)**.\n"
        "2. **Segmentasi Berbasis Aturan (Model 1A):** Gunakan aturan pohon keputusan sebagai SOP penawaran agen:"
        f"{rule_snippet}\n"
        "3. **Optimasi Waktu & Saluran:** Jadwalkan kontak prioritas melalui saluran **`cellular`** dan perhatikan momentum musiman "
        "pada bulan-bulan konversi tinggi seperti Maret, September, Oktober, dan Desember, sambil membatasi pengulangan panggilan berlebihan (`campaign`).\n\n"
        "*Tip: Anda juga dapat menanyakan tentang faktor penentu, perbandingan 1A vs 1B, dampak atribut `duration`, kualitas dataset, atau penjelasan prediksi terakhir!*"
    )


def stream_text_tokens(text: str, delay: float = 0.008) -> Generator[str, None, None]:
    """Generator token demi token untuk efek streaming yang halus di Streamlit."""
    words = text.split(" ")
    for i, word in enumerate(words):
        yield word + (" " if i < len(words) - 1 else "")
        time.sleep(delay)


def query_external_llm(
    provider: str,
    api_key: str,
    model_name: str,
    system_prompt: str,
    messages: list[dict[str, str]],
    ollama_url: str = "http://localhost:11434/api/chat",
) -> str:
    """Memanggil API LLM eksternal opsional (Gemini / OpenAI / Ollama) dengan konteks CRISP-DM tertanam."""
    if provider == "OpenAI":
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model_name or "gpt-4o-mini",
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "temperature": 0.3,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    if provider == "Gemini":
        m_name = model_name or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m_name}:generateContent?key={api_key}"
        contents = [
            {
                "role": "user" if m["role"] == "user" else "model",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
        ]
        resp = requests.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.3},
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    if provider == "Ollama (Lokal)":
        resp = requests.post(
            ollama_url,
            json={
                "model": model_name or "llama3.1",
                "messages": [{"role": "system", "content": system_prompt}, *messages],
                "stream": False,
            },
            timeout=45,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]

    raise ValueError(f"Provider tidak dikenal: {provider}")
