"""Skrip CLI untuk menjalankan seluruh pipeline CRISP-DM dan menyimpan artefak model."""

from __future__ import annotations

from src.pipeline import run_full_crisp_dm_pipeline


def main() -> None:
    _, results, eda = run_full_crisp_dm_pipeline(verbose=True)
    audit = eda["audit"]
    print("\n=== RINGKASAN AUDIT DATASET ===")
    print(f"Total baris: {audit['total_rows']:,} | Kolom: {audit['total_cols']}")
    print(
        f"Target YES: {audit['yes_count']:,} ({audit['yes_pct']}%) | "
        f"Target NO: {audit['no_count']:,} ({audit['no_pct']}%)"
    )
    print(
        f"Split: Train={results['split_info']['train_rows']:,} | "
        f"Test={results['split_info']['test_rows']:,}"
    )

    print("\n=== RINGKASAN METRIK EKSPERIMEN (DATA UJI) ===")
    header = f"{'Kode':<5} {'Algoritma & Skenario':<36} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7} {'GapF1':>7}"
    print(header)
    print("-" * len(header))
    for code in ["1B", "1A", "2B", "2A"]:
        exp = results["experiments"][code]
        m = exp["metrics"]
        print(
            f"{code:<5} {exp['title']:<36} "
            f"{m['accuracy']:>6.2f}% {m['precision']:>6.2f}% {m['recall']:>6.2f}% "
            f"{m['f1_score']:>6.2f}% {m['roc_auc']:>6.2f}% {m['train_test_f1_gap']:>6.2f}%"
        )


if __name__ == "__main__":
    main()
