"""
BMCS analysis with real data from NCBI.

Fetches Ortholog, Fragment, and Pseudogene protein pairs from NCBI,
computes M, I, C, R, D, P, then runs BMCS (subtractive and damped) and plots results.

Run: python -B tools/bmcs_ncbi_analysis.py
Requires: network access, pandas, numpy, matplotlib
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import numpy as np
import pandas as pd

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from compute_identity_coverage import (
    fetch_ncbi,
    protein_similarity,
)

# Karlin-Altschul parameters for BLOSUM62, gap open 11, extend 1 (BLAST default)
_LAMBDA = 0.267
_K = 0.041


def compute_blast_bit_score(seq1: str, seq2: str) -> float:
    """
    Compute BLAST bit score using standard formula:
    bit_score = (lambda * S - ln(K)) / ln(2)
    where S = raw alignment score from BLOSUM62 + affine gap penalties.
    """
    try:
        from Bio.Align import PairwiseAligner
        from Bio.Align.substitution_matrices import load
    except ImportError:
        return float("nan")

    a = (seq1 or "").strip().upper()
    b = (seq2 or "").strip().upper()
    if not a or not b:
        return 0.0

    aligner = PairwiseAligner(mode="local")
    aligner.substitution_matrix = load("BLOSUM62")
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1

    alignments = aligner.align(a, b)
    if not alignments:
        return 0.0
    raw_score = alignments[0].score

    bit_score = (_LAMBDA * raw_score - math.log(_K)) / math.log(2)
    return round(max(0.0, bit_score), 2)


def calculate_bmcs(row: pd.Series, mode: str = "damped") -> float:
    wM, wI, wC, wR = 0.45, 0.30, 0.20, 0.05
    aD, aP = 0.6, 0.4

    Q = wM * row["M"] + wI * row["I"] + wC * row["C"] + wR * row["R"]

    if mode == "subtractive":
        score = 100 * (Q - (0.1 * (aD * row["D"] + aP * row["P"])))
    else:
        score = 100 * (Q / (1 + (aD * row["D"] + aP * row["P"])))

    return max(0.0, round(score, 1))


def compute_d(I_pct: float, C_pct: float, identities: list[float], coverages: list[float]) -> float:
    """Deviation penalty D from identity/coverage across cohort."""
    if len(identities) < 2:
        return 0.0
    i_arr = np.array(identities)
    c_arr = np.array(coverages)
    mean_i, std_i = float(np.mean(i_arr)), float(np.std(i_arr))
    mean_c, std_c = float(np.mean(c_arr)), float(np.std(c_arr))

    id_dev = abs(I_pct - mean_i) / std_i if std_i > 0 else 0.0
    cov_dev = abs(C_pct - mean_c) / std_c if std_c > 0 else 0.0
    raw_dev = (id_dev + cov_dev) / 2.0
    return min(raw_dev, 3.0) / 3.0


def fetch_and_compute_metrics() -> list[dict]:
    pairs = [
        ("Ortholog", "NP_000508.1", "NP_001009041.1"),
        ("Fragment", "NP_000508.1", "NP_417381.1"),
        ("Pseudogene", "NP_000508.1", "NR_001589.1"),
    ]
    rows = []
    identities = []
    coverages = []

    for metric, acc1, acc2 in pairs:
        try:
            seq1 = fetch_ncbi(acc1)
            seq2 = fetch_ncbi(acc2)
            if not seq1 or not seq2:
                print(f"Skipped {metric}: empty sequence")
                continue
            i_pct, c_pct = protein_similarity(seq1, seq2)
            i_frac = i_pct / 100.0
            c_frac = c_pct / 100.0
            bit_score = compute_blast_bit_score(seq1, seq2)
            identities.append(i_pct)
            coverages.append(c_pct)
            rows.append({
                "Metric": metric,
                "M": 1.0,
                "I": round(i_frac, 4),
                "C": round(c_frac, 4),
                "R": 0.0,
                "D": 0.0,
                "P": 0.0,
                "I_pct": i_pct,
                "C_pct": c_pct,
                "BLAST_BitScore": bit_score,
            })
        except Exception as e:
            print(f"Error for {metric}: {e}")

    for r in rows:
        r["D"] = round(compute_d(r["I_pct"], r["C_pct"], identities, coverages), 4)

    return rows


def main() -> None:
    print("Fetching sequences from NCBI...")
    rows = fetch_and_compute_metrics()
    if not rows:
        print("No data obtained. Check network and NCBI accessions.")
        sys.exit(1)

    df = pd.DataFrame(rows)
    df["BMCS_Subtractive"] = df.apply(lambda r: calculate_bmcs(r, "subtractive"), axis=1)
    df["BMCS_Damped"] = df.apply(lambda r: calculate_bmcs(r, "damped"), axis=1)

    print("\n--- COMPARATIVE ANALYSIS RESULTS (NCBI) ---")
    print(df[["Metric", "M", "I", "C", "R", "D", "P", "BLAST_BitScore", "BMCS_Subtractive", "BMCS_Damped"]])

    print("\n--- SCORE COMPARISON (BLAST Bit-Score vs BMCS) ---")
    print(df[["Metric", "BLAST_BitScore", "BMCS_Subtractive", "BMCS_Damped"]])

    if HAS_MATPLOTLIB:
        df.set_index("Metric")[["BLAST_BitScore", "BMCS_Subtractive", "BMCS_Damped"]].plot(
            kind="bar", figsize=(10, 6)
        )
        plt.title("Score Comparison: BLAST Bit-Score vs BMCS Models (NCBI data)")
        plt.ylabel("Confidence Score (0-100)")
        plt.axhline(60, color="red", linestyle="--", alpha=0.5, label="Validation Threshold")
        plt.legend()
        plt.tight_layout()
        out_path = PROJECT_ROOT / "tools" / "bmcs_ncbi_comparison.png"
        plt.savefig(out_path, dpi=120)
        print(f"\nSaved: {out_path}")
        plt.show()
    else:
        print("\nInstall matplotlib for bar chart: pip install matplotlib")


if __name__ == "__main__":
    main()
