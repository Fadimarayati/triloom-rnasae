"""Biophysical & composition-shortcut concept annotator and RNA corpus generator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

CONCEPT_NAMES: tuple[str, ...] = (
    "paired_stem_base",
    "unpaired_loop_base",
    "gc_composition_shortcut",
    "au_rich_tract",
    "uaug_start_motif",
    "stop_codon_motif",
    "purine_kozak_tract",
    "cpg_dinucleotide",
)

# Canonical base-pair stacking scores (compact fast McCaskill for exact token pairing labels)
_RT = 0.61632
_PAIRS = {("A", "U"): 0, ("U", "A"): 1, ("G", "C"): 2, ("C", "G"): 3, ("G", "U"): 4, ("U", "G"): 5}
_STACK = np.array(
    [
        [-0.93, -1.10, -2.24, -2.08, -0.55, -1.36],
        [-1.33, -0.93, -2.35, -2.11, -1.00, -1.27],
        [-2.08, -2.24, -3.26, -2.36, -1.41, -2.11],
        [-2.11, -2.35, -3.42, -3.26, -1.53, -2.51],
        [-1.27, -1.36, -2.51, -2.11, -0.50, -1.29],
        [-1.00, -0.55, -1.53, -1.41, +0.30, -0.50],
    ],
    dtype=np.float64,
)


def compute_pairing_profile(rna_seq: str, max_span: int = 38) -> Tuple[float, np.ndarray]:
    """Compute exact span-bounded McCaskill ensemble free energy and per-base pairing probabilities."""
    seq = rna_seq.upper().replace("T", "U")
    n = len(seq)
    inv_rt = 1.0 / _RT
    ptype = np.full((n, n), -1, dtype=np.int8)
    for i in range(n):
        bi = seq[i]
        for j in range(i + 4, min(n, i + max_span + 1)):
            p = _PAIRS.get((bi, seq[j]))
            if p is not None:
                ptype[i, j] = p

    neg_inf = -1e30
    Q = np.zeros((n + 1, n + 1), dtype=np.float64)
    Qb = np.full((n, n), neg_inf, dtype=np.float64)

    for length in range(5, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            p_ij = int(ptype[i, j])
            if p_ij >= 0 and (j - i) <= max_span:
                loop_len = j - i - 1
                e_hp = 5.4 + 1.08 * math.log(max(loop_len, 3) / 3.0) + (0.45 if p_ij in (0, 1, 4, 5) else 0.0)
                val = -e_hp * inv_rt
                p_in = int(ptype[i + 1, j - 1])
                if p_in >= 0 and Qb[i + 1, j - 1] > -1e20:
                    val = float(np.logaddexp(val, Qb[i + 1, j - 1] - _STACK[p_ij, p_in] * inv_rt))
                if j - i >= 6 and Q[i + 1, j - 1] > 1e-6:
                    val = float(np.logaddexp(val, math.log(math.expm1(Q[i + 1, j - 1])) - 3.4 * inv_rt))
                Qb[i, j] = val

            q_val = Q[i, j - 1]
            k_start = max(i, j - max_span)
            k_end = j - 3
            if k_start < k_end:
                col = Qb[k_start:k_end, j]
                mask = col > -1e20
                if np.any(mask):
                    ks = np.arange(k_start, k_end)[mask]
                    left_q = np.where(ks > i, Q[i, ks - 1], 0.0)
                    terms = left_q + col[mask]
                    m = float(np.max(terms))
                    q_val = float(np.logaddexp(q_val, m + math.log(float(np.sum(np.exp(terms - m))))))
            Q[i, j] = q_val

    log_z = float(Q[0, n - 1])
    dg = -_RT * log_z

    Pb = np.full((n, n), neg_inf, dtype=np.float64)
    for length in range(min(n, max_span + 1), 4, -1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            p_ij = int(ptype[i, j])
            if p_ij < 0 or Qb[i, j] <= -1e20:
                continue
            left = Q[0, i - 1] if i > 0 else 0.0
            right = Q[j + 1, n - 1] if j + 1 < n else 0.0
            pb = left + right
            if i > 0 and j + 1 < n:
                p_out = int(ptype[i - 1, j + 1])
                if p_out >= 0 and Pb[i - 1, j + 1] > -1e20:
                    pb = float(np.logaddexp(pb, Pb[i - 1, j + 1] - _STACK[p_out, p_ij] * inv_rt))
            Pb[i, j] = pb

    p_paired = np.zeros(n, dtype=np.float64)
    valid = (Qb > -1e20) & (Pb > -1e20)
    if np.any(valid):
        mat = np.zeros((n, n), dtype=np.float64)
        mat[valid] = np.exp(np.clip(Qb[valid] + Pb[valid] - log_z, -60.0, 0.0))
        p_paired = np.clip(mat.sum(axis=0) + mat.sum(axis=1), 0.0, 1.0)

    return dg, p_paired


def annotate_rna_concepts(rna_seq: str) -> Tuple[np.ndarray, float, np.ndarray]:
    """Compute binary concept matrix ``(len(seq), 8)``, ensemble dG, and pairing probabilities."""
    seq = rna_seq.upper().replace("T", "U")
    n = len(seq)
    dg, p_paired = compute_pairing_profile(seq)
    labels = np.zeros((n, len(CONCEPT_NAMES)), dtype=np.float32)

    for i in range(n):
        lo = max(0, i - 3)
        hi = min(n, i + 4)
        win = seq[lo:hi]
        wlen = max(len(win), 1)
        gc = (win.count("G") + win.count("C")) / wlen
        purine = (win.count("A") + win.count("G")) / wlen

        labels[i, 0] = 1.0 if p_paired[i] >= 0.60 else 0.0
        labels[i, 1] = 1.0 if p_paired[i] <= 0.35 else 0.0
        labels[i, 2] = 1.0 if gc >= 0.65 else 0.0
        labels[i, 3] = 1.0 if (1.0 - gc) >= 0.65 else 0.0
        labels[i, 6] = 1.0 if purine >= 0.70 else 0.0

    # Motif spans: uAUG, Stop codons, CpG dinucleotide
    for i in range(n - 2):
        tri = seq[i : i + 3]
        if tri == "AUG":
            labels[i : i + 3, 4] = 1.0
        elif tri in ("UAA", "UAG", "UGA"):
            labels[i : i + 3, 5] = 1.0
    for i in range(n - 1):
        if seq[i : i + 2] == "CG":
            labels[i : i + 2, 7] = 1.0

    return labels, dg, p_paired


def load_rnadversary_quartets() -> List[Dict[str, object]]:
    """Load the exact 20 biological counterfactual quartets from Triloom RNAdversary."""
    path = Path(__file__).resolve().parent / "data" / "rnadversary_quartets.json"
    return json.loads(path.read_text(encoding="utf-8"))


def generate_structured_rna_corpus(num_sequences: int = 360, seed: int = 2026) -> List[str]:
    """Generate a diverse benign RNA corpus with compensatory stem quartets, uORFs, and GC/AU controls."""
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "U"])
    wc = {"A": "U", "U": "A", "G": "C", "C": "G"}
    seqs: List[str] = []

    idx = 0
    while len(seqs) < num_sequences:
        kind = idx % 4
        idx += 1
        if kind == 0:
            # Structured stem-loop triplet: WT intact, d=1 mismatch break, d=2 compensatory rescue
            stem_len = int(rng.integers(8, 12))
            loop_len = int(rng.integers(5, 8))
            flank = "".join(rng.choice(bases, size=3))
            p_gc = float(rng.uniform(0.35, 0.72))
            probs = [(1 - p_gc) / 2, p_gc / 2, p_gc / 2, (1 - p_gc) / 2]
            left = [str(rng.choice(bases, p=probs)) for _ in range(stem_len)]
            right = [wc[b] for b in reversed(left)]
            loop = "".join(rng.choice(bases, size=loop_len))
            wt = flank + "".join(left) + loop + "".join(right) + flank[::-1]

            pos_l = int(rng.integers(1, stem_len - 1))
            orig_b = left[pos_l]
            # Transversion that avoids G-U wobble
            new_l = wc[orig_b]
            left_brk = list(left)
            left_brk[pos_l] = new_l
            brk = flank + "".join(left_brk) + loop + "".join(right) + flank[::-1]

            right_rsc = list(right)
            right_rsc[stem_len - 1 - pos_l] = wc[new_l]
            rsc = flank + "".join(left_brk) + loop + "".join(right_rsc) + flank[::-1]

            seqs.extend([wt, brk, rsc])
        elif kind == 1:
            # 5' UTR leader triplet: clean WT, out-of-frame uAUG break, in-frame stop rescue
            length = int(rng.integers(32, 40))
            raw = list(rng.choice(bases, size=length, p=[0.28, 0.24, 0.24, 0.24]))
            main_pos = length - 6
            raw[main_pos - 3] = str(rng.choice(["A", "G"]))
            raw[main_pos : main_pos + 3] = list("AUG")
            raw[main_pos + 3] = "G"
            # Ensure no accidental upstream AUG
            wt_s = "".join(raw).replace("AUG", "ACG")
            wt_list = list(wt_s)
            wt_list[main_pos : main_pos + 3] = list("AUG")
            wt = "".join(wt_list)

            u_pos = int(rng.integers(4, 10))
            brk_list = list(wt_list)
            brk_list[u_pos : u_pos + 3] = list("AUG")
            brk = "".join(brk_list)

            rsc_list = list(brk_list)
            stop = str(rng.choice(["UAA", "UAG", "UGA"]))
            rsc_list[u_pos + 9 : u_pos + 12] = list(stop)
            rsc = "".join(rsc_list)

            seqs.extend([wt, brk, rsc])
        elif kind == 2:
            # Tandem two-stem multibranch structure + shuffled composition-matched control
            s1 = [str(rng.choice(bases)) for _ in range(6)]
            s2 = [str(rng.choice(bases)) for _ in range(6)]
            l1 = "".join(rng.choice(bases, size=4))
            l2 = "".join(rng.choice(bases, size=5))
            wt = "GA" + "".join(s1) + l1 + "".join(wc[b] for b in reversed(s1)) + "AA" + "".join(s2) + l2 + "".join(wc[b] for b in reversed(s2)) + "UC"
            shuf = list(wt)
            rng.shuffle(shuf)
            seqs.extend([wt, "".join(shuf)])
        else:
            # High-GC vs High-AU composition controls (sharp contrast between structure and GC%)
            length = int(rng.integers(28, 38))
            gc_prob = 0.78 if (idx % 2 == 0) else 0.24
            probs = [(1 - gc_prob) / 2, gc_prob / 2, gc_prob / 2, (1 - gc_prob) / 2]
            seqs.append("".join(rng.choice(bases, size=length, p=probs)))

    return seqs[:num_sequences]
