"""Sample a subset of bpRNA .dbn files and compute label-vs-expected stack counts.

usage: python sample_gradient.py data/dbnFiles --n 50 --max_len 200 --samples 500
"""
import argparse, glob, math, os, random
from collections import Counter
import numpy as np
import RNA

KT = 0.0019872370936902486 * (273.15 + 37.0)
CANON = {"AU", "UA", "GC", "CG", "GU", "UG"}

def read_dbn(path):
    """bpRNA .dbn: '#' header lines, then sequence line, then structure line."""
    lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    if len(lines) < 2:
        return None
    seq, st = lines[-2].upper().replace("T", "U"), lines[-1]
    # some files have a trailing "(energy)" or are on one line; keep it simple
    return (seq, st) if len(seq) == len(st) else None

def clean_label(seq, st):
    """Return (label, n_pairs, n_dropped, constraint). Bases whose label pair is a pseudoknot
    or non-canonical are forbidden from pairing ('x') in the constrained ensemble."""
    n = len(seq)
    cons = ["."] * n
    for i, c in enumerate(st):
        if c not in "()." :
            cons[i] = "x"                                   # pseudoknot bracket base
    st = "".join(c if c in "()." else "." for c in st)
    n_before = st.count("(")
    try:
        pt = RNA.ptable(st)
    except Exception:
        return None, 0, 0, None
    out = list(st)
    for i in range(1, n + 1):
        j = pt[i]
        if j > i and (seq[i-1] + seq[j-1]) not in CANON:
            out[i-1] = out[j-1] = "."
            cons[i-1] = cons[j-1] = "x"                     # non-canonical pair bases
    st = "".join(out)
    return st, n_before, n_before - st.count("("), "".join(cons)

def canon_key(k):
    """Pool a stack with its mirror (read from the other strand): 20 free + GU/UG-type keys."""
    outer, inner = k
    mirror = (inner[::-1], outer[::-1])
    return min(k, mirror)

def stack_counts(st, seq):
    pt = RNA.ptable(st)
    c = Counter()
    for i in range(1, len(seq)):
        j = pt[i]
        if j > i and pt[i+1] == j - 1:
            c[canon_key((seq[i-1] + seq[j-1], seq[i] + seq[j-2]))] += 1
    return c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dbn_dir")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_drop_frac", type=float, default=0.5)
    ap.add_argument("--no_mask", action="store_true", help="do not constrain masked bases")
    ap.add_argument("--samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dbn_dir, "*.dbn")))
    random.Random(a.seed).shuffle(files)
    print(f"{len(files)} .dbn files found")

    grad = Counter(); obs_tot = Counter(); exp_tot = Counter()
    used, logP, per_seq = 0, [], []
    skipped = Counter()
    for f in files:
        if used >= a.n: break
        rec = read_dbn(f)
        if rec is None: skipped["unparseable"] += 1; continue
        seq, st = rec
        if len(seq) > a.max_len or len(seq) < 20: skipped["length"] += 1; continue
        if set(seq) - set("ACGU"): skipped["non-ACGU"] += 1; continue
        label, npairs, dropped, cons = clean_label(seq, st)
        if label is None or npairs == 0: skipped["bad label"] += 1; continue
        if dropped / npairs > a.max_drop_frac: skipped["too many dropped pairs"] += 1; continue

        fc = RNA.fold_compound(seq)
        if not a.no_mask and "x" in cons:
            fc.constraints_add(cons, RNA.CONSTRAINT_DB | RNA.CONSTRAINT_DB_DEFAULT)
        _, mfe = fc.mfe()
        fc.exp_params_rescale(mfe)
        _, G = fc.pf()
        E_label = fc.eval_structure(label)
        if E_label > 1000:                      # Vienna INF: label has an unscorable feature
            skipped["invalid label energy"] += 1; continue
        lp = -(E_label - G) / KT
        samples = fc.pbacktrack(a.samples)
        exp = Counter()
        for s in samples:
            exp.update(stack_counts(s, seq))
        obs = stack_counts(label, seq)
        diff = {}
        for k in set(obs) | set(exp):
            o, e = obs.get(k, 0), exp.get(k, 0) / len(samples)
            obs_tot[k] += o; exp_tot[k] += e; grad[k] += o - e
            diff[k] = (o, e)
        per_seq.append(diff)
        logP.append(lp); used += 1
        print(f"[{used}/{a.n}] {os.path.basename(f)} len={len(seq)} dropped={dropped}/{npairs} logP={lp:.1f}")

    print(f"\nUsed {used} sequences. Skipped: {dict(skipped)}")
    lp = np.array(logP)
    print(f"log P(label): median {np.median(lp):.1f}, mean {lp.mean():.1f}; "
          f"{(lp < -1000).sum()} sequences below -1000 (likely invalid label energies)")
    # bootstrap over sequences for 95% intervals on (obs - exp) and % deficit
    keys = sorted(grad, key=lambda k: -abs(grad[k]))
    O = np.array([[d.get(k, (0, 0))[0] for k in keys] for d in per_seq])
    E = np.array([[d.get(k, (0, 0))[1] for k in keys] for d in per_seq])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(per_seq), size=(1000, len(per_seq)))
    bo, be = O[idx].sum(1), E[idx].sum(1)          # (1000, n_keys)
    lo, hi = np.percentile(bo - be, [2.5, 97.5], axis=0)
    print(f"\nTotal stacks: observed {O.sum():.0f}, expected {E.sum():.0f} "
          f"({100*(O.sum()/E.sum()-1):+.1f}%)")
    print("\nstack (outer/inner)  observed  expected  obs-exp   95% CI (bootstrap over seqs)    % diff")
    for j, k in enumerate(keys):
        o, e = O[:, j].sum(), E[:, j].sum()
        print(f"{k[0]}/{k[1]:<4}            {o:>7.0f}  {e:>8.1f}  {o-e:>+8.1f}   [{lo[j]:>+8.1f}, {hi[j]:>+8.1f}]   {100*(o/e-1) if e else 0:>+6.1f}%")
    np.savez("per_seq_counts.npz", keys=np.array([f"{k[0]}/{k[1]}" for k in keys]), obs=O, exp=E)
    print("\nSaved per-sequence counts to per_seq_counts.npz")

if __name__ == "__main__":
    main()