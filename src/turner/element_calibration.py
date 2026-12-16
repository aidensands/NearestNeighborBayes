"""Which structural elements is the model overconfident about?

For stacked pairs, hairpins, bulges, interior loops and multiloops separately, compare each
element's predicted probability (share of sampled structures containing it) with how often it
is in the known structure. Held-out sequences only, without label-derived constraints.

usage (same data settings as the loop fit you pass in):
  python element_calibration.py data/dbnFiles --n 1000 --max_per_source 150 \
      --cluster_split 0.2 --map_file loops_cluster/posterior.npz
"""
import argparse
from collections import Counter

import numpy as np
import RNA
import b_turner as T
import matplotlib.pyplot as plt          # turner_numpyro has already selected the Agg backend

KINDS = ["stack", "hairpin", "bulge", "interior", "multiloop"]
BINS = np.linspace(0, 1, 11)


def elements(structure):
    """Every element as (kind, exact positions)."""
    pt = RNA.ptable(structure)
    found = []
    for i in range(1, len(structure) + 1):
        j = pt[i]
        if j <= i:
            continue
        branches, k = [], i + 1
        while k < j:
            if pt[k] > k:
                branches.append((k, pt[k]))
                k = pt[k]
            k += 1
        if not branches:
            kind = "hairpin"
        elif len(branches) > 1:
            kind = "multiloop"
        else:
            p, q = branches[0]
            left, right = p - i - 1, j - q - 1
            kind = "stack" if left == right == 0 else "bulge" if min(left, right) == 0 else "interior"
        found.append((kind, (i, j, *branches)))
    return found


def collect(records, n_samples):
    """{(database, kind): list of (probability, is in known structure)} under loaded parameters."""
    out = {}
    for rec, scale in records:
        samples = T.partition(rec, scale)[0].pbacktrack(n_samples)
        counts = Counter(e for s in samples for e in elements(s))
        truth = set(elements(rec["label"]))
        for e in set(counts) | truth:          # true elements never sampled count with probability 0
            row = (counts[e] / n_samples, e in truth)
            for group in ("all", rec["source"]):
                out.setdefault((group, e[0]), []).append(row)
    return {key: np.array(v, float) for key, v in out.items()}


def summary(rows):
    prob, true = rows[:, 0], rows[:, 1]
    sure = prob >= 0.5
    said = prob[sure].mean() if sure.any() else np.nan
    was = true[sure].mean() if sure.any() else np.nan
    return true.sum(), prob.sum(), sure.sum(), said, was


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dbn_dir")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_per_source", type=int, default=0)
    ap.add_argument("--cluster_split", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map_file", help="posterior.npz from a --model loops run")
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--out", default="element_calibration.png")
    args = ap.parse_args()
    RNA.init_rand(args.seed)

    stacks = T.Energies()
    train, test = T.load_data(args)
    for r in train + test:
        r["mask"] = "." * len(r["seq"])

    grid = T.logp_grid(stacks, "global", train, [[r["label"]] for r in train])[:, :, 0]
    pooled = T.best_factor(grid.sum(axis=1))
    models = {"Turner 2004": (stacks, stacks.turner, 1.0),
              f"one factor ({pooled:.2f})": (stacks, stacks.turner, pooled)}
    if args.map_file:
        loops = T.LoopFactors()
        theta = np.load(args.map_file)["map"]
        assert len(theta) == 5, "--map_file must come from --model loops"
        models["5 loop factors"] = (loops, theta, 1.0)

    results = {}
    for name, (params, theta, scale) in models.items():
        params.load(theta)
        results[name] = collect([(r, scale) for r in test], args.samples)

    groups = ["all"] + sorted({r["source"] for r in test})
    for name, res in results.items():
        print(f"\n=== {name}: held-out elements, all databases ===")
        print(f"{'element':10s} {'in truth':>8s} {'expected':>8s} {'n p>=0.5':>8s} {'model said':>10s} {'was there':>9s} {'gap':>6s}")
        for kind in KINDS:
            if ("all", kind) in res:
                n_true, n_exp, n_sure, said, was = summary(res["all", kind])
                print(f"{kind:10s} {n_true:8.0f} {n_exp:8.0f} {n_sure:8d} {said:10.2f} {was:9.2f} {said - was:+6.2f}")

        print(f"\n{name}: overconfidence gap (said - was there, elements with p>=0.5; '-' = fewer than 20)")
        print(f"{'database':9s}" + "".join(f"{k:>11s}" for k in KINDS))
        for g in groups:
            cells = []
            for kind in KINDS:
                s = summary(res[g, kind]) if (g, kind) in res else None
                cells.append(f"{s[3] - s[4]:+.2f}" if s and s[2] >= 20 else "-")
            print(f"{g:9s}" + "".join(f"{c:>11s}" for c in cells))

    styles = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^")]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, kind in zip(axes.flat, KINDS):
        ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
        for (name, res), (color, marker) in zip(results.items(), styles):
            if ("all", kind) not in res:
                continue
            prob, true = res["all", kind].T
            b = np.clip(np.digitize(prob, BINS) - 1, 0, 9)
            shown = [k for k in range(10) if (b == k).sum() >= 20]
            ax.plot([prob[b == k].mean() for k in shown], [true[b == k].mean() for k in shown],
                    color=color, marker=marker, lw=2, label=name)
        ax.set(title=kind, xlim=(0, 1), ylim=(0, 1), aspect="equal",
               xlabel="predicted probability", ylabel="fraction in known structures")
        ax.grid(color="#eeeeee")
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()