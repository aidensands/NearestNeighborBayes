"""Bayesian inference of RNA folding energies from known secondary structures.

Two choices of theta (--model):
    stacks   the 21 stacking energies in kcal/mol, prior centred on Turner 2004
    loops    5 factors on the Turner energies of stacks, hairpins, bulge/interior loops,
             multiloops and exterior/helix-end terms, prior centred on 1

    theta        ~ Normal(Turner 2004, prior_sd)                      (kcal/mol)
    p(s | x, th) = exp(-E(s; th) / kT) / Z(x, th),   E = E_fixed(s) + theta . f(s)

usage: python turner_numpyro.py data/dbnFiles --n 1000 --max_per_source 150
       python turner_numpyro.py data/dbnFiles --n 1000 --max_per_source 150 --model loops --per_database --out loops
       add --map_file main/posterior.npz to reuse an earlier fit and run only the analyses
"""
import argparse, glob, os, random, re, tempfile
from collections import Counter

# NumPyro parallel chains need one XLA CPU device per chain.
_xla_flags = os.environ.get("XLA_FLAGS", "")
_xla_flags = re.sub(
    r"(?:^|\s)--xla_force_host_platform_device_count(?:=\S+)?", "", _xla_flags
).strip()
os.environ["XLA_FLAGS"] = f"{_xla_flags} --xla_force_host_platform_device_count=4".strip()

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import numpyro
import numpyro.distributions as dist
import RNA
from jax.scipy.special import logsumexp
from numpyro.diagnostics import print_summary
from numpyro.infer import MCMC, NUTS, init_to_value
from numpyro.infer.util import log_density
from scipy.optimize import minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt

numpyro.enable_x64()

KT = 0.0019872370936902486 * 310.15                  # kcal/mol at 37 C
PAIRS = ["CG", "GC", "GU", "UG", "AU", "UA"]         # ViennaRNA pair-type order
CLASSES = [(a, b) for a in range(6) for b in range(a, 6)]          # 21 stack classes
CLASS_ID = {key: k for k, (a, b) in enumerate(CLASSES)
            for key in ((PAIRS[a], PAIRS[b]), (PAIRS[b], PAIRS[a]))}
NAMES = [f"{PAIRS[a][0]}{PAIRS[b][1]}/{PAIRS[a][1]}{PAIRS[b][0]}" for a, b in CLASSES]
PRIOR_SD = np.array([0.5 if {a, b} & {2, 3} else 0.25 for a, b in CLASSES])   # wider for GU


# ---------------------------------------------------------------- ViennaRNA energy model
class Energies:
    """Swaps the 21 stacking energies inside ViennaRNA; all others stay at Turner 2004."""

    def __init__(self):
        self.path = os.path.join(tempfile.mkdtemp(), "params.par")
        RNA.params_load_RNA_Turner2004()
        RNA.params_save(self.path)
        self.lines = open(self.path).read().split("\n")
        self.start = self.lines.index("# stack") + 2
        self.table = [line.split() for line in self.lines[self.start:self.start + 7]]
        self.turner = np.array([-50 if self.table[a][b] == "DEF" else int(self.table[a][b])
                                for a, b in CLASSES]) / 100
        self.names, self.prior_mean, self.prior_sd = NAMES, self.turner, PRIOR_SD

    def features(self, records, structures):
        """(sequences, structures per sequence, 21) stack counts."""
        return np.array([[stack_counts(r["seq"], s) for s in per_seq]
                         for r, per_seq in zip(records, structures)])

    def load(self, theta):
        table = [row[:] for row in self.table]
        for value, (a, b) in zip(theta, CLASSES):
            table[a][b] = table[b][a] = str(int(round(value * 100)))
        lines = self.lines.copy()
        lines[self.start:self.start + 7] = [" ".join(row) for row in table]
        with open(self.path, "w") as f:
            f.write("\n".join(lines))
        assert RNA.params_load(self.path) == 1


# parameter-file sections belonging to each loop type (enthalpy sections are unused at 37 C)
LOOP_GROUPS = {
    "stack": ["stack"],
    "hairpin": ["hairpin", "mismatch_hairpin", "Hexaloops", "Tetraloops", "Triloops"],
    "bulge/interior": ["bulge", "internal", "mismatch_internal", "mismatch_internal_1n",
                       "mismatch_internal_23", "int11", "int21", "int22", "NINIO"],
    "multiloop": ["ML_params", "mismatch_multi"],
    "exterior/ends": ["mismatch_exterior", "dangle5", "dangle3", "Misc"],
}
# on these lines only some columns are free energies (the rest are enthalpies or constants)
ENERGY_COLUMNS = {"ML_params": (0, 2, 4), "NINIO": (0, 2), "Misc": (0, 2),
                  "Hexaloops": (1,), "Tetraloops": (1,), "Triloops": (1,)}


class LoopFactors:
    """One multiplicative factor on all Turner free energies of each loop type.

    E(s) = E_fixed(s) + sum_k theta_k * f_k(s), where f_k(s) is the Turner energy that structure s
    gets from group k. The only fixed term is the log extrapolation for loops over 30 nt."""

    names = list(LOOP_GROUPS)

    def __init__(self):
        self.prior_mean, self.prior_sd = np.ones(5), np.full(5, 0.3)
        self.path = os.path.join(tempfile.mkdtemp(), "params.par")
        RNA.params_load_RNA_Turner2004()
        RNA.params_save(self.path)
        self.lines = open(self.path).read().split("\n")
        group_of = {section: k for k, group in enumerate(LOOP_GROUPS.values()) for section in group}
        self.entries, section, found = [], None, set()       # entries: (line, tokens, columns, group)
        for number, line in enumerate(self.lines):
            text = line.strip()
            if text.startswith("#"):
                section = text.lstrip("# ")
            elif text and not text.startswith("/*") and section in group_of:
                tokens = text.split()
                columns = ENERGY_COLUMNS.get(section, range(len(tokens)))
                self.entries.append((number, tokens, columns, group_of[section]))
                found.add(section)
        assert found == set(group_of), f"sections missing: {set(group_of) - found}"

    def load(self, factors):
        lines = self.lines.copy()
        for number, tokens, columns, group in self.entries:
            new = tokens.copy()
            for c in columns:
                if new[c] != "INF":
                    value = -50 if new[c] == "DEF" else int(new[c])
                    new[c] = str(int(round(value * factors[group])))
            lines[number] = "\t" + " ".join(new)
        with open(self.path, "w") as f:
            f.write("\n".join(lines))
        assert RNA.params_load(self.path) == 1

    def features(self, records, structures):
        """(sequences, structures per sequence, 5) Turner energy by loop type, in kcal/mol.
        Found by switching on one group at a time. Changes the loaded parameters."""
        def energies_with(factors):
            self.load(factors)
            out = []
            for rec, per_seq in zip(records, structures):
                fc = RNA.fold_compound(rec["seq"])
                out.append([fc.eval_structure(s) for s in per_seq])
            return np.array(out)
        nothing = energies_with(np.zeros(5))
        return np.stack([energies_with(one) - nothing for one in np.eye(5)], axis=-1)

    def check(self, records):
        """Do the features predict ViennaRNA's own energy change? (error is from 0.01 rounding)"""
        records = records[:20]
        self.load(np.ones(5))
        structures = [partition(r)[0].pbacktrack(50) for r in records]
        f = self.features(records, structures)
        factors = np.array([0.6, 1.3, 0.8, 1.2, 0.7])
        energies = []
        for theta in (np.ones(5), factors):
            self.load(theta)
            energies.append(np.array([[RNA.fold_compound(r["seq"]).eval_structure(s) for s in per_seq]
                                      for r, per_seq in zip(records, structures)]))
        error = np.abs(energies[1] - energies[0] - f @ (factors - 1))
        print(f"loop feature check: mean error {error.mean():.3f}, max {error.max():.3f} kcal/mol")
        assert error.max() < 0.5, "features do not match the ViennaRNA energy model"


def stack_counts(seq, structure):
    """f(s): how often each class is used, including stacks across 1-nt bulges."""
    pt, counts = RNA.ptable(structure), np.zeros(21)
    for i in range(1, len(seq) + 1):
        j = pt[i]
        if j <= i:
            continue
        for p, q in ((i + 1, j - 1), (i + 2, j - 1), (i + 1, j - 2)):
            gap = (*range(i + 1, p), *range(q + 1, j))
            if p < q and pt[p] == q and not any(pt[u] for u in gap):
                key = (seq[i - 1] + seq[j - 1], seq[q - 1] + seq[p - 1])
                if key in CLASS_ID:
                    counts[CLASS_ID[key]] += 1
    return counts


def partition(rec, scale=1.0, use_mask=True):
    """Fold compound with its partition function filled, plus the ensemble free energy.
    scale multiplies ALL energies (done by dividing the temperature factor kT)."""
    md = RNA.md()
    md.betaScale = 1.0 / scale
    fc = RNA.fold_compound(rec["seq"], md)
    if use_mask and "x" in rec["mask"]:
        fc.constraints_add(rec["mask"], RNA.CONSTRAINT_DB | RNA.CONSTRAINT_DB_DEFAULT)
    fc.exp_params_rescale(fc.mfe()[1])
    return fc, fc.pf()[1]


def exact_logp(rec):
    fc, free_energy = partition(rec)
    return -(fc.eval_structure(rec["label"]) - free_energy) / KT


# ---------------------------------------------------------------- data
def parse(path, max_drop_frac):
    """Read a .dbn file; drop pseudoknot and non-canonical pairs from the label."""
    lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]
    if len(lines) < 2:
        return None
    seq, raw = lines[-2].upper().replace("T", "U"), lines[-1].split()[0]
    if len(seq) != len(raw) or set(seq) - set("ACGU"):
        return None
    label = [c if c in "()" else "." for c in raw]
    mask = ["." if c in "()." else "x" for c in raw]      # 'x' = may not pair
    dropped = sum(c in "[{<" or c.isupper() for c in raw)
    total = dropped + raw.count("(")
    try:
        pt = RNA.ptable("".join(label))
    except Exception:
        return None
    for i in range(1, len(seq) + 1):
        j = pt[i]
        if j > i and seq[i - 1] + seq[j - 1] not in PAIRS:
            label[i - 1] = label[j - 1] = "."
            mask[i - 1] = mask[j - 1] = "x"
            dropped += 1
    if "(" not in label or dropped / total > max_drop_frac:
        return None
    return dict(seq=seq, label="".join(label), mask="".join(mask))


def cluster_split(records, threshold, seed, test_frac=0.25):
    """Single-linkage clusters by 5-mer Jaccard similarity; whole clusters go to train or test."""
    kmers = [{r["seq"][i:i + 5] for i in range(len(r["seq"]) - 4)} for r in records]
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        for j in range(i):
            if len(kmers[i] & kmers[j]) > threshold * len(kmers[i] | kmers[j]):
                parent[find(i)] = find(j)
    clusters = {}
    for i, rec in enumerate(records):
        rec["cluster"] = find(i)
        clusters.setdefault(rec["cluster"], []).append(rec)

    wanted = {s: test_frac * n for s, n in Counter(r["source"] for r in records).items()}
    test_ids = set()
    for c in np.random.default_rng(seed).permutation(sorted(clusters)):
        main_source = Counter(r["source"] for r in clusters[c]).most_common(1)[0][0]
        if wanted[main_source] >= len(clusters[c]) / 2:        # take it if that gets closer to 25%
            test_ids.add(c)
            for rec in clusters[c]:
                wanted[rec["source"]] -= 1
    train = [r for r in records if r["cluster"] not in test_ids]
    test = [r for r in records if r["cluster"] in test_ids]

    print(f"cluster split at similarity > {threshold}: {len(clusters)} clusters")
    print(f"{'database':9s} {'clusters':>8s} {'largest':>8s} {'train':>6s} {'test':>5s}")
    for source in sorted({r["source"] for r in records}):
        sizes = Counter(r["cluster"] for r in records if r["source"] == source)
        print(f"{source:9s} {len(sizes):8d} {max(sizes.values()):8d} "
              f"{sum(r['source'] == source for r in train):6d} {sum(r['source'] == source for r in test):5d}")
    return train, test


def load_data(args):
    files = sorted(glob.glob(os.path.join(args.dbn_dir, "*.dbn")))
    random.Random(args.seed).shuffle(files)
    records, seen, per_source = [], [], Counter()
    for path in files:
        if len(records) >= args.n:
            break
        rec = parse(path, 0.5)
        if rec is None or not 20 <= len(rec["seq"]) <= args.max_len:
            continue
        name = os.path.basename(path)
        source = name.split("_")[1] if "_" in name else "?"
        if args.max_per_source and per_source[source] >= args.max_per_source:
            continue
        kmers = {rec["seq"][i:i + 5] for i in range(len(rec["seq"]) - 4)}
        if any(len(kmers & k) / len(kmers | k) > 0.6 for k in seen):        # near-duplicate
            continue
        if exact_logp(rec) < -1e4 or RNA.fold_compound(rec["seq"]).eval_structure(rec["label"]) > 1000:
            continue
        rec["source"] = source
        records.append(rec)
        seen.append(kmers)
        per_source[source] += 1
    print(f"{len(records)} sequences: {dict(per_source)}")
    if args.cluster_split is not None:
        return cluster_split(records, args.cluster_split, args.seed)
    for i, rec in enumerate(records):
        rec["cluster"] = i                                  # every sequence on its own
    order = np.random.default_rng(args.seed).permutation(len(records))
    n_test = max(5, round(0.25 * len(records)))
    return [records[i] for i in order[n_test:]], [records[i] for i in order[:n_test]]


def sample_structures(records, n_samples):
    """Structures drawn from each sequence's ensemble under the loaded parameters."""
    return [partition(r)[0].pbacktrack(n_samples) for r in records]


# ---------------------------------------------------------------- model
def model(sampled, observed, theta_ref, theta_prior, prior_sd):
    """sampled: (N, S, K) features of structures drawn at theta_ref; observed: (N, K) of the labels."""
    theta = numpyro.sample("theta", dist.Normal(theta_prior, prior_sd).to_event(1))
    delta = theta - theta_ref
    # importance-sampling estimate of log Z(theta) - log Z(theta_ref)
    log_z_ratio = logsumexp(-(sampled @ delta) / KT, axis=1) - jnp.log(sampled.shape[1])
    with numpyro.plate("sequences", observed.shape[0]):
        numpyro.factor("log_likelihood", -(observed @ delta) / KT - log_z_ratio)


# ---------------------------------------------------------------- inference
def fit_map(energies, train, n_samples, max_rounds=20, tol=0.02):
    """Alternate between sampling structures at theta_ref and maximising the posterior."""
    observed = jnp.array(energies.features(train, [[r["label"]] for r in train])[:, 0])
    theta_ref, trust = energies.prior_mean, 0.3
    for rnd in range(max_rounds):
        energies.load(theta_ref)
        sampled = jnp.array(energies.features(train, sample_structures(train, n_samples)))
        data = (sampled, observed, jnp.array(theta_ref), jnp.array(energies.prior_mean),
                jnp.array(energies.prior_sd))
        neg_log_post = jax.jit(lambda th: -log_density(model, data, {}, {"theta": th})[0])
        value_and_grad = jax.jit(jax.value_and_grad(neg_log_post))

        while True:      # shrink the step until the importance weights are healthy
            theta = minimize(lambda t: tuple(np.array(v, dtype=float) for v in value_and_grad(t)),
                             theta_ref, jac=True, method="L-BFGS-B",
                             bounds=[(r - trust, r + trust) for r in theta_ref]).x
            weights = jax.nn.softmax(-(sampled @ (theta - theta_ref)) / KT, axis=1)
            ess = np.array(1 / (weights ** 2).sum(axis=1)) / n_samples
            if (ess.min() >= 0.02 and np.median(ess) >= 0.2) or trust < 0.02:
                break
            trust /= 2

        shift = np.abs(theta - theta_ref).max()
        print(f"round {rnd}: max shift {shift:.3f}, min ESS fraction {ess.min():.2f}")
        if shift < tol and ess.min() > 0.05:
            break
        if ess.min() >= 0.3 and np.median(ess) >= 0.8:
            trust = min(1.5 * trust, 1.5)
        theta_ref = np.round(theta, 2)                  # ViennaRNA uses a 0.01 grid
    else:
        print("WARNING: did not converge")
    laplace_sd = np.sqrt(np.diag(np.linalg.inv(jax.hessian(neg_log_post)(jnp.array(theta)))))
    return theta, laplace_sd, data


def run_nuts(data, theta_map, seed):
    kernel = NUTS(model, dense_mass=True,
                  init_strategy=init_to_value(values={"theta": jnp.array(theta_map)}))
    mcmc = MCMC(kernel, num_warmup=500, num_samples=1000, num_chains=4,
                chain_method="parallel")
    mcmc.run(jax.random.PRNGKey(seed), *data)
    print_summary(mcmc.get_samples(group_by_chain=True))
    print("divergences:", int(mcmc.get_extra_fields()["diverging"].sum()))
    return np.array(mcmc.get_samples()["theta"])


# ---------------------------------------------------------------- one-parameter scale factors
GRID = np.arange(0.30, 1.4001, 0.02)


def load_scaled(energies, kind, factor):
    """Load the model for one factor; returns the scale to pass to partition().
    "global" multiplies every energy, "stack" only the 21 stacking energies."""
    energies.load(energies.turner * (factor if kind == "stack" else 1.0))
    return factor if kind == "global" else 1.0


def best_factor(total_logp):
    """Grid maximum, refined by fitting a parabola through it and its two neighbours."""
    k = int(np.argmax(total_logp))
    if k in (0, len(GRID) - 1):
        print("WARNING: best factor is at the edge of the grid")
        return GRID[k]
    left, mid, right = total_logp[k - 1:k + 2]
    curve = left - 2 * mid + right
    return GRID[k] + (0.5 * (left - right) / curve if curve else 0.0) * (GRID[1] - GRID[0])


def logp_grid(energies, kind, records, labels):
    """log P of every labelling of every sequence at every factor: (factors, sequences, labellings)."""
    out = np.zeros((len(GRID), len(records), len(labels[0])))
    for g, factor in enumerate(GRID):
        print(f"  {kind} grid {g + 1}/{len(GRID)}", flush=True)
        scale = load_scaled(energies, kind, factor)
        for n, rec in enumerate(records):
            fc, free_energy = partition(rec, scale)
            out[g, n] = [-(fc.eval_structure(s) - free_energy) / (KT / scale) for s in labels[n]]
    return out


def null_control(energies, kind, records, n_null):
    """Do databases differ more than they would if ONE factor were true for all of them?

    Fits one factor per database to the real labels, then repeats the fit on labels simulated
    from the pooled factor, keeping the same sequences, lengths and masks."""
    sources = np.array([r["source"] for r in records])
    names = [s for s in sorted(set(sources)) if (sources == s).sum() >= 20]
    real = [[r["label"]] for r in records]
    pooled = best_factor(logp_grid(energies, kind, records, real)[:, :, 0].sum(axis=1))

    scale = load_scaled(energies, kind, pooled)
    labels = [real[n] + list(partition(r, scale)[0].pbacktrack(n_null)) for n, r in enumerate(records)]
    logp = logp_grid(energies, kind, records, labels)
    factors = np.array([[best_factor(logp[:, sources == s, j].sum(axis=1)) for s in names]
                        for j in range(1 + n_null)])
    observed, null = factors[0], factors[1:]
    spread_observed, spread_null = np.ptp(observed), np.ptp(null, axis=1)
    p_value = (1 + (spread_null >= spread_observed).sum()) / (1 + n_null)

    print(f"\nNull control, {kind} factor (pooled {pooled:.2f}, {n_null} simulated datasets)")
    print(f"{'database':9s} {'real':>5s}   95% range if all databases shared the pooled factor")
    for k, name in enumerate(names):
        lo, hi = np.percentile(null[:, k], [2.5, 97.5])
        print(f"{name:9s} {observed[k]:5.2f}   [{lo:.2f}, {hi:.2f}]")
    print(f"largest gap between databases: real {spread_observed:.2f}, "
          f"null 95th percentile {np.percentile(spread_null, 95):.2f}, p = {p_value:.4f}")
    return pooled, dict(zip(names, observed)), dict(names=names, observed=observed, null=null)


# ---------------------------------------------------------------- calibration
BINS = np.linspace(0, 1, 11)


def pair_probabilities(energies, theta, scale, rec, use_mask):
    # energies is either parameterisation; theta must belong to it
    """Probability of every possible pair, and whether the label contains it."""
    energies.load(theta)
    fc = partition(rec, scale, use_mask)[0]
    n = len(rec["seq"])
    upper = np.triu_indices(n, k=1)
    prob = np.array(fc.bpp())[1:n + 1, 1:n + 1][upper]
    truth = np.zeros((n, n), bool)
    pt = RNA.ptable(rec["label"])
    for i in range(1, n + 1):
        if pt[i] > i:
            truth[i - 1, pt[i] - 1] = True
    return prob, truth[upper]


def calibration(energies, fitted, records, theta_map, pooled, per_source, use_mask, path):
    """Reliability diagram: predicted pair probability against observed frequency."""
    map_name = f"{len(theta_map)}-parameter MAP"
    models = {                       # name: record -> (parameterisation, theta, global scale)
        "Turner 2004": lambda r: (energies, energies.turner, 1.0),
        "one pooled factor": lambda r: (energies, energies.turner, pooled),
        "factor per database": lambda r: (energies, energies.turner, per_source.get(r["source"], pooled)),
        map_name: lambda r: (fitted, theta_map, 1.0),
    }
    styles = [("#2a78d6", "o"), ("#eb6834", "s"), ("#1baf7a", "^"), ("#4a3aa7", "D")]
    groups = ["all"] + sorted(per_source)
    # per group and model: [number of pairs, sum of probabilities, number present] in each bin
    table = {(g, m): np.zeros((3, 10)) for g in groups for m in models}
    for name, setting in models.items():
        for rec in records:
            prob, truth = pair_probabilities(*setting(rec), rec, use_mask)
            b = np.clip(np.digitize(prob, BINS) - 1, 0, 9)
            row = np.array([np.bincount(b, w, minlength=10) for w in (np.ones_like(prob), prob, truth)])
            for g in ("all", rec["source"]):
                if g in groups:
                    table[g, name] += row

    print("\nCalibration error on test pairs (weighted mean |predicted - observed|, pairs with p >= 0.1)")
    print(f"{'database':9s}" + "".join(f"{m:>22s}" for m in models))
    cols = 3
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax, g in zip(axes.flat, groups):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--")
        errors = []
        for (name, _), (color, marker) in zip(models.items(), styles):
            count, p_sum, hits = table[g, name]
            ok = count >= 20
            ax.plot(p_sum[ok] / count[ok], hits[ok] / count[ok], marker=marker, color=color, lw=2, label=name)
            high = np.arange(10) >= 1
            errors.append(np.abs(p_sum - hits)[high].sum() / max(count[high].sum(), 1))
        print(f"{g:9s}" + "".join(f"{e:22.3f}" for e in errors))
        ax.set(title=g, xlim=(0, 1), ylim=(0, 1), aspect="equal",
               xlabel="predicted pair probability", ylabel="fraction in known structures")
        ax.grid(color="#eeeeee")
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


# ---------------------------------------------------------------- evaluation
def f1_score(rec):
    def pairs(structure):
        pt = RNA.ptable(structure)
        return {(i, pt[i]) for i in range(1, len(structure) + 1) if pt[i] > i}
    predicted = pairs(RNA.fold_compound(rec["seq"]).mfe()[0])
    true = pairs(rec["label"])
    return 2 * len(predicted & true) / (len(predicted) + len(true))


def scores(energies, theta, records):
    energies.load(theta)
    return (np.array([exact_logp(r) for r in records]), np.array([f1_score(r) for r in records]))


def bootstrap_ci(d, clusters, rng, n_boot=4000):
    """95% interval of the mean of d, resampling whole clusters."""
    ids, member = np.unique(clusters, return_inverse=True)
    totals, sizes = np.bincount(member, d), np.bincount(member)
    pick = rng.integers(0, len(ids), (n_boot, len(ids)))
    return np.percentile(totals[pick].sum(axis=1) / sizes[pick].sum(axis=1), [2.5, 97.5])


def evaluate(energies, theta, test):
    """Turner against the fit on held-out sequences, overall and per database, paired bootstrap."""
    base_logp, base_f1 = scores(energies, energies.prior_mean, test)
    fit_logp, fit_f1 = scores(energies, theta, test)
    sources = np.array([r["source"] for r in test])
    clusters = np.array([r["cluster"] for r in test])
    rng = np.random.default_rng(0)

    def change(d, i):
        lo, hi = bootstrap_ci(d, clusters[i], rng)
        return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    print("\nHeld-out: Turner -> fit, with 95% bootstrap CI of the change")
    for name in ["all"] + sorted(set(sources)):
        i = np.ones(len(test), bool) if name == "all" else sources == name
        print(f"{name:6s} n={i.sum():3d}  log P {base_logp[i].mean():7.2f} -> {fit_logp[i].mean():7.2f} "
              f"{change(fit_logp[i] - base_logp[i], i)}   F1 {base_f1[i].mean():.3f} -> {fit_f1[i].mean():.3f} "
              f"{change(fit_f1[i] - base_f1[i], i)}")


def per_database_fits(energies, train, test, n_samples, out):
    """Refit theta on one database at a time and test it on that database."""
    results = {}
    for source in sorted({r["source"] for r in train}):
        fit_on = [r for r in train if r["source"] == source]
        test_on = [r for r in test if r["source"] == source]
        if len(fit_on) < 20 or not test_on:
            continue
        print(f"\n=== {source}: {len(fit_on)} training sequences ===")
        theta, sd, _ = fit_map(energies, fit_on, n_samples)
        results[source] = (theta, sd)
        evaluate(energies, theta, test_on)
    print("\nMAP (Laplace sd) fitted per database")
    print(f"{'':16s}" + "".join(f"{s:>15s}" for s in results))
    for k, name in enumerate(energies.names):
        print(f"{name:16s}" + "".join(f"{t[k]:8.2f} ({sd[k]:.2f})" for t, sd in results.values()))
    np.savez(os.path.join(out, "per_database.npz"), names=energies.names,
             **{s: np.stack(v) for s, v in results.items()})


def transfer(energies, path, test):
    """Apply every database's fitted theta to every database's held-out sequences."""
    saved = np.load(path)
    assert len(saved["names"]) == len(energies.names), "file was fitted with a different --model"
    fits = {name: saved[name][0] for name in saved.files if name != "names"}
    pooled = os.path.join(os.path.dirname(path), "posterior.npz")
    if os.path.exists(pooled):
        fits["pooled"] = np.load(pooled)["map"]
    sources = np.array([r["source"] for r in test])
    clusters = np.array([r["cluster"] for r in test])
    targets = [s for s in sorted(set(sources)) if (sources == s).sum() >= 10]
    base = scores(energies, energies.prior_mean, test)          # (log P, F1) under Turner
    fitted = {name: scores(energies, theta, test) for name, theta in fits.items()}
    rng = np.random.default_rng(0)
    for m, title in ((1, "MFE F1"), (0, "log P")):
        print(f"\nChange in held-out {title} from Turner (* = 95% bootstrap CI excludes 0)")
        print(f"{'fitted on / tested on':22s}" + "".join(f"{t:>10s}" for t in targets))
        print(f"{'Turner value':22s}" + "".join(f"{base[m][sources == t].mean():10.3f}" for t in targets))
        for name in fits:
            cells = []
            for t in targets:
                d = (fitted[name][m] - base[m])[sources == t]
                lo, hi = bootstrap_ci(d, clusters[sources == t], rng)
                cells.append(f"{d.mean():+.3f}{'*' if lo > 0 or hi < 0 else ' '}")
            print(f"{name:22s}" + "".join(f"{c:>10s}" for c in cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dbn_dir")
    parser.add_argument("--model", choices=["stacks", "loops"], default="stacks")
    parser.add_argument("--per_database", action="store_true", help="also fit each database separately")
    parser.add_argument("--n", type=int, default=600)
    parser.add_argument("--max_len", type=int, default=200)
    parser.add_argument("--max_per_source", type=int, default=0)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results_numpyro")
    parser.add_argument("--map_file", help="posterior.npz with a 'map' entry: skip MAP and NUTS")
    parser.add_argument("--null", type=int, help="simulated datasets (default 200 for stacks, 0 for loops)")
    parser.add_argument("--unmasked_calibration", action="store_true",
                        help="calibrate without the label-derived constraints")
    parser.add_argument("--no_mask", action="store_true",
                        help="drop the label-derived constraints from every analysis")
    parser.add_argument("--transfer", metavar="PER_DATABASE_NPZ",
                        help="only test each database's saved fit on every database")
    parser.add_argument("--cluster_split", type=float, metavar="SIMILARITY",
                        help="keep sequences with 5-mer Jaccard above this on the same side (try 0.2)")
    args = parser.parse_args()
    if args.null is None:
        args.null = 200 if args.model == "stacks" else 0
    RNA.init_rand(args.seed)
    os.makedirs(args.out, exist_ok=True)

    stacks = Energies()                   # also used for the one-parameter scale factors
    energies = LoopFactors() if args.model == "loops" else stacks
    stacks.load(stacks.turner)
    train, test = load_data(args)
    print("sequences with masked positions:",
          dict(Counter(r["source"] for r in train + test if "x" in r["mask"])))
    if args.no_mask:                      # after load_data, so the train/test split is unchanged
        for r in train + test:
            r["mask"] = "." * len(r["seq"])
    if args.transfer:
        transfer(energies, args.transfer, test)
        return
    if args.model == "loops":
        energies.check(train)

    if args.map_file:
        theta_map = np.load(args.map_file)["map"]
        assert len(theta_map) == len(energies.names), "map_file was fitted with a different --model"
    else:
        theta_map, laplace_sd, data = fit_map(energies, train, args.samples)
        draws = run_nuts(data, theta_map, args.seed)
        print(f"\n{'parameter':16s} {'Turner':>7s} {'MAP':>7s} {'sd':>6s} {'mean':>7s} {'sd':>6s}")
        for k, name in enumerate(energies.names):
            print(f"{name:16s} {energies.prior_mean[k]:7.2f} {theta_map[k]:7.2f} {laplace_sd[k]:6.3f} "
                  f"{draws[:, k].mean():7.2f} {draws[:, k].std():6.3f}")
        if args.model == "loops":
            print("\nposterior correlations (order as above)")
            print(np.array2string(np.corrcoef(draws.T), precision=2, suppress_small=True))
        np.savez(os.path.join(args.out, "posterior.npz"), classes=energies.names,
                 theta0=energies.prior_mean, map=theta_map, draws=draws)

    evaluate(energies, theta_map, test)
    if args.per_database:
        per_database_fits(energies, train, test, args.samples, args.out)

    # factors are fitted on the training set; calibration is measured on the test set
    results = {kind: null_control(stacks, kind, train, args.null) for kind in ("global", "stack")} \
        if args.null else {}
    if results:
        pooled, per_source, _ = results["global"]
        for kind, (_, _, arrays) in results.items():
            np.savez(os.path.join(args.out, f"null_{kind}.npz"), **arrays)
    else:
        sources = np.array([r["source"] for r in train])
        grid = logp_grid(stacks, "global", train, [[r["label"]] for r in train])[:, :, 0]
        pooled = best_factor(grid.sum(axis=1))
        per_source = {s: best_factor(grid[:, sources == s].sum(axis=1))
                      for s in sorted(set(sources)) if (sources == s).sum() >= 20}
    calibration(stacks, energies, test, theta_map, pooled, per_source, not args.unmasked_calibration,
                os.path.join(args.out, "calibration.png"))


if __name__ == "__main__":
    main()