"""Do folding energies that depend on the sequence beat one shared set?

    e_n      = standardised principal components of the RNA-FM embedding of x_n
    mu       ~ Normal(1, 0.3)           shared loop-type factors (5)
    W        ~ Normal(0, w_sd)          how they depend on the embedding (pcs x 5)
    theta_n  = mu + e_n W
    s_n      ~ Boltzmann(x_n, theta_n)

Three fits on the same split: pooled (no embedding), embedding, and shuffled embedding (control).
The model and data utilities are reused from b_turner.py.

Besides the held-out table it writes, into --out:
    mu_moved.png        posterior of each loop factor in every fit, against Turner (1) and the prior
    W_moved.png         posterior mean of W (embedding fit next to the shuffled control); * = 90% interval excludes 0
    theta_by_source.png the theta_n each test sequence ended up with, grouped by database
    mixing_<fit>.png    trace plots, r_hat and effective sample size (plus an ArviZ rank plot if installed)
    arviz_*.png         ArviZ: prior vs posterior (mu, W), forest plots, pair plot of mu, ESS evolution, autocorrelation
    calibration.png     reliability diagrams on held-out pairs: Turner, pooled, embedding, shuffled
    model_performance.png paired held-out changes vs Turner with 95% cluster-bootstrap intervals

The terminal report also scores two structures built from the pair probabilities instead of the single
lowest-energy structure: the centroid (pairs with p > 0.5) and maximum-expected-accuracy (MEA) structures
at several gamma (larger gamma = more pairs). Gamma is swept, not tuned on the test set.

usage: python turner_embedding.py data/dbnFiles --n 1000 --max_per_source 150 \
           --cluster_split 0.2 --no_mask --out embedding
"""
import argparse
import os

# pyrefly: ignore[missing-import]
import b_turner as T
import jax
import jax.numpy as jnp
import matplotlib
import numpy as np
import numpyro
import numpyro.distributions as dist
import RNA
from jax.scipy.special import logsumexp
from numpyro.infer import MCMC, NUTS, Predictive, init_to_value
from numpyro.infer.util import log_density
from scipy.optimize import minimize

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:                                  # optional: only used for the energy and rank plots
    import arviz as az
except ImportError:
    az = None

COLORS = {
    "Turner": "#7a7a7a",
    "pooled": "#eb6834",
    "embedding": "#2a78d6",
    "shuffled": "#1baf7a",
}
MARKERS = {
    "Turner": "x",
    "pooled": "s",
    "embedding": "o",
    "shuffled": "^",
}


# ---------------------------------------------------------------- embeddings
def embed(records, model_name, cache):
    """Mean over nucleotides of the last RNA-FM layer, one vector per sequence (cached)."""
    saved = dict(np.load(cache)) if os.path.exists(cache) else {}
    missing = [r["seq"] for r in records if r["seq"] not in saved]
    if missing:
        import torch
        from multimolecule import RnaFmModel, RnaTokenizer
        tokenizer = RnaTokenizer.from_pretrained(model_name)
        model = RnaFmModel.from_pretrained(model_name).eval()
        for k, seq in enumerate(missing):
            with torch.no_grad():
                hidden = model(**tokenizer(seq, return_tensors="pt")).last_hidden_state[0]
            saved[seq] = hidden[1:len(seq) + 1].mean(dim=0).numpy()  # drop <cls> and <eos>
            if (k + 1) % 100 == 0:
                print(f"embedded {k + 1}/{len(missing)}", flush=True)
        np.savez(cache, **saved)
    return np.array([saved[r["seq"]] for r in records], float)


def principal_components(train, test, n):
    """PCA learned on the training embeddings only, each component scaled to unit variance."""
    mean = train.mean(axis=0)
    _, singular, vt = np.linalg.svd(train - mean, full_matrices=False)
    scale = singular[:n] / np.sqrt(len(train) - 1)
    kept_variance = (singular[:n] ** 2).sum() / (singular ** 2).sum()
    print(f"{n} components keep {kept_variance:.0%} of the variance")
    return (
        (train - mean) @ vt[:n].T / scale,
        (test - mean) @ vt[:n].T / scale,
    )


# ---------------------------------------------------------------- model
def model(sampled, observed, theta_ref, e, w_sd):
    """sampled (N,S,5) drawn at theta_ref (N,5); observed (N,5); e (N,K), K = 0 means pooled."""
    mu = numpyro.sample("mu", dist.Normal(1.0, 0.15).expand([5]).to_event(1))
    theta = jnp.broadcast_to(mu, observed.shape)
    if e.shape[1]:
        W = numpyro.sample("W", dist.Normal(0.0, w_sd).expand([e.shape[1], 5]).to_event(2))
        theta = theta + e @ W
    delta = theta - theta_ref
    log_z = (
        logsumexp(-jnp.einsum("nsk,nk->ns", sampled, delta) / T.KT, axis=1)
        - jnp.log(sampled.shape[1])
    )
    log_likelihood = jnp.sum(
        -jnp.sum(observed * delta, axis=1) / T.KT - log_z
    )
    numpyro.factor("log_likelihood", log_likelihood)


def thetas(params, e):
    mu, W = params
    return np.clip(mu + e @ W, 0.05, 2.5)


def sample_at(loops, records, theta, n_samples):
    """Structures for each sequence under that sequence's own parameters."""
    out = []
    for rec, t in zip(records, theta):
        loops.load(t)
        out.append(T.partition(rec)[0].pbacktrack(n_samples))
    return out


def fit(loops, records, e, observed, start, n_samples, w_sd, max_rounds=25):
    """MAP by alternating sampling at theta_ref and optimising within a trust box."""
    K = e.shape[1]
    params, radius = start, 0.15

    def unpack_params(flat_params):
        parameters = {"mu": flat_params[:5]}
        if K:
            parameters["W"] = flat_params[5:].reshape(K, 5)
        return parameters

    for rnd in range(max_rounds):
        ref = np.round(thetas(params, e), 2)
        structures = sample_at(loops, records, ref, n_samples)
        sampled = jnp.array(loops.features(records, structures))
        data = (sampled, jnp.array(observed), jnp.array(ref), jnp.array(e), w_sd)

        def objective(flat_params):
            return -log_density(model, data, {}, unpack_params(flat_params))[0]

        loss = jax.jit(jax.value_and_grad(objective))
        p0 = np.concatenate([params[0], params[1].ravel()])
        while True:
            box = (
                [(v - radius, v + radius) for v in p0[:5]]
                + [(v - radius / 3, v + radius / 3) for v in p0[5:]]
            )

            def value_and_gradient(flat_params):
                return tuple(np.array(value, float) for value in loss(flat_params))

            p = minimize(
                value_and_gradient,
                p0,
                jac=True,
                method="L-BFGS-B",
                bounds=box,
            ).x
            new = (p[:5], p[5:].reshape(K, 5))
            delta = thetas(new, e) - ref
            weights = jax.nn.softmax(
                -jnp.einsum("nsk,nk->ns", sampled, delta) / T.KT,
                axis=1,
            )
            ess = np.array(1 / (weights ** 2).sum(axis=1)) / n_samples
            if (ess.min() >= 0.02 and np.median(ess) >= 0.2) or radius < 0.01:
                break
            radius /= 2
        shift = np.abs(delta).max()
        print(
            f"  round {rnd}: max change in any theta_n {shift:.3f}, "
            f"min ESS fraction {ess.min():.2f}",
            flush=True,
        )
        params = new
        if shift < 0.03 and ess.min() > 0.05:
            break
        if ess.min() >= 0.3 and np.median(ess) >= 0.8:
            radius = min(1.5 * radius, 0.3)
    else:
        print("  WARNING: did not converge")
    return params, data


def run_nuts(data, params, seed, names):
    init = {"mu": jnp.array(params[0])}
    if params[1].size:
        init["W"] = jnp.array(params[1])
    mcmc = MCMC(
        NUTS(model, dense_mass=True, init_strategy=init_to_value(values=init)),
        num_warmup=500,
        num_samples=1000,
        num_chains=4,
        chain_method="parallel",
    )
    mcmc.run(jax.random.PRNGKey(seed), *data)
    chains = {
        key: np.array(value)
        for key, value in mcmc.get_samples(group_by_chain=True).items()
    }  # (chain, draw, ...)
    summary = numpyro.diagnostics.summary(chains)
    print(
        f"  NUTS: max r_hat {max(np.max(v['r_hat']) for v in summary.values()):.3f}, "
        f"min ESS {min(np.min(v['n_eff']) for v in summary.values()):.0f}, "
        f"divergences {int(mcmc.get_extra_fields()['diverging'].sum())}"
    )
    idata = None
    if az is not None:
        try:                          # prior draws let ArviZ draw prior-versus-posterior plots
            prior = Predictive(model, num_samples=500)(jax.random.PRNGKey(seed + 1), *data)
            K = data[3].shape[1]
            coords = {"factor": names, "pc": [f"PC{k + 1}" for k in range(K)]}
            dims = {"mu": ["factor"], **({"W": ["pc", "factor"]} if K else {})}
            idata = az.from_numpyro(
                mcmc,
                coords=coords,
                dims=dims,
                prior={
                    key: np.array(value)[None]
                    for key, value in prior.items()
                    if key in dims
                },
            )
        except Exception as err:
            print(f"  (ArviZ conversion skipped: {err})")
    return chains, idata


# ---------------------------------------------------------------- evaluation
GAMMAS = (0.5, 1.0, 2.0, 4.0)


def mfe_metrics(rec):
    return structure_metrics(RNA.fold_compound(rec["seq"]).mfe()[0], rec)


def structure_metrics(structure, rec):
    """Base-pair precision, recall and F1 of a predicted structure, plus per-nucleotide paired/unpaired accuracy.

    Pair-level accuracy is not reported: almost every possible pair is absent, so it is ~99% for any model."""
    n = len(rec["seq"])
    predicted_table = list(RNA.ptable(structure))
    true_table = list(RNA.ptable(rec["label"]))

    def base_pairs(pair_table):
        return {
            (i, pair_table[i])
            for i in range(1, n + 1)
            if pair_table[i] > i
        }

    predicted = base_pairs(predicted_table)
    true = base_pairs(true_table)
    hits = len(predicted & true)
    precision = hits / len(predicted) if predicted else 0.0
    recall = hits / len(true)
    f1 = 2 * hits / (len(predicted) + len(true))
    accuracy = np.mean(
        [
            (predicted_table[i] > 0) == (true_table[i] > 0)
            for i in range(1, n + 1)
        ]
    )
    return precision, recall, f1, accuracy


def score(loops, records, theta):
    """Per sequence: log P(label), MFE F1, and calibration bins of pair probabilities.

    Also returns the bins of every sequence, shape (N, 3, 10) = (all pairs, sum of p, true pairs) per bin,
    an (N, 3) array of MFE precision, recall and per-nucleotide accuracy, and a dict of (N, 4) arrays
    (precision, recall, F1, nt accuracy) for the centroid and MEA structures."""
    logp, extra, per_sequence = [], [], []
    ensemble = {"centroid": [], **{f"MEA g={g:g}": [] for g in GAMMAS}}
    for rec, t in zip(records, theta):
        loops.load(t)
        logp.append(T.exact_logp(rec))
        extra.append(mfe_metrics(rec))
        fc = T.partition(rec)[0]
        ensemble["centroid"].append(structure_metrics(fc.centroid()[0], rec))
        for g in GAMMAS:
            ensemble[f"MEA g={g:g}"].append(structure_metrics(fc.MEA(g)[0], rec))
        n = len(rec["seq"])
        upper = np.triu_indices(n, k=1)
        prob = np.array(fc.bpp())[1:n + 1, 1:n + 1][upper]
        pt = list(RNA.ptable(rec["label"]))
        true = np.array([pt[i + 1] == j + 1 for i, j in zip(*upper)])
        b = np.clip((prob * 10).astype(int), 0, 9)
        per_sequence.append(
            [
                np.bincount(b, weights, minlength=10)
                for weights in (np.ones_like(prob), prob, true)
            ]
        )
    per_sequence = np.array(per_sequence)
    precision, recall, f1, accuracy = np.array(extra).T
    return (
        np.array(logp),
        f1,
        calibration_error(per_sequence.sum(axis=0)),
        per_sequence,
        np.stack([precision, recall, accuracy], axis=1),
        {key: np.array(value) for key, value in ensemble.items()},
    )


def calibration_error(bins):
    """Weighted mean |predicted - observed| over pairs with p >= 0.1 (bins is (3, 10))."""
    count, p_sum, hits = bins
    return np.abs(p_sum - hits)[1:].sum() / count[1:].sum()


METRICS = {
    "log P": lambda result: result[0],
    "F1": lambda result: result[1],
    "precision": lambda result: result[4][:, 0],
    "recall": lambda result: result[4][:, 1],
    "nt acc": lambda result: result[4][:, 2],
}


def report(results, test):
    sources = np.array([r["source"] for r in test])
    clusters = np.array([r["cluster"] for r in test])
    rng = np.random.default_rng(0)
    print(
        f"\n{'model':12s} {'log P':>8s} {'F1':>7s} {'precision':>10s} "
        f"{'recall':>8s} {'nt acc':>7s} {'calib. error':>13s}   "
        "(held-out, MFE structure)"
    )
    for name, result in results.items():
        cells = [METRICS[m](result).mean() for m in METRICS]
        print(
            f"{name:12s} {cells[0]:8.2f} {cells[1]:7.3f} "
            f"{cells[2]:10.3f} {cells[3]:8.3f} {cells[4]:7.3f} "
            f"{result[2]:13.3f}"
        )
    intervals = {}
    for other in [n for n in ("Turner", "pooled", "shuffled") if n in results]:
        print(f"\nembedding minus {other}, 95% cluster bootstrap")
        for group in ["all"] + sorted(set(sources)):
            i = np.ones(len(test), bool) if group == "all" else sources == group
            if i.sum() < 10:
                continue
            cells = {}
            for label, get in METRICS.items():
                d = (
                    get(results["embedding"]) - get(results[other])
                )[i]
                lo, hi = T.bootstrap_ci(d, clusters[i], rng)
                cells[label] = f"{label} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                if group == "all":
                    intervals[other, label] = lo
            print(f"{group:6s} " + "   ".join(cells[m] for m in ("log P", "F1")))
            print(
                f"{'':6s} "
                + "   ".join(cells[m] for m in ("precision", "recall", "nt acc"))
            )
    # Turner is the baseline, not a control.
    keep = all(
        intervals[other, "log P"] > 0
        for other in ("pooled", "shuffled")
        if (other, "log P") in intervals
    )
    print(
        "\nVERDICT (set in advance: keep only if held-out log P beats every control, CI above 0): "
        + ("KEEP the embedding model" if keep else "ROLL BACK, the embedding does not add enough")
    )


def report_ensemble(results, test):
    """Structures built from pair probabilities (centroid, MEA) next to the MFE structure, same metrics."""
    sources = np.array([r["source"] for r in test])
    clusters = np.array([r["cluster"] for r in test])
    rng = np.random.default_rng(0)
    kinds = ["MFE"] + list(results["embedding"][5])
    # (precision, recall, F1) per sequence for any structure kind
    def structure_metrics_for(result, kind):
        if kind == "MFE":
            return np.stack(
                [result[4][:, 0], result[4][:, 1], result[1]],
                axis=1,
            )
        return result[5][kind][:, :3]

    print("\nStructures from pair probabilities (held-out): F1 / precision / recall")
    print(f"{'structure':12s}" + "".join(f"{m:>26s}" for m in results))
    for kind in kinds:
        cells = []
        for r in results.values():
            p, rc, f1 = structure_metrics_for(r, kind).mean(axis=0)
            cells.append(f"{f1:.3f} / {p:.3f} / {rc:.3f}")
        print(f"{kind:12s}" + "".join(f"{c:>26s}" for c in cells))
    for other in [n for n in ("Turner", "pooled") if n in results]:
        print(
            f"\nembedding minus {other}, 95% cluster bootstrap "
            "(per-database F1: * = interval excludes 0)"
        )
        for kind in kinds:
            d = (
                structure_metrics_for(results["embedding"], kind)
                - structure_metrics_for(results[other], kind)
            )
            cells = []
            for idx, label in ((2, "F1"), (0, "precision"), (1, "recall")):
                col = d[:, idx]
                lo, hi = T.bootstrap_ci(col, clusters, rng)
                cells.append(
                    f"{label} {col.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
                )
            by_db = []
            for group in sorted(set(sources)):
                i = sources == group
                if i.sum() < 10:
                    continue
                lo, hi = T.bootstrap_ci(d[i, 2], clusters[i], rng)
                marker = "*" if lo > 0 or hi < 0 else " "
                by_db.append(f"{group} {d[i, 2].mean():+.3f}{marker}")
            print(f"{kind:12s}" + "   ".join(cells))
            print(f"{'':12s}by database: " + "  ".join(by_db))


def plot_model_performance(results, test, path):
    """Compare paired held-out metric changes against Turner with cluster-bootstrap intervals."""
    metrics = [
        ("log P (nats)", lambda r: r[0], 1, 1),
        ("MFE F1 (pp)", lambda r: r[1], 100, 1),
        ("MFE precision (pp)", lambda r: r[4][:, 0], 100, 1),
        ("MFE recall (pp)", lambda r: r[4][:, 1], 100, 1),
        ("MFE nucleotide accuracy (pp)", lambda r: r[4][:, 2], 100, 1),
        ("Calibration error (pp)", None, 100, -1),
    ]
    clusters = np.array([r["cluster"] for r in test])
    models = [(name, result) for name, result in results.items() if name != "Turner"]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), layout="constrained")
    reference = results["Turner"]
    for ax, (label, get, scale, direction) in zip(axes.flat, metrics):
        for i, (name, result) in enumerate(models):
            if get is None:
                mean, (lo, hi) = _bootstrap_calibration_improvement(
                    reference[3], result[3], clusters, rng
                )
                mean, lo, hi = mean * scale, lo * scale, hi * scale
            else:
                delta = (get(result) - get(reference)) * direction
                mean = delta.mean() * scale
                lo, hi = T.bootstrap_ci(delta, clusters, rng) * scale
            ax.errorbar(
                mean,
                i,
                xerr=[[max(0, mean - lo)], [max(0, hi - mean)]],
                fmt="o",
                color=COLORS[name],
                capsize=3,
                markersize=6,
                linestyle="none",
            )
        ax.axvline(0, color="0.4", ls=":", lw=1)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([name for name, _ in models])
        ax.set_title(label)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.set_xlabel("Change vs Turner (positive = better)")
    fig.suptitle("Paired held-out model differences (95% cluster-bootstrap intervals)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _bootstrap_calibration_improvement(reference, candidate, clusters, rng, n_boot=4000):
    """Return calibration-error improvement and its paired cluster-bootstrap interval."""
    cluster_ids = np.unique(clusters)
    ref_bins = np.stack([reference[clusters == c].sum(axis=0) for c in cluster_ids])
    candidate_bins = np.stack([candidate[clusters == c].sum(axis=0) for c in cluster_ids])
    improvement = (
        calibration_error(reference.sum(axis=0))
        - calibration_error(candidate.sum(axis=0))
    )
    picks = rng.integers(0, len(cluster_ids), size=(n_boot, len(cluster_ids)))
    ref_totals, candidate_totals = ref_bins[picks].sum(axis=1), candidate_bins[picks].sum(axis=1)

    def errors(bins):
        count, p_sum, hits = bins[:, 0], bins[:, 1], bins[:, 2]
        return np.abs(p_sum[:, 1:] - hits[:, 1:]).sum(axis=1) / count[:, 1:].sum(axis=1)

    intervals = np.percentile(errors(ref_totals) - errors(candidate_totals), [2.5, 97.5])
    return improvement, intervals


# ---------------------------------------------------------------- diagnostics
def posterior_stats(draws):
    """Mean and 90% interval over (chain, draw) of an array shaped (chain, draw, ...)."""
    flat = draws.reshape(-1, *draws.shape[2:])
    return flat.mean(axis=0), np.percentile(flat, 5, axis=0), np.percentile(flat, 95, axis=0)


def mixing(name, chains, idata, names, out):
    """Trace plots (chains overlaid) of mu and of the five W entries furthest from zero, with r_hat and ESS."""
    stats = numpyro.diagnostics.summary(chains)
    panels = [
        (
            f"mu[{names[i]}]",
            chains["mu"][..., i],
            stats["mu"]["r_hat"][i],
            stats["mu"]["n_eff"][i],
        )
        for i in range(5)
    ]
    if "W" in chains:
        W = chains["W"]
        for flat in np.argsort(-np.abs(W.mean(axis=(0, 1))).ravel())[:5]:
            k, i = divmod(int(flat), 5)
            panels.append(
                (
                    f"W[PC{k + 1}, {names[i]}]",
                    W[:, :, k, i],
                    stats["W"]["r_hat"][k, i],
                    stats["W"]["n_eff"][k, i],
                )
            )
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(8, 1.2 * len(panels)),
        sharex=True,
        squeeze=False,
    )
    for ax, (label, x, r_hat, n_eff) in zip(axes[:, 0], panels):
        for chain in x:
            ax.plot(chain, lw=0.6, alpha=0.8)
        ax.set_ylabel(
            label,
            rotation=0,
            ha="right",
            va="center",
            fontsize=8,
        )
        ax.text(
            1.01,
            0.5,
            f"r_hat {r_hat:.3f}\nESS {n_eff:.0f}",
            transform=ax.transAxes,
            va="center",
            fontsize=8,
        )
    axes[-1, 0].set_xlabel("draw")
    fig.suptitle(f"{name}: NUTS traces, one colour per chain")
    fig.savefig(os.path.join(out, f"mixing_{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    if "W" in stats:
        bad = int((np.asarray(stats["W"]["r_hat"]) > 1.01).sum())
        print(f"  W entries with r_hat > 1.01: {bad} of {stats['W']['r_hat'].size}")
    if idata is not None:
        save_arviz(
            os.path.join(out, f"mixing_{name}_rank.png"),
            lambda: az.plot_rank(idata, var_names=["mu"]),
        )


def save_arviz(path, make):
    """Run one ArviZ plot and save the current figure; a failure only skips that plot."""
    try:
        make()
        plt.gcf().savefig(path, dpi=150, bbox_inches="tight")
    except Exception as err:
        print(f"  (ArviZ plot {os.path.basename(path)} skipped: {err})")
    plt.close("all")


def arviz_plots(idatas, out):
    """Extra ArviZ views of the fits (ArviZ 1.x names; each plot is skipped if the call fails)."""
    if az is None:
        print("ArviZ not installed: skipping the extra plots")
        return
    idatas = {k: v for k, v in idatas.items() if v is not None}
    colours = ["blue", "orange", "green", "red"]
    def plot_path(tag):
        return os.path.join(out, f"arviz_{tag}.png")

    tidy = {"layout": "constrained"}

    def forest(models, var, size, title):
        az.plot_forest(
            models,
            var_names=[var],
            combined=True,
            figure_kwargs={"figsize": size},
        )
        key = ", ".join(f"{c} = {n}" for c, n in zip(colours, models))
        plt.gcf().suptitle(f"{title} ({key})", y=0.93)

    if "embedding" in idatas:
        e = idatas["embedding"]
        pcs = e.posterior["W"].shape[2]
        save_arviz(
            plot_path("prior_posterior_mu"),
            lambda: az.plot_prior_posterior(
                e,
                var_names=["mu"],
                figure_kwargs=tidy,
            ),
        )
        save_arviz(
            plot_path("prior_posterior_W"),
            lambda: az.plot_prior_posterior(
                e,
                var_names=["W"],
                figure_kwargs={
                    "layout": "constrained",
                    "figsize": (16, 2.5 * pcs + 1),
                },
            ),
        )
        save_arviz(plot_path("pair_mu"), lambda: az.plot_pair(e, var_names=["mu"]))
        save_arviz(
            plot_path("ess_evolution"),
            lambda: az.plot_ess_evolution(
                e,
                var_names=["mu"],
                figure_kwargs=tidy,
            ),
        )
        save_arviz(
            plot_path("autocorr_mu"),
            lambda: az.plot_autocorr(
                e,
                var_names=["mu"],
                figure_kwargs=tidy,
            ),
        )
    save_arviz(
        plot_path("forest_mu"),
        lambda: forest(idatas, "mu", (7, 5), "mu, 94% intervals"),
    )
    two = {n: idatas[n] for n in ("embedding", "shuffled") if n in idatas}
    if len(two) == 2:
        pcs = two["embedding"].posterior["W"].shape[2]
        save_arviz(
            plot_path("forest_W"),
            lambda: forest(
                two,
                "W",
                (7, 2 + 1.75 * pcs),
                "W, 94% intervals",
            ),
        )


def plot_mu(fits, names, path):
    """Where each loop factor ended up: posterior mean and 90% interval in every fit."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axvspan(0.7, 1.3, color="0.9", label="prior, 1 sd")
    ax.axvline(1.0, color=COLORS["Turner"], ls=":", label="Turner 2004")
    offsets = np.linspace(-0.2, 0.2, len(fits))
    for off, (name, chains) in zip(offsets, fits.items()):
        mean, lo, hi = posterior_stats(chains["mu"])
        y = np.arange(5) + off
        ax.errorbar(
            mean,
            y,
            xerr=[mean - lo, hi - mean],
            fmt=MARKERS[name],
            color=COLORS[name],
            ms=6,
            capsize=2,
            label=name,
        )
    ax.set_yticks(range(5))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("loop factor (multiplies every Turner energy of that type)")
    ax.set_title("Where mu moved, 90% posterior interval")
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_W(fits, names, path):
    """Posterior mean of W for the embedding fit and the shuffled control, on one colour scale."""
    shown = {n: fits[n] for n in ("embedding", "shuffled") if n in fits}
    stats = {n: posterior_stats(c["W"]) for n, c in shown.items()}
    vmax = max(np.abs(m).max() for m, _, _ in stats.values())
    fig, axes = plt.subplots(
        1,
        len(shown),
        figsize=(4.4 * len(shown) + 1, 5.4),
        squeeze=False,
        sharey=True,
        layout="constrained",
    )
    for ax, (name, (mean, lo, hi)) in zip(axes[0], stats.items()):
        sure = (lo > 0) | (hi < 0)
        image = ax.imshow(mean, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for k, i in zip(*np.where(sure)):
            ax.text(i, k, "*", ha="center", va="center", fontsize=16)
        ax.set_xticks(range(5))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_yticks(range(mean.shape[0]))
        ax.set_yticklabels([f"PC{k + 1}" for k in range(mean.shape[0])])
        ax.set_title(f"{name}\n{int(sure.sum())} of {sure.size} entries clear of 0")
        print(
            f"  {name}: {int(sure.sum())} of {sure.size} "
            "W entries have a 90% interval excluding 0"
        )
    fig.colorbar(image, ax=axes, label="change in factor per 1 sd along that component")
    fig.suptitle("Posterior mean of W   (* = 90% interval excludes 0; PC signs are arbitrary)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_theta_by_source(theta, sources, mu_pooled, names, path):
    """The five factors each held-out sequence received from the embedding model, grouped by database."""
    groups = [s for s in sorted(set(sources)) if (sources == s).sum() >= 5]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), sharey=True, layout="constrained")
    for i, ax in enumerate(axes):
        ax.axhline(1.0, color=COLORS["Turner"], ls=":", label="Turner")
        ax.axhline(mu_pooled[i], color=COLORS["pooled"], ls="--", label="pooled fit")
        ax.boxplot(
            [theta[sources == group, i] for group in groups],
            widths=0.6,
            medianprops={"color": "black"},
        )
        ax.set_xticks(range(1, len(groups) + 1))
        ax.set_xticklabels(groups, rotation=45, ha="right")
        ax.set_title(names[i])
    axes[0].set_ylabel("theta_n (test sequences)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Factors the embedding model assigns to held-out sequences, by database")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_calibration(results, test, path):
    """Reliability diagrams on held-out pairs: predicted probability against how often the pair is real."""
    sources = np.array([r["source"] for r in test])
    groups = ["all"] + [s for s in sorted(set(sources)) if (sources == s).sum() >= 10]
    cols = min(3, len(groups))
    rows = int(np.ceil(len(groups) / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.2 * cols, 4.4 * rows),
        squeeze=False,
        layout="constrained",
    )
    print(
        "\nCalibration error on held-out pairs "
        "(weighted mean |predicted - observed|, pairs with p >= 0.1)"
    )
    print(f"{'group':8s}" + "".join(f"{m:>12s}" for m in results))
    for ax, group in zip(axes.flat, groups):
        pick = np.ones(len(test), bool) if group == "all" else sources == group
        ax.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1)
        errors = {}
        for name, (_, _, _, per_sequence, _, _) in results.items():
            count, p_sum, hits = per_sequence[pick].sum(axis=0)
            errors[name] = calibration_error(np.array([count, p_sum, hits]))
            ok = count >= 20
            ax.plot(
                p_sum[ok] / count[ok],
                hits[ok] / count[ok],
                MARKERS[name] + "-",
                color=COLORS[name],
                ms=5,
                lw=1,
                label=f"{name} ({errors[name]:.3f})",
            )
        print(f"{group:8s}" + "".join(f"{errors[m]:12.3f}" for m in results))
        ax.set_title(f"{group}  (n = {int(pick.sum())} sequences)")
        ax.set_xlabel("predicted pair probability")
        ax.set_ylabel("fraction that are real pairs")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    for ax in axes.flat[len(groups):]:
        ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dbn_dir")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_per_source", type=int, default=0)
    ap.add_argument("--cluster_split", type=float)
    ap.add_argument("--no_mask", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--pcs", type=int, default=10)
    ap.add_argument("--w_sd", type=float, default=0.1)
    ap.add_argument("--model_name", default="multimolecule/rnafm")
    ap.add_argument("--no_shuffle", action="store_true", help="skip the shuffled control")
    ap.add_argument("--out", default="embedding")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    RNA.init_rand(args.seed)

    loops = T.LoopFactors()
    RNA.params_load_RNA_Turner2004()
    train, test = T.load_data(args)
    if args.no_mask:
        for r in train + test:
            r["mask"] = "." * len(r["seq"])

    raw = embed(
        train + test,
        args.model_name,
        os.path.join(args.out, "rnafm_cache.npz"),
    )
    e_train, e_test = principal_components(
        raw[:len(train)],
        raw[len(train):],
        args.pcs,
    )
    observed = loops.features(train, [[r["label"]] for r in train])[:, 0]

    mixed = np.random.default_rng(args.seed + 1).permutation(len(train) + len(test))
    shuffled = np.concatenate([e_train, e_test])[mixed]
    inputs = {
        "pooled": (np.zeros((len(train), 0)), np.zeros((len(test), 0))),
        "embedding": (e_train, e_test),
    }
    if not args.no_shuffle:
        inputs["shuffled"] = (shuffled[:len(train)], shuffled[len(train):])

    results, mu_pooled, saved, fits, idatas = {}, np.ones(5), {}, {}, {}
    for name, (e_fit, e_eval) in inputs.items():
        print(f"\nfitting: {name}", flush=True)
        start = (mu_pooled, np.zeros((e_fit.shape[1], 5)))
        params, data = fit(
            loops,
            train,
            e_fit,
            observed,
            start,
            args.samples,
            args.w_sd,
        )
        draws, idata = run_nuts(data, params, args.seed, loops.names)
        fits[name], idatas[name] = draws, idata
        mixing(name, draws, idata, loops.names, args.out)
        if name == "pooled":
            mu_pooled = params[0]
        theta_test = thetas(params, e_eval)
        results[name] = score(loops, test, theta_test)
        print(
            "  mu: "
            + "  ".join(f"{k} {v:.2f}" for k, v in zip(loops.names, params[0]))
        )
        if e_fit.shape[1]:
            print(
                "  spread of theta_n across test sequences (sd): "
                + "  ".join(
                    f"{k} {v:.2f}"
                    for k, v in zip(loops.names, theta_test.std(axis=0))
                )
            )
        saved.update(
            {
                f"{name}_mu": params[0],
                f"{name}_W": params[1],
                f"{name}_theta_test": theta_test,
                **{f"{name}_draws_{k}": v for k, v in draws.items()},
            }
        )

    results = {"Turner": score(loops, test, np.ones((len(test), 5))), **results}
    report(results, test)
    report_ensemble(results, test)

    print("\nDiagnostic plots")
    plot_model_performance(
        results,
        test,
        os.path.join(args.out, "model_performance.png"),
    )
    plot_mu(fits, loops.names, os.path.join(args.out, "mu_moved.png"))
    plot_W(
        {name: chains for name, chains in fits.items() if "W" in chains},
        loops.names,
        os.path.join(args.out, "W_moved.png"),
    )
    plot_theta_by_source(
        saved["embedding_theta_test"],
        np.array([record["source"] for record in test]),
        mu_pooled,
        loops.names,
        os.path.join(args.out, "theta_by_source.png"),
    )
    plot_calibration(
        results,
        test,
        os.path.join(args.out, "calibration.png"),
    )
    arviz_plots(idatas, args.out)
    np.savez(
        os.path.join(args.out, "fits.npz"),
        test_source=[record["source"] for record in test],
        **saved,
    )


if __name__ == "__main__":
    main()