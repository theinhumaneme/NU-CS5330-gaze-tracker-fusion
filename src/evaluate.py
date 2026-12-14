"""Regenerate every result from the cached feature table.

    python -m src.evaluate [--features outputs/features.parquet] [--results results/] [--quick] [--refresh]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.fusion import CFG, CUE_GROUPS, GATE_SIGNALS, run_lopo
from src.utils import KEY_COLS

NAMES = {"B0": "DNN baseline", "B1": "calibrated baseline", "M1_ridge": "simple fusion (ridge)",
         "M1": "simple fusion", "M2": "condition-aware fusion"}
SUBSETS = ["large_head", "low_ear", "large_head_rot", "low_ear_pp"]


def model_specs(quick):
    """name -> (kind, drop_groups, drop_gates)."""
    s = {k: (k, (), ()) for k in ["B0", "B1", "M1_ridge", "M1", "M2"]}
    if not quick:
        for g in CUE_GROUPS:
            s[f"M1-no_{g}"] = ("M1", (g,), ())
            s[f"M2-no_{g}"] = ("M2", (g,), ())
        for g in GATE_SIGNALS:
            s[f"M2-no_{g}"] = ("M2", (), (g,))
    return s


def pretty(m):
    if m in NAMES:
        return NAMES[m]
    base, _, rest = m.partition("-")
    return f"{NAMES[base]} - {rest.replace('no_', 'no ')}"


def load(path):
    path = Path(path)
    if not path.exists() and path.with_suffix(".csv").exists():
        path = path.with_suffix(".csv")
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={k: str for k in KEY_COLS})


def save_df(df, path):
    try:
        df.to_parquet(path, index=False)
    except Exception:
        df.to_csv(Path(path).with_suffix(".csv"), index=False)


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_path(cache):
    return cache.with_name(cache.name + ".meta.json")


def write_meta(cache, features_path):
    meta_path(cache).write_text(json.dumps(
        {"features_sha256": fingerprint(features_path), "features_path": str(features_path)}, indent=2))


def cache_status(cache, features_path, refresh=False):
    """'reuse' (fingerprint matches), 'legacy' (no sidecar: reuse with a warning) or 'recompute'."""
    if not cache.exists():
        return "recompute"
    if refresh:
        print(f"--refresh: ignoring {cache}")
        return "recompute"
    mp = meta_path(cache)
    if not mp.exists():
        print(f"WARNING: {cache} has no features fingerprint and is being reused; if the features changed, "
              f"rerun with --refresh or delete {cache}")
        return "legacy"
    if json.loads(mp.read_text()).get("features_sha256") != fingerprint(features_path):
        print(f"features changed; recomputing {cache}")
        return "recompute"
    return "reuse"


def get_predictions(feat, res, quick, features_path, refresh=False):
    cache = res / ("predictions_quick.parquet" if quick else "predictions.parquet")
    status = cache_status(cache, features_path, refresh)
    have = pd.DataFrame()
    if status != "recompute":
        have = pd.read_parquet(cache)
    cfg = {"max_epochs": 15, "patience": 4} if quick else {}
    todo = [m for m in model_specs(quick) if have.empty or m not in set(have["model"])]
    parts = [have] if not have.empty else []
    for m in todo:
        kind, dg, dgate = model_specs(quick)[m]
        t0 = time.time()
        p = run_lopo(feat, kind, dg, dgate, cfg)
        p.insert(3, "model", m)
        parts.append(p)
        print(f"{m:22s} mean err {p['err'].mean():6.2f} deg  ({time.time() - t0:.0f}s)", flush=True)
        save_df(pd.concat(parts, ignore_index=True), cache)
        if status != "legacy":
            write_meta(cache, features_path)
    pred = pd.concat(parts, ignore_index=True)
    return pred[pred["model"].isin(model_specs(quick))]


def main_table(pp, pred):
    b0, b1 = pp["B0"], pp["B1"]
    rows = []
    for m in pp.columns:
        e = pp[m]
        r = {"model": m, "name": pretty(m), "mean_of_participant_means": e.mean(),
             "std_across_participants": e.std(ddof=1),
             "image_level_mean": pred.loc[pred["model"] == m, "err"].mean()}
        for ref, rn in [(b0, "B0"), (b1, "B1")]:
            if m == rn:
                r[f"n_improved_vs_{rn}"], r[f"wilcoxon_p_vs_{rn}"] = np.nan, np.nan
                continue
            r[f"n_improved_vs_{rn}"] = int((e < ref).sum())
            d = e - ref
            r[f"wilcoxon_p_vs_{rn}"] = wilcoxon(e, ref).pvalue if (d != 0).any() else 1.0
        rows.append(r)
    return pd.DataFrame(rows)


def to_markdown(t):
    cols = ["name", "mean±std", "image mean", "#impr vs B0", "p vs B0", "#impr vs B1", "p vs B1"]
    lines = ["| " + " | ".join(["Model"] + cols[1:]) + " |", "|" + "---|" * len(cols)]
    f = lambda x, fmt: "-" if pd.isna(x) else format(x, fmt)
    for _, r in t.iterrows():
        lines.append("| " + " | ".join([
            r["name"], f"{r['mean_of_participant_means']:.2f} ± {r['std_across_participants']:.2f}",
            f"{r['image_level_mean']:.2f}", f(r["n_improved_vs_B0"], ".0f"), f(r["wilcoxon_p_vs_B0"], ".4f"),
            f(r["n_improved_vs_B1"], ".0f"), f(r["wilcoxon_p_vs_B1"], ".4f")]) + " |")
    return "\n".join(lines) + "\n"


def subset_table(pred, feat):
    flags = feat[KEY_COLS + SUBSETS]
    d = pred.merge(flags, on=KEY_COLS, how="left", validate="m:1")
    rows = []
    for m, g in d.groupby("model", sort=False):
        for s in SUBSETS:
            inn = g[s] == 1
            rows.append({"model": m, "name": pretty(m), "subset": s,
                         "n_in": int(inn.sum()), "err_in": g.loc[inn, "err"].mean(),
                         "n_out": int((~inn).sum()), "err_out": g.loc[~inn, "err"].mean()})
    return pd.DataFrame(rows)


def ablation(sub, full, variants, overall):
    rows = []
    for m in [full] + variants:
        r = {"model": m, "name": pretty(m), "overall": overall[m]}
        r["delta_overall"] = overall[m] - overall[full]
        for s in SUBSETS:
            e = sub[(sub.model == m) & (sub.subset == s)]["err_in"].iloc[0]
            e0 = sub[(sub.model == full) & (sub.subset == s)]["err_in"].iloc[0]
            r[s], r[f"delta_{s}"] = e, e - e0
        rows.append(r)
    return pd.DataFrame(rows)


def binned_plot(x, w, xlabel, path, title):
    fig, ax = plt.subplots(figsize=(6, 4))
    hb = ax.hexbin(x, w, gridsize=40, cmap="Greys", mincnt=1, bins="log")
    q = pd.qcut(pd.Series(x), 20, duplicates="drop")
    g = pd.DataFrame({"x": x, "w": w, "q": q}).groupby("q", observed=True).agg(
        x=("x", "mean"), w=("w", "mean"), s=("w", "std"))
    ax.plot(g["x"], g["w"], "o-", color="tab:red", label="binned mean gate")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("gate weight w")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    fig.colorbar(hb, ax=ax, label="log10(count)")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def make_figures(res, pred, feat, pp, sub):
    m2 = pred[pred["model"] == "M2"].merge(feat[KEY_COLS + ["head_rot_mat", "ear_min"]],
                                           on=KEY_COLS, validate="1:1")
    binned_plot(m2["head_rot_mat"].to_numpy(), m2["gate_w"].to_numpy(), "head rotation magnitude (deg)",
                res / "gate_vs_head_rot.png", "Condition-aware fusion: gate vs head rotation")
    binned_plot(m2["ear_min"].to_numpy(), m2["gate_w"].to_numpy(), "min eye aspect ratio (EAR)",
                res / "gate_vs_ear_min.png", "Condition-aware fusion: gate vs eye openness")
    ms = [m for m in ["B0", "B1", "M1_ridge", "M1", "M2"] if m in pp.columns]
    colors = {"B0": "tab:blue", "B1": "tab:orange", "M1_ridge": "tab:olive", "M1": "tab:green", "M2": "tab:red"}
    fig, ax = plt.subplots(figsize=(11, 4))
    wd = 0.8 / len(ms)
    x = np.arange(len(pp))
    for j, m in enumerate(ms):
        ax.bar(x + j * wd - 0.4 + wd / 2, pp[m].values, wd, label=pretty(m), color=colors[m])
    ax.set_xticks(x)
    ax.set_xticklabels(pp.index)
    ax.set_xlabel("held-out participant")
    ax.set_ylabel("mean angular error (deg)")
    ax.legend(ncol=len(ms), fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(res / "per_participant_bars.png", dpi=150)
    plt.close(fig)
    # same order and names as the subset table in the report
    order = [("large_head", "Large head pose"), ("large_head_rot", "Large head rotation"),
             ("low_ear", "Low EAR"), ("low_ear_pp", "Low EAR (pp)")]
    order = [(k, label) for k, label in order if k in SUBSETS]
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, m in enumerate(ms):
        s = sub[sub.model == m].set_index("subset")
        vals = [s.loc[k, "err_in"] for k, _ in order]
        ax.bar(np.arange(len(order)) + j * wd - 0.4 + wd / 2, vals, wd, label=pretty(m), color=colors[m])
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([f"{label}\n(n={int(sub[sub.subset == k]['n_in'].iloc[0])})" for k, label in order])
    ax.set_xlabel("difficult-condition subset")
    ax.set_ylabel("mean angular error (deg)")
    ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(res / "subset_bars.png", dpi=150)
    plt.close(fig)


def seed_robustness(feat, res, features_path, refresh=False, seeds=(0, 100, 200, 300, 400)):
    """Re-run the MLP models (M1, M2) with several seeds; cached in seed_robustness.csv."""
    out = res / "seed_robustness.csv"
    status = cache_status(out, features_path, refresh)
    if status != "recompute":
        return pd.read_csv(out)
    from src.fusion import run_lopo
    rows = []
    for kind in ("M1", "M2"):
        for s in seeds:
            pp = run_lopo(feat, kind, cfg={"seed": s}).groupby("participant")["err"].mean()
            rows.append(dict(model=kind, seed=s, mean_err=round(float(pp.mean()), 4)))
            print(f"  seed check {kind} seed {s}: {pp.mean():.3f} deg", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    write_meta(out, features_path)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="outputs/features.parquet")
    ap.add_argument("--results", default=None, help="default: results/ (results_quick/ with --quick)")
    ap.add_argument("--quick", action="store_true", help="few epochs, no ablations")
    ap.add_argument("--refresh", action="store_true", help="ignore cached predictions and recompute")
    a = ap.parse_args()
    t0 = time.time()
    res = Path(a.results or ("results_quick/" if a.quick else "results/"))
    res.mkdir(parents=True, exist_ok=True)
    feat = load(a.features)
    pred = get_predictions(feat, res, a.quick, a.features, a.refresh)

    pp = pred.groupby(["participant", "model"])["err"].mean().unstack("model")
    pp = pp[[m for m in model_specs(a.quick)]]
    pp.round(4).to_csv(res / "per_participant.csv")
    mt = main_table(pp, pred)
    main_ = mt[mt.model.isin(NAMES)]
    main_.to_csv(res / "main_table.csv", index=False)
    (res / "main_table.md").write_text(to_markdown(main_))
    sub = subset_table(pred, feat)
    sub.to_csv(res / "subset_table.csv", index=False)
    pred_all = pred
    if not a.quick:
        overall = pred.groupby("model")["err"].mean().to_dict()
        ablation(sub, "M1", [f"M1-no_{g}" for g in CUE_GROUPS], overall).to_csv(
            res / "ablation_cues.csv", index=False)
        ac = ablation(sub, "M2", [f"M2-no_{g}" for g in CUE_GROUPS], overall)
        pd.concat([pd.read_csv(res / "ablation_cues.csv"), ac[ac.model != "M2"]]).to_csv(
            res / "ablation_cues.csv", index=False)
        ablation(sub, "M2", [f"M2-no_{g}" for g in GATE_SIGNALS], overall).to_csv(
            res / "ablation_gate.csv", index=False)
        sr = seed_robustness(feat, res, a.features, a.refresh)
        print(sr.groupby("model")["mean_err"].agg(["mean", "std", "min", "max"]).round(3))
    make_figures(res, pred_all, feat, pp, sub)

    pd.set_option("display.width", 200)
    print("\n" + to_markdown(main_))
    if not a.quick:
        print(pd.read_csv(res / "ablation_cues.csv")[["model", "overall", "delta_overall"]].round(3).to_string(index=False))
        print(pd.read_csv(res / "ablation_gate.csv")[["model", "overall", "delta_overall"]].round(3).to_string(index=False))
    print(f"total evaluate time {time.time() - t0:.0f}s; results in {res}")


if __name__ == "__main__":
    main()
