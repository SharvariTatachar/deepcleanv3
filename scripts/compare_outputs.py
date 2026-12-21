"""Compare saved model outputs and present them against the DeepClean benchmark.

Each training run logs metrics/loss.dat. With the default PSD loss, the
validation value is the mean in-band PSD ratio of residual strain to the
original strain. Uncleaned strain scores 1. The original DeepClean run is
the reference model.

Run directories follow the existing layout:

    runs_{model}_baseline_{band}/baseline_seed{seed}/metrics/loss.dat

Pass --model name=path to compare a different directory. A path may be a
single run or a root that contains seed subdirectories.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_MODELS = ("dc", "pcc", "dct")
MODEL_COLORS = {
    "dc": "tab:green",
    "pcc": "tab:blue",
    "dct": "tab:orange",
}
DISPLAY_NAMES = {
    "dc": "DeepClean",
    "pcc": "PCC",
    "dct": "DC-T",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare model outputs against the DeepClean PSD-ratio benchmark."
    )
    parser.add_argument("--band", default="110-130", help="Frequency band used in run directory names.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--model",
        action="append",
        default=None,
        metavar="NAME[=RUN_ROOT]",
        help="Model to compare. Repeat for each model. Default: dc, pcc, dct.",
    )
    parser.add_argument(
        "--reference",
        default="dc",
        help="Model used as the DeepClean reference. Default: dc.",
    )
    parser.add_argument(
        "--uncleaned",
        type=float,
        default=1.0,
        help="PSD ratio of uncleaned strain. Default: 1.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("figures"))
    return parser.parse_args()


def parse_model_spec(spec, band):
    if "=" in spec:
        name, root = spec.split("=", 1)
        return name.strip(), Path(root.strip())
    name = spec.strip()
    return name, Path(f"runs_{name}_baseline_{band}")


def display_name(name):
    return DISPLAY_NAMES.get(name, name)


def load_loss_curve(path):
    """Load step, epoch, train, and validation columns from metrics/loss.dat."""
    try:
        data = np.genfromtxt(path, delimiter=",", comments="#", invalid_raise=False)
    except (ValueError, OSError) as exc:
        print(f"Cannot read {path}: {exc}")
        return None

    if data.size == 0:
        print(f"Empty: {path}")
        return None
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 4:
        print(f"Expected at least 4 columns in {path}, found {data.shape[1]}")
        return None

    epoch = data[:, 1]
    train = data[:, -2]
    val = data[:, -1]
    valid = np.isfinite(epoch) & np.isfinite(train) & np.isfinite(val)
    epoch, train, val = epoch[valid], train[valid], val[valid]
    if len(epoch) == 0:
        print(f"No finite loss values: {path}")
        return None

    order = np.argsort(epoch, kind="stable")
    epoch, train, val = epoch[order], train[order], val[order]
    _, unique_idx = np.unique(epoch, return_index=True)
    return {
        "epoch": epoch[unique_idx],
        "train": train[unique_idx],
        "val": val[unique_idx],
    }


def find_runs(root, name, seeds):
    found = []
    for seed in seeds:
        candidates = [
            root / f"baseline_seed{seed}",
            root / f"{name}_seed{seed}",
            root / f"seed{seed}",
            root.parent / f"{root.name}_seed{seed}",
        ]
        match = next(
            (path for path in candidates if (path / "metrics" / "loss.dat").is_file()),
            None,
        )
        if match is None:
            print(f"Missing {display_name(name)} seed {seed}; checked: " + ", ".join(map(str, candidates)))
            continue
        found.append((seed, match))

    if not found and (root / "metrics" / "loss.dat").is_file():
        found.append((seeds[0], root))
    return found


def collect_model(name, root, seeds):
    curves = []
    for seed, run_dir in find_runs(root, name, seeds):
        curve = load_loss_curve(run_dir / "metrics" / "loss.dat")
        if curve is None:
            continue
        best_idx = int(np.argmin(curve["val"]))
        curves.append(
            {
                "seed": seed,
                "run_dir": run_dir,
                "epoch": curve["epoch"],
                "train": curve["train"],
                "val": curve["val"],
                "best_val": float(curve["val"][best_idx]),
                "best_epoch": float(curve["epoch"][best_idx]),
                "final_val": float(curve["val"][-1]),
            }
        )
        print(
            f"{display_name(name)} seed {seed}: "
            f"best val={curve['val'][best_idx]:.6f} at epoch {curve['epoch'][best_idx]:.2f} "
            f"({run_dir})"
        )
    return curves


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0))


def summarize(name, curves, uncleaned, reference_best):
    best_mean, best_std = _mean_std([c["best_val"] for c in curves])
    final_mean, final_std = _mean_std([c["final_val"] for c in curves])
    epoch_mean, _ = _mean_std([c["best_epoch"] for c in curves])
    summary = {
        "model": name,
        "n_seeds": len(curves),
        "best_psd_ratio_mean": best_mean,
        "best_psd_ratio_std": best_std,
        "final_psd_ratio_mean": final_mean,
        "final_psd_ratio_std": final_std,
        "best_epoch_mean": epoch_mean,
        "delta_vs_uncleaned": best_mean - uncleaned,
        "delta_vs_reference": (
            best_mean - reference_best if reference_best is not None else float("nan")
        ),
    }
    print(
        f"{display_name(name)}: best PSD ratio={best_mean:.6f} ± {best_std:.6f}, "
        f"final={final_mean:.6f} ± {final_std:.6f}, n={len(curves)}"
    )
    return summary


def shared_curves(curves):
    start = max(c["epoch"][0] for c in curves)
    end = min(c["epoch"][-1] for c in curves)
    if end <= start:
        return None
    epochs = np.linspace(start, end, max(2, int(round((end - start) * 10)) + 1))
    val = np.vstack([np.interp(epochs, c["epoch"], c["val"]) for c in curves])
    train = np.vstack([np.interp(epochs, c["epoch"], c["train"]) for c in curves])
    return epochs, val, train


def plot_curves(grouped, band, uncleaned, out_path):
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, curves in grouped.items():
        shared = shared_curves(curves)
        if shared is None:
            print(f"Cannot plot {display_name(name)}: no shared epoch interval")
            continue
        epochs, val, train = shared
        color = MODEL_COLORS.get(name)
        for series, style, label in (
            (val, "-", "val"),
            (train, "--", "train"),
        ):
            mean = series.mean(axis=0)
            std = series.std(axis=0, ddof=0)
            line, = ax.plot(
                epochs,
                mean,
                linewidth=2,
                linestyle=style,
                color=color,
                label=f"{display_name(name)} {label} (n={len(curves)})",
            )
            if len(curves) > 1:
                ax.fill_between(
                    epochs,
                    mean - std,
                    mean + std,
                    color=line.get_color(),
                    alpha=0.12,
                )

    if not ax.lines:
        plt.close(fig)
        raise RuntimeError("No model curves available to plot")

    ax.axhline(uncleaned, color="black", linestyle=":", linewidth=1.5, label=f"uncleaned ({uncleaned:g})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("In-band PSD ratio")
    ax.set_title(f"Model outputs — {band} Hz")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_benchmark(summaries, band, uncleaned, reference, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    x = np.arange(len(summaries))
    means = [s["best_psd_ratio_mean"] for s in summaries]
    stds = [s["best_psd_ratio_std"] for s in summaries]
    colors = [MODEL_COLORS.get(s["model"], "tab:gray") for s in summaries]
    ax.bar(x, means, yerr=stds, color=colors, capsize=6, width=0.65)
    ax.axhline(uncleaned, color="black", linestyle=":", linewidth=1.5, label=f"uncleaned ({uncleaned:g})")

    ref = next((s for s in summaries if s["model"] == reference), None)
    if ref is not None:
        ax.axhline(
            ref["best_psd_ratio_mean"],
            color=MODEL_COLORS.get(reference, "tab:green"),
            linestyle="--",
            linewidth=1.5,
            label=f"{display_name(reference)} reference",
        )

    ax.set_xticks(x, [display_name(s["model"]) for s in summaries])
    ax.set_ylabel("Best validation PSD ratio")
    ax.set_title(f"Benchmark comparison — {band} Hz")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def write_table(summaries, out_path):
    fields = [
        "model",
        "n_seeds",
        "best_psd_ratio_mean",
        "best_psd_ratio_std",
        "final_psd_ratio_mean",
        "final_psd_ratio_std",
        "best_epoch_mean",
        "delta_vs_uncleaned",
        "delta_vs_reference",
    ]
    with out_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary)
    print(f"Saved: {out_path}")

    header = f"{'model':<12} {'n':>3} {'best PSD':>12} {'std':>10} {'vs uncleaned':>14} {'vs reference':>14}"
    print(header)
    print("-" * len(header))
    for summary in summaries:
        delta_ref = summary["delta_vs_reference"]
        ref_text = f"{delta_ref:+.6f}" if np.isfinite(delta_ref) else "n/a"
        print(
            f"{display_name(summary['model']):<12} "
            f"{summary['n_seeds']:>3} "
            f"{summary['best_psd_ratio_mean']:>12.6f} "
            f"{summary['best_psd_ratio_std']:>10.6f} "
            f"{summary['delta_vs_uncleaned']:>+14.6f} "
            f"{ref_text:>14}"
        )


def main():
    args = parse_args()
    specs = args.model if args.model else list(DEFAULT_MODELS)
    grouped = {}
    for spec in specs:
        name, root = parse_model_spec(spec, args.band)
        curves = collect_model(name, root, args.seeds)
        if not curves:
            print(f"No valid runs found for {display_name(name)} under {root}")
            continue
        if len(curves) != len(args.seeds):
            print(f"WARNING: {display_name(name)} has {len(curves)}/{len(args.seeds)} seeds")
        grouped[name] = curves

    if not grouped:
        raise SystemExit("No model outputs were found.")

    reference_curves = grouped.get(args.reference)
    reference_best = (
        float(np.mean([c["best_val"] for c in reference_curves]))
        if reference_curves
        else None
    )
    if reference_best is None:
        print(f"WARNING: reference model {args.reference!r} was not loaded")

    summaries = [
        summarize(name, curves, args.uncleaned, reference_best)
        for name, curves in grouped.items()
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    safe_band = args.band.replace(" ", "")
    plot_curves(
        grouped,
        args.band,
        args.uncleaned,
        args.out_dir / f"compare_outputs_{safe_band}.png",
    )
    plot_benchmark(
        summaries,
        args.band,
        args.uncleaned,
        args.reference,
        args.out_dir / f"compare_outputs_benchmark_{safe_band}.png",
    )
    write_table(summaries, args.out_dir / f"compare_outputs_benchmark_{safe_band}.csv")


if __name__ == "__main__":
    main()
