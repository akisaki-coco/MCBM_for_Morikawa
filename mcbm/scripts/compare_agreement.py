import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager as fm
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SUMMARY_STATS_FIELDNAMES = [
    "condition",
    "n",
    "mean",
    "std",
    "median",
    "q25",
    "q75",
    "min",
    "max",
    "mean_pct",
    "std_pct",
]

PAIRED_FIELDNAMES = [
    "concept_id",
    "default_concept_name",
    "default_agreement",
    "random_concept_name",
    "random_agreement",
    "diff",
]

PAIRWISE_FIELDNAMES = [
    "condition_a",
    "condition_b",
    "mode",
    "n_a",
    "n_b",
    "mean_diff",
    "mean_diff_pp",
    "parametric_test",
    "parametric_stat",
    "parametric_p",
    "parametric_p_holm",
    "nonparametric_test",
    "nonparametric_stat",
    "nonparametric_p",
    "nonparametric_p_holm",
    "note",
]

MULTI_BOX_COLORS = [
    "#dbeafe",
    "#d1fae5",
    "#ede9fe",
    "#ffedd5",
    "#ffe4e6",
    "#cffafe",
    "#e0e7ff",
    "#e5e7eb",
]

MULTI_EDGE_COLORS = [
    "#2563eb",
    "#059669",
    "#7c3aed",
    "#ea580c",
    "#e11d48",
    "#0891b2",
    "#4f46e5",
    "#4b5563",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate, statistically compare, and plot SAE-MLLM agreement across conditions."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=None,
        help="One or more paths to annotation_summary_<split>.csv or annotation run directories.",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        default=None,
        help="Optional plot labels matching --inputs in order (supports \\n for line breaks).",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional title for the comparison plot.",
    )
    parser.add_argument(
        "--default",
        dest="default_input",
        default=None,
        help="Path to default annotation_summary_<split>.csv or annotation run directory.",
    )
    parser.add_argument(
        "--random",
        dest="random_input",
        help="Optional path to random-word control annotation_summary_<split>.csv or annotation run directory.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        default="test",
        help="Split used when an input path is a directory (default: test).",
    )
    parser.add_argument(
        "--default-label",
        default="Default\n(Named)",
        help="Plot label for the default condition.",
    )
    parser.add_argument(
        "--random-label",
        default="Control\n(Random Words)",
        help="Plot label for the random-word control condition.",
    )
    parser.add_argument(
        "--all-concepts",
        action="store_true",
        help="When comparing multiple runs, evaluate all concepts in each run instead of aligning on common concept_ids.",
    )
    parser.add_argument(
        "--output-dir",
        help="Output directory (default: outputs/analysis/agreement_comparison/<timestamp>).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output PNG DPI (default: 200).",
    )
    return parser.parse_args()


def resolve_summary_csv(path_str, split):
    path = Path(path_str)
    if path.is_dir():
        csv_path = path / f"annotation_summary_{split}.csv"
    else:
        csv_path = path
    if not csv_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {csv_path}")
    return csv_path


def derive_default_label(path_str):
    p = Path(path_str)
    if p.is_dir():
        return p.resolve().name
    if p.stem.startswith("annotation_summary") and p.resolve().parent.name:
        return p.resolve().parent.name
    return p.stem


def disambiguate_labels(labels):
    counts = {}
    used = set()
    result = []
    for lbl in labels:
        if lbl not in used:
            used.add(lbl)
            counts[lbl] = 1
            result.append(lbl)
        else:
            idx = counts.get(lbl, 1) + 1
            candidate = f"{lbl} ({idx})"
            while candidate in used:
                idx += 1
                candidate = f"{lbl} ({idx})"
            counts[lbl] = idx
            used.add(candidate)
            result.append(candidate)
    return result


def resolve_inputs(args):
    if args.inputs is not None and (args.default_input is not None or args.random_input is not None):
        raise ValueError("Cannot combine --inputs with --default or --random.")
    if args.inputs is None and args.default_input is None:
        raise ValueError("Specify either --inputs or --default.")
    if args.labels is not None and args.inputs is None:
        raise ValueError("--labels can only be used together with --inputs.")

    if args.inputs is not None:
        if args.labels is not None:
            if len(args.labels) != len(args.inputs):
                raise ValueError(
                    f"--labels count ({len(args.labels)}) must match --inputs count ({len(args.inputs)})."
                )
            labels = [lbl.replace("\\n", "\n") for lbl in args.labels]
        else:
            labels = disambiguate_labels([derive_default_label(p) for p in args.inputs])
        raw_inputs = list(args.inputs)
        is_legacy_control = False
    else:
        raw_inputs = [args.default_input]
        labels = [args.default_label.replace("\\n", "\n")]
        if args.random_input is not None:
            raw_inputs.append(args.random_input)
            labels.append(args.random_label.replace("\\n", "\n"))
            is_legacy_control = True
        else:
            is_legacy_control = False

    entries = [
        {
            "input": path_str,
            "csv_path": resolve_summary_csv(path_str, args.split),
            "label": label,
        }
        for path_str, label in zip(raw_inputs, labels)
    ]
    return entries, is_legacy_control


def load_summary_csv(csv_path):
    rows = {}
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"concept_id", "concept_name", "llm_sae_agreement", "n_samples"}
        fieldnames = set(reader.fieldnames or [])
        if not required.issubset(fieldnames):
            raise ValueError(f"{csv_path} must contain columns: {sorted(required)}.")
        for row in reader:
            cid = int(row["concept_id"])
            rows[cid] = {
                "concept_id": cid,
                "concept_name": row["concept_name"].strip(),
                "llm_sae_agreement": float(row["llm_sae_agreement"]),
                "n_samples": int(row["n_samples"]),
            }
    if not rows:
        raise ValueError(f"{csv_path} contains no rows.")
    return rows


def compute_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute statistics on empty values.")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else None
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean_pct": mean * 100.0,
        "std_pct": std * 100.0 if std is not None else None,
    }


def format_stats_line(label, st):
    clean_label = label.replace("\n", " ")
    if st["std"] is not None:
        return (
            f"{clean_label}: "
            f"{st['mean_pct']:.1f}% ± {st['std_pct']:.1f}% "
            f"({st['mean']:.4f} ± {st['std']:.4f}), "
            f"median={st['median'] * 100:.1f}%, "
            f"IQR=[{st['q25'] * 100:.1f}%, {st['q75'] * 100:.1f}%], "
            f"range=[{st['min'] * 100:.1f}%, {st['max'] * 100:.1f}%], "
            f"n={st['n']}"
        )
    return (
        f"{clean_label}: "
        f"{st['mean_pct']:.1f}% ({st['mean']:.4f}), "
        f"std=n/a (n={st['n']})"
    )


def holm_bonferroni(p_values):
    """Apply step-down Holm-Bonferroni adjustment while preserving None/NaN slots."""
    adjusted = [None] * len(p_values)
    valid = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and not np.isnan(p)
    ]
    m = len(valid)
    if m == 0:
        return adjusted
    valid.sort(key=lambda item: item[1])
    running_max = 0.0
    for rank, (idx, p) in enumerate(valid):
        adj = min(1.0, (m - rank) * p)
        running_max = max(running_max, adj)
        adjusted[idx] = float(running_max)
    return adjusted


def compute_paired_tests(vals_a, vals_b):
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    if arr_a.size < 2:
        return {"mode": "paired", "note": "n/a (n < 2)"}
    diff = arr_a - arr_b
    if np.all(diff == 0):
        return {"mode": "paired", "note": "n/a (zero differences)"}

    result = {"mode": "paired", "mean_diff": float(np.mean(diff))}
    if np.std(diff, ddof=1) == 0:
        result["ttest_rel"] = "n/a (zero variance in differences)"
    else:
        t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
        result["ttest_rel"] = {"statistic": float(t_stat), "p_value": float(t_p)}

    w_stat, w_p = stats.wilcoxon(diff)
    result["wilcoxon"] = {"statistic": float(w_stat), "p_value": float(w_p)}
    return result


def compute_unpaired_tests(vals_a, vals_b):
    arr_a = np.asarray(vals_a, dtype=np.float64)
    arr_b = np.asarray(vals_b, dtype=np.float64)
    if arr_a.size < 2 or arr_b.size < 2:
        return {"mode": "unpaired", "note": "n/a (each group requires n >= 2)"}

    result = {"mode": "unpaired", "mean_diff": float(np.mean(arr_a) - np.mean(arr_b))}
    if np.std(arr_a, ddof=1) == 0 and np.std(arr_b, ddof=1) == 0:
        result["welch_t"] = "n/a (zero variance in both groups)"
    else:
        t_stat, t_p = stats.ttest_ind(arr_a, arr_b, equal_var=False)
        result["welch_t"] = {"statistic": float(t_stat), "p_value": float(t_p)}

    u_stat, u_p = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    result["mannwhitneyu"] = {"statistic": float(u_stat), "p_value": float(u_p)}
    return result


def compute_omnibus_test(groups, paired):
    arrays = [np.asarray(g["values"], dtype=np.float64) for g in groups]
    if paired:
        if arrays[0].size < 2:
            return {"test": "friedman", "note": "n/a (n < 2)"}
        mat = np.vstack(arrays)
        if np.all(mat == mat[:1, :]):
            return {"test": "friedman", "note": "n/a (no differences across conditions)"}
        stat, p = stats.friedmanchisquare(*arrays)
        if np.isnan(stat) or np.isnan(p):
            return {"test": "friedman", "note": "n/a (degenerate data)"}
        return {"test": "friedman", "statistic": float(stat), "p_value": float(p)}

    if any(arr.size < 2 for arr in arrays):
        return {"test": "kruskal", "note": "n/a (each group requires n >= 2)"}
    concat = np.concatenate(arrays)
    if np.all(concat == concat[0]):
        return {"test": "kruskal", "note": "n/a (all values identical)"}
    stat, p = stats.kruskal(*arrays)
    if np.isnan(stat) or np.isnan(p):
        return {"test": "kruskal", "note": "n/a (degenerate data)"}
    return {"test": "kruskal", "statistic": float(stat), "p_value": float(p)}


def compute_comparison_tests(groups, paired):
    if len(groups) < 2:
        return None

    pairwise = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            ga = groups[i]
            gb = groups[j]
            res = (
                compute_paired_tests(ga["values"], gb["values"])
                if paired
                else compute_unpaired_tests(ga["values"], gb["values"])
            )
            entry = {
                "condition_a": ga["label"].replace("\n", " "),
                "condition_b": gb["label"].replace("\n", " "),
                "n_a": ga["stats"]["n"],
                "n_b": gb["stats"]["n"],
            }
            entry.update(res)
            pairwise.append(entry)

    if len(pairwise) > 1:
        param_key = "ttest_rel" if paired else "welch_t"
        nonparam_key = "wilcoxon" if paired else "mannwhitneyu"

        param_ps = [
            p[param_key]["p_value"] if isinstance(p.get(param_key), dict) else None
            for p in pairwise
        ]
        for pair, adj in zip(pairwise, holm_bonferroni(param_ps)):
            if adj is not None and isinstance(pair.get(param_key), dict):
                pair[param_key]["p_value_holm"] = adj

        nonparam_ps = [
            p[nonparam_key]["p_value"] if isinstance(p.get(nonparam_key), dict) else None
            for p in pairwise
        ]
        for pair, adj in zip(pairwise, holm_bonferroni(nonparam_ps)):
            if adj is not None and isinstance(pair.get(nonparam_key), dict):
                pair[nonparam_key]["p_value_holm"] = adj

    omnibus = compute_omnibus_test(groups, paired) if len(groups) >= 3 else None
    return {
        "mode": "paired" if paired else "unpaired",
        "n_conditions": len(groups),
        "omnibus": omnibus,
        "pairwise": pairwise,
    }


def format_test_result(test_info):
    lines = []
    omnibus = test_info.get("omnibus")
    if omnibus is not None:
        omni_name = (
            "Friedman test (paired)"
            if omnibus["test"] == "friedman"
            else "Kruskal-Wallis test (unpaired)"
        )
        if "note" in omnibus:
            lines.append(f"Omnibus {omni_name}: {omnibus['note']}")
        else:
            stat_sym = "chi2" if omnibus["test"] == "friedman" else "H"
            lines.append(
                f"Omnibus {omni_name}: {stat_sym}={omnibus['statistic']:.3f}, p={omnibus['p_value']:.4g}"
            )

    for pair in test_info["pairwise"]:
        cond_a = pair["condition_a"]
        cond_b = pair["condition_b"]
        header = f"[{cond_a} vs {cond_b}]"
        if "note" in pair:
            lines.append(f"{header} Statistical test ({pair['mode']}): {pair['note']}")
            continue

        lines.append(
            f"{header} Mean difference ({cond_a} - {cond_b}): {pair['mean_diff'] * 100:+.2f} pp"
        )
        if pair["mode"] == "paired":
            t_res = pair["ttest_rel"]
            w_res = pair["wilcoxon"]
            if isinstance(t_res, dict):
                holm_part = f", p_holm={t_res['p_value_holm']:.4g}" if "p_value_holm" in t_res else ""
                t_str = f"t={t_res['statistic']:+.3f}, p={t_res['p_value']:.4g}{holm_part}"
            else:
                t_str = t_res
            lines.append(f"  - Paired t-test: {t_str}")
            w_holm = f", p_holm={w_res['p_value_holm']:.4g}" if "p_value_holm" in w_res else ""
            lines.append(
                f"  - Wilcoxon signed-rank: W={w_res['statistic']:.3f}, p={w_res['p_value']:.4g}{w_holm}"
            )
        else:
            t_res = pair["welch_t"]
            u_res = pair["mannwhitneyu"]
            if isinstance(t_res, dict):
                holm_part = f", p_holm={t_res['p_value_holm']:.4g}" if "p_value_holm" in t_res else ""
                t_str = f"t={t_res['statistic']:+.3f}, p={t_res['p_value']:.4g}{holm_part}"
            else:
                t_str = t_res
            lines.append(f"  - Welch's t-test: {t_str}")
            u_holm = f", p_holm={u_res['p_value_holm']:.4g}" if "p_value_holm" in u_res else ""
            lines.append(
                f"  - Mann-Whitney U: U={u_res['statistic']:.3f}, p={u_res['p_value']:.4g}{u_holm}"
            )
    return lines


def save_summary_stats_csv(path, stats_rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_STATS_FIELDNAMES)
        writer.writeheader()
        for label, st in stats_rows:
            writer.writerow(
                {
                    "condition": label.replace("\n", " "),
                    "n": st["n"],
                    "mean": f"{st['mean']:.6f}",
                    "std": f"{st['std']:.6f}" if st["std"] is not None else "",
                    "median": f"{st['median']:.6f}",
                    "q25": f"{st['q25']:.6f}",
                    "q75": f"{st['q75']:.6f}",
                    "min": f"{st['min']:.6f}",
                    "max": f"{st['max']:.6f}",
                    "mean_pct": f"{st['mean_pct']:.3f}",
                    "std_pct": f"{st['std_pct']:.3f}" if st["std_pct"] is not None else "",
                }
            )


def save_pairwise_csv(path, test_info):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PAIRWISE_FIELDNAMES)
        writer.writeheader()
        for pair in test_info["pairwise"]:
            if "note" in pair:
                writer.writerow(
                    {
                        "condition_a": pair["condition_a"],
                        "condition_b": pair["condition_b"],
                        "mode": pair["mode"],
                        "n_a": pair["n_a"],
                        "n_b": pair["n_b"],
                        "mean_diff": "",
                        "mean_diff_pp": "",
                        "parametric_test": "",
                        "parametric_stat": "",
                        "parametric_p": "",
                        "parametric_p_holm": "",
                        "nonparametric_test": "",
                        "nonparametric_stat": "",
                        "nonparametric_p": "",
                        "nonparametric_p_holm": "",
                        "note": pair["note"],
                    }
                )
                continue

            param_key = "ttest_rel" if pair["mode"] == "paired" else "welch_t"
            nonparam_key = "wilcoxon" if pair["mode"] == "paired" else "mannwhitneyu"
            p_res = pair[param_key]
            np_res = pair[nonparam_key]
            notes = []
            if not isinstance(p_res, dict):
                notes.append(f"{param_key}: {p_res}")

            writer.writerow(
                {
                    "condition_a": pair["condition_a"],
                    "condition_b": pair["condition_b"],
                    "mode": pair["mode"],
                    "n_a": pair["n_a"],
                    "n_b": pair["n_b"],
                    "mean_diff": f"{pair['mean_diff']:.6f}",
                    "mean_diff_pp": f"{pair['mean_diff'] * 100.0:.4f}",
                    "parametric_test": param_key,
                    "parametric_stat": f"{p_res['statistic']:.6f}" if isinstance(p_res, dict) else "",
                    "parametric_p": f"{p_res['p_value']:.6g}" if isinstance(p_res, dict) else "",
                    "parametric_p_holm": (
                        f"{p_res['p_value_holm']:.6g}"
                        if isinstance(p_res, dict) and "p_value_holm" in p_res
                        else ""
                    ),
                    "nonparametric_test": nonparam_key,
                    "nonparametric_stat": f"{np_res['statistic']:.6f}",
                    "nonparametric_p": f"{np_res['p_value']:.6g}",
                    "nonparametric_p_holm": (
                        f"{np_res['p_value_holm']:.6g}"
                        if "p_value_holm" in np_res
                        else ""
                    ),
                    "note": "; ".join(notes),
                }
            )


def save_paired_csv(path, common_ids, default_map, random_map):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PAIRED_FIELDNAMES)
        writer.writeheader()
        for cid in common_ids:
            d_row = default_map[cid]
            r_row = random_map[cid]
            diff = d_row["llm_sae_agreement"] - r_row["llm_sae_agreement"]
            writer.writerow(
                {
                    "concept_id": cid,
                    "default_concept_name": d_row["concept_name"],
                    "default_agreement": f"{d_row['llm_sae_agreement']:.6f}",
                    "random_concept_name": r_row["concept_name"],
                    "random_agreement": f"{r_row['llm_sae_agreement']:.6f}",
                    "diff": f"{diff:.6f}",
                }
            )


def _make_unique_slugs(entries):
    used = set()
    slugs = []
    for idx, entry in enumerate(entries):
        clean = entry["label"].replace("\n", " ").strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "_", clean).strip("_")
        if not slug:
            slug = f"cond_{idx + 1}"
        base = slug
        suffix = 2
        while slug in used:
            slug = f"{base}_{suffix}"
            suffix += 1
        used.add(slug)
        slugs.append(slug)
    return slugs


def save_aligned_csv(path, common_ids, entries, run_maps):
    slugs = _make_unique_slugs(entries)
    fieldnames = ["concept_id"]
    for slug in slugs:
        fieldnames.extend([f"{slug}_concept_name", f"{slug}_agreement"])
    if len(entries) == 2:
        fieldnames.append("diff")

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for cid in common_ids:
            row = {"concept_id": cid}
            for slug, run_map in zip(slugs, run_maps):
                item = run_map[cid]
                row[f"{slug}_concept_name"] = item["concept_name"]
                row[f"{slug}_agreement"] = f"{item['llm_sae_agreement']:.6f}"
            if len(entries) == 2:
                diff = run_maps[0][cid]["llm_sae_agreement"] - run_maps[1][cid]["llm_sae_agreement"]
                row["diff"] = f"{diff:.6f}"
            writer.writerow(row)


def configure_fonts_for_texts(texts):
    """Enable a Japanese-capable sans-serif font when non-Latin characters appear."""
    has_non_latin = any(ord(ch) > 0x024F for text in texts if text for ch in text)
    if not has_non_latin:
        return
    preferred_jp = [
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "Hiragino Kaku Gothic Pro",
        "Yu Gothic",
        "Meiryo",
        "Noto Sans CJK JP",
        "IPAexGothic",
        "IPAGothic",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    jp_fonts = [name for name in preferred_jp if name in available]
    if jp_fonts:
        current = list(plt.rcParams.get("font.sans-serif", []))
        plt.rcParams["font.sans-serif"] = jp_fonts + [
            font for font in current if font not in jp_fonts
        ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_agreement_comparison(path, groups, dpi, title=None, is_legacy_control=False):
    """Plot boxplot + jittered points + mean diamond + 50% chance baseline across conditions."""
    configure_fonts_for_texts([g["label"] for g in groups] + ([title] if title else []))

    n_groups = len(groups)
    xticklabels = [f"{g['label']}\n(n={g['stats']['n']})" for g in groups]
    max_line_len = max(len(line) for lbl in xticklabels for line in lbl.splitlines())
    rotate_xticks = n_groups >= 3 and max_line_len > 18

    fig_width = 4.2 if n_groups == 1 else (5.8 if n_groups == 2 else max(5.8, 1.85 * n_groups + 1.4))
    fig_height = 4.6 + (0.35 if title else 0.0) + (0.6 if rotate_xticks else 0.0)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    positions = list(range(1, n_groups + 1))
    values_pct = [np.asarray(g["values"], dtype=np.float64) * 100.0 for g in groups]
    widths = 0.42 if n_groups <= 2 else 0.48

    bp = ax.boxplot(
        values_pct,
        positions=positions,
        widths=widths,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#1f2937", "linewidth": 1.8},
        whiskerprops={"color": "#4b5563", "linewidth": 1.2},
        capprops={"color": "#4b5563", "linewidth": 1.2},
    )
    if is_legacy_control:
        box_colors = ["#dbeafe", "#e5e7eb"]
        edge_colors = ["#2563eb", "#4b5563"]
    else:
        box_colors = MULTI_BOX_COLORS
        edge_colors = MULTI_EDGE_COLORS

    for idx, box in enumerate(bp["boxes"]):
        box.set_facecolor(box_colors[idx % len(box_colors)])
        box.set_edgecolor(edge_colors[idx % len(edge_colors)])
        box.set_linewidth(1.4)

    rng = np.random.default_rng(0)
    scatter_size = 24 if n_groups <= 5 else 18
    for idx, (pos, vals) in enumerate(zip(positions, values_pct)):
        jitter = (
            np.clip(rng.normal(0.0, 0.045, size=len(vals)), -0.14, 0.14)
            if len(vals) > 1
            else np.array([0.0])
        )
        ax.scatter(
            pos + jitter,
            vals,
            color=edge_colors[idx % len(edge_colors)],
            alpha=0.6,
            s=scatter_size,
            zorder=3,
        )

    means = [float(np.mean(v)) for v in values_pct]
    ax.scatter(
        positions,
        means,
        marker="D",
        color="#f59e0b",
        edgecolor="#78350f",
        s=55,
        zorder=4,
        label="Mean",
    )

    ax.axhline(
        50.0,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        zorder=2,
        label="Chance rate (50%)",
    )

    badge_fontsize = 10 if n_groups <= 4 else (9 if n_groups <= 6 else 8.5)
    for pos, group, vals in zip(positions, groups, values_pct):
        st = group["stats"]
        if st["std_pct"] is not None:
            if n_groups >= 7:
                badge = f"{st['mean_pct']:.1f}%\n± {st['std_pct']:.1f}%"
            else:
                badge = f"{st['mean_pct']:.1f}% ± {st['std_pct']:.1f}%"
        else:
            badge = f"{st['mean_pct']:.1f}%"
        y_text = min(float(np.max(vals)) + 4.5, 102.0)
        ax.text(
            pos,
            y_text,
            badge,
            ha="center",
            va="bottom",
            fontsize=badge_fontsize,
            fontweight="bold",
            color="#111827",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )

    ax.set_xticks(positions)
    if rotate_xticks:
        ax.set_xticklabels(
            xticklabels,
            fontsize=9.5,
            rotation=25,
            ha="right",
            rotation_mode="anchor",
        )
    else:
        ax.set_xticklabels(xticklabels, fontsize=10 if n_groups <= 5 else 9)
    ax.set_xlim(0.4, n_groups + 0.6)
    ax.set_ylabel("SAE-MLLM Agreement (%)", fontsize=11)
    ax.set_ylim(0, 111)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
    else:
        plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main():
    args = parse_args()
    entries, is_legacy_control = resolve_inputs(args)
    run_maps = [load_summary_csv(entry["csv_path"]) for entry in entries]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("outputs") / "analysis" / "agreement_comparison" / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    groups = []
    common_ids = []
    test_info = None

    if len(entries) == 1:
        only_map = run_maps[0]
        vals = [only_map[cid]["llm_sae_agreement"] for cid in sorted(only_map)]
        groups.append({"label": entries[0]["label"], "values": vals, "stats": compute_stats(vals)})
    else:
        common_ids = sorted(set.intersection(*(set(m) for m in run_maps)))
        paired = not args.all_concepts

        if paired:
            if not common_ids:
                raise ValueError(
                    "No common concept_ids found across all inputs. "
                    "Pass --all-concepts to compare all concepts without pairing."
                )
            dropped_parts = []
            for entry, run_map in zip(entries, run_maps):
                dropped = len(run_map) - len(common_ids)
                if dropped > 0:
                    clean_label = entry["label"].replace("\n", " ")
                    dropped_parts.append(f"{dropped} from {clean_label}")
            if dropped_parts:
                print(
                    f"Aligned on {len(common_ids)} common concept_ids "
                    f"(excluded {', '.join(dropped_parts)})."
                )
            per_run_vals = [
                [run_map[cid]["llm_sae_agreement"] for cid in common_ids]
                for run_map in run_maps
            ]
        else:
            per_run_vals = [
                [run_map[cid]["llm_sae_agreement"] for cid in sorted(run_map)]
                for run_map in run_maps
            ]

        for entry, vals in zip(entries, per_run_vals):
            groups.append({"label": entry["label"], "values": vals, "stats": compute_stats(vals)})

        test_info = compute_comparison_tests(groups, paired=paired)

    print("=== SAE-MLLM Agreement Summary ===")
    for group in groups:
        print(format_stats_line(group["label"], group["stats"]))
    if test_info is not None:
        print()
        for line in format_test_result(test_info):
            print(line)

    stats_csv_path = output_dir / "summary_stats.csv"
    save_summary_stats_csv(stats_csv_path, [(g["label"], g["stats"]) for g in groups])

    pairwise_csv_path = None
    if test_info is not None:
        pairwise_csv_path = output_dir / "pairwise_comparisons.csv"
        save_pairwise_csv(pairwise_csv_path, test_info)

    aligned_csv_path = None
    if len(entries) >= 2 and common_ids:
        if is_legacy_control:
            aligned_csv_path = output_dir / "paired_concepts.csv"
            save_paired_csv(aligned_csv_path, common_ids, run_maps[0], run_maps[1])
        else:
            aligned_csv_path = output_dir / "aligned_concepts.csv"
            save_aligned_csv(aligned_csv_path, common_ids, entries, run_maps)

    png_path = output_dir / "agreement_comparison.png"
    plot_agreement_comparison(
        png_path,
        groups,
        dpi=args.dpi,
        title=args.title,
        is_legacy_control=is_legacy_control,
    )

    run_info_path = output_dir / "run_info.json"
    run_info = {
        "timestamp": timestamp,
        "split": args.split,
        "title": args.title,
        "inputs": [
            {
                "label": g["label"].replace("\n", " "),
                "input": str(entry["input"]),
                "csv": str(entry["csv_path"]),
                "n_total_concepts": len(run_map),
                "n_evaluated_concepts": g["stats"]["n"],
            }
            for entry, run_map, g in zip(entries, run_maps, groups)
        ],
        "paired_alignment": (not args.all_concepts) if len(entries) >= 2 else None,
        "n_common_concepts": len(common_ids) if len(entries) >= 2 else None,
        "statistical_test": test_info,
    }
    if args.default_input is not None:
        run_info["default_csv"] = str(entries[0]["csv_path"])
        run_info["random_csv"] = str(entries[1]["csv_path"]) if len(entries) > 1 else None
    run_info_path.write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved outputs to {output_dir}:")
    print(f"- {stats_csv_path.name}")
    if pairwise_csv_path is not None:
        print(f"- {pairwise_csv_path.name}")
    if aligned_csv_path is not None:
        print(f"- {aligned_csv_path.name}")
    print(f"- {png_path.name}")
    print(f"- {run_info_path.name}")


if __name__ == "__main__":
    main()
