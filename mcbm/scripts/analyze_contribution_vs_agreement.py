import argparse
import csv
import json
import math
import random
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mcbm.scripts.compare_agreement import configure_fonts_for_texts
from mcbm.scripts.train_sae import forward_sae, get_classifier_head, make_autoencoder


UNIT_FIELDNAMES = [
    "post_pruning_unit_id",
    "orig_sae_unit_id",
    "merged_concept_ids",
    "merged_concept_names",
    "merged_group_size",
    "train_active_count",
    "train_active_rate",
    "val_active_count",
    "val_active_rate",
    "train_mean",
    "train_std",
    "val_mean",
    "val_std",
    "dla_weight_norm",
    "dla_weight_signed",
    "dla_train_std",
    "dla_val_std",
    "dla_val_mean_abs_raw",
    "dla_val_class_diff_signed",
    "dla_val_class_diff",
    "val_mean_ablation_delta_ce",
    "val_mean_ablation_delta_acc",
    "val_mean_ablation_delta_auroc",
    "val_zero_ablation_delta_ce",
    "val_univariate_auroc",
    "val_univariate_auroc_abs",
    "saga_weight_abs",
    "saga_weight_signed",
    "saga_nonzero_best",
    "saga_max_lam_nonzero",
]

CONCEPT_FIELDNAMES = [
    "orig_concept_id",
    "summary_concept_id",
    "concept_name",
    "status",
    "n_units",
    "merged_from",
    "n_samples",
    "llm_sae_agreement",
    "tp",
    "fp",
    "fn",
    "tn",
    "mcc",
    "pred1_rate",
    "actual_pos_rate",
    "abs_pred1_bias",
    "tpr",
    "tnr",
    "group_train_any_active_rate",
    "group_val_any_active_rate",
    "unit_train_active_rate_max",
    "group_dla_train_std",
    "group_dla_val_std",
    "group_dla_val_class_diff_signed",
    "group_dla_val_class_diff",
    "unit_dla_val_std_max",
    "unit_dla_val_std_sum",
    "group_mean_ablation_delta_ce",
    "group_mean_ablation_delta_acc",
    "group_mean_ablation_delta_auroc",
    "unit_mean_ablation_delta_ce_max",
    "group_zero_ablation_delta_ce",
    "saga_group_weight_max",
    "saga_group_weight_l1",
    "saga_group_max_lam_nonzero",
    "saga_group_nonzero_count",
    "quadrant_dla",
    "quadrant_ablation",
    "quadrant_saga",
]

CORRELATION_FIELDNAMES = [
    "scope",
    "x_metric",
    "y_metric",
    "n",
    "spearman_rho",
    "spearman_p",
    "pearson_r",
    "pearson_p",
    "note",
]

TOPK_FIELDNAMES = [
    "ranking_metric",
    "top_k",
    "n_annotated",
    "fraction_of_annotated",
    "mean_agreement",
    "median_agreement",
    "std_agreement",
    "mean_mcc",
    "median_mcc",
    "delta_mean_agr_vs_all_pp",
    "min_metric_in_topk",
]

PRUNING_FIELDNAMES = [
    "method",
    "kept_units",
    "pruned_units",
    "val_ce_loss",
    "val_ce_increase_vs_kept",
    "val_recovered_loss",
    "val_recovered_loss_drop",
    "val_accuracy",
    "val_balanced_accuracy",
    "val_auroc",
]

SAGA_PATH_FIELDNAMES = [
    "step",
    "lam",
    "val_ce_loss",
    "val_accuracy",
    "val_balanced_accuracy",
    "val_auroc",
    "nonzero_units",
    "nonzero_weights",
    "is_selected",
]

QUADRANT_LABELS = {
    "HH": "HH_high_contrib_high_agr",
    "HL": "HL_high_contrib_low_agr",
    "LH": "LH_low_contrib_high_agr",
    "LL": "LL_low_contrib_low_agr",
}

QUADRANT_COLORS = {
    "HH_high_contrib_high_agr": "#15803d",
    "HL_high_contrib_low_agr": "#dc2626",
    "LH_low_contrib_high_agr": "#2563eb",
    "LL_low_contrib_low_agr": "#6b7280",
}

QUADRANT_SHORT = {
    "HH_high_contrib_high_agr": "High contrib / High agr",
    "HL_high_contrib_low_agr": "High contrib / Low agr",
    "LH_low_contrib_high_agr": "Low contrib / High agr",
    "LL_low_contrib_low_agr": "Low contrib / Low agr",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the relationship between SAE unit / merged-concept classification contribution "
            "and SAE-MLLM agreement."
        )
    )
    parser.add_argument(
        "--sae-dir",
        required=True,
        help="SAE run directory containing a checkpoint .pt file, pruning/kept_indices.pt, and run_info.json.",
    )
    parser.add_argument(
        "--annotation-dir",
        required=True,
        help="Annotation run directory containing annotation_summary_<split>.csv and run_info.json.",
    )
    parser.add_argument(
        "--concept-dir",
        help="Optional override for merged concept directory containing concept_names_merged.csv.",
    )
    parser.add_argument(
        "--activation-dir",
        help="Optional override for activation directory containing activations_train.pt and activations_val.pt.",
    )
    parser.add_argument("--config", help="Optional override path to dataset config JSON.")
    parser.add_argument(
        "--split",
        choices=["test", "train"],
        default="test",
        help="Annotation summary split to analyze (default: test).",
    )
    parser.add_argument(
        "--output-dir",
        help=(
            "Output directory (default: "
            "outputs/analysis/contribution_vs_agreement/<annotation_dir>_<split>_<timestamp>)."
        ),
    )
    parser.add_argument("--device", help="Torch device override, e.g. cuda, cuda:0, or cpu.")
    parser.add_argument("--batch-size", type=int, help="Batch size for SAE encoding and baseline passes.")
    parser.add_argument(
        "--skip-saga",
        action="store_true",
        help="Skip training the sparse linear probe (glm_saga) on standardized SAE activations.",
    )
    parser.add_argument(
        "--saga-lam",
        type=float,
        help="Optional single regularization lambda for glm_saga instead of sweeping a path.",
    )
    parser.add_argument(
        "--saga-path-steps",
        type=int,
        default=15,
        help="Number of log-spaced lambda steps when sweeping the SAGA probe path (default: 15).",
    )
    parser.add_argument(
        "--saga-min-lam-ratio",
        type=float,
        default=1e-3,
        help="Ratio min_lam / max_lam for the SAGA probe path (default: 1e-3).",
    )
    parser.add_argument("--saga-n-iters", type=int, help="Maximum iterations per lambda in train_saga.")
    parser.add_argument("--saga-step-size", type=float, help="Step size for train_saga.")
    parser.add_argument(
        "--saga-alpha",
        type=float,
        default=0.99,
        help="Elastic-net mixing parameter alpha for train_saga (default: 0.99).",
    )
    parser.add_argument(
        "--agreement-threshold",
        type=float,
        help="Cutoff on llm_sae_agreement in [0, 1] for 4-quadrant classification (default: median).",
    )
    parser.add_argument(
        "--label-top-n",
        type=int,
        default=10,
        help="Maximum number of extreme points to label per scatter panel (default: 10).",
    )
    parser.add_argument(
        "--ignore-name-mismatch",
        action="store_true",
        help="Warn instead of raising an error if concept names differ between summary CSV and merged concepts.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="Output PNG DPI (default: 180).")
    return parser.parse_args()


def read_json_if_exists(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def first_non_empty(*values):
    for value in values:
        if value not in (None, ""):
            return Path(value)
    return None


def validate_args(args):
    sae_dir = Path(args.sae_dir)
    annotation_dir = Path(args.annotation_dir)
    if not sae_dir.is_dir():
        raise NotADirectoryError(f"SAE directory not found: {sae_dir}")
    if not annotation_dir.is_dir():
        raise NotADirectoryError(f"Annotation directory not found: {annotation_dir}")

    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}.")
    if args.saga_lam is not None and (not math.isfinite(args.saga_lam) or args.saga_lam < 0.0):
        raise ValueError(f"--saga-lam must be finite and >= 0, got {args.saga_lam}.")
    if args.saga_path_steps < 1:
        raise ValueError(f"--saga-path-steps must be >= 1, got {args.saga_path_steps}.")
    if not math.isfinite(args.saga_min_lam_ratio) or args.saga_min_lam_ratio <= 0.0 or args.saga_min_lam_ratio > 1.0:
        raise ValueError(f"--saga-min-lam-ratio must be in (0, 1], got {args.saga_min_lam_ratio}.")
    if args.saga_n_iters is not None and args.saga_n_iters < 1:
        raise ValueError(f"--saga-n-iters must be >= 1, got {args.saga_n_iters}.")
    if args.saga_step_size is not None and (not math.isfinite(args.saga_step_size) or args.saga_step_size <= 0.0):
        raise ValueError(f"--saga-step-size must be > 0, got {args.saga_step_size}.")
    if not math.isfinite(args.saga_alpha) or args.saga_alpha <= 0.0 or args.saga_alpha > 1.0:
        raise ValueError(f"--saga-alpha must be in (0, 1], got {args.saga_alpha}.")
    if args.agreement_threshold is not None and (
        not math.isfinite(args.agreement_threshold)
        or args.agreement_threshold < 0.0
        or args.agreement_threshold > 1.0
    ):
        raise ValueError(f"--agreement-threshold must be in [0, 1], got {args.agreement_threshold}.")
    if args.label_top_n < 0:
        raise ValueError(f"--label-top-n must be >= 0, got {args.label_top_n}.")
    if args.dpi < 1:
        raise ValueError(f"--dpi must be >= 1, got {args.dpi}.")

    sae_run_info = read_json_if_exists(sae_dir / "run_info.json")
    annotation_run_info = read_json_if_exists(annotation_dir / "run_info.json")

    ann_sae_dir = annotation_run_info.get("sae_dir")
    if ann_sae_dir:
        ann_sae_path = Path(ann_sae_dir)
        try:
            differs = ann_sae_path.resolve() != sae_dir.resolve()
        except OSError:
            differs = str(ann_sae_path) != str(sae_dir)
        if differs:
            print(
                f"Warning: {annotation_dir / 'run_info.json'} sae_dir ({ann_sae_path}) "
                f"differs from --sae-dir ({sae_dir}). Proceeding with --sae-dir."
            )

    concept_dir = first_non_empty(args.concept_dir, annotation_run_info.get("concept_dir"))
    concept_run_info = read_json_if_exists(concept_dir / "run_info.json") if concept_dir else {}

    activation_dir = first_non_empty(
        args.activation_dir,
        sae_run_info.get("activation_dir"),
        annotation_run_info.get("activation_dir"),
        concept_run_info.get("activation_dir"),
    )
    config_path = first_non_empty(
        args.config,
        sae_run_info.get("config"),
        annotation_run_info.get("config"),
        concept_run_info.get("config"),
    )

    missing = []
    if concept_dir is None:
        missing.append("--concept-dir")
    if activation_dir is None:
        missing.append("--activation-dir")
    if config_path is None:
        missing.append("--config")
    if missing:
        raise KeyError(
            "Could not resolve required paths from run_info.json. "
            f"Pass missing CLI option(s): {', '.join(missing)}"
        )

    if not config_path.is_file():
        raise FileNotFoundError(f"Config JSON not found: {config_path}")
    if not concept_dir.is_dir():
        raise NotADirectoryError(f"Concept directory not found: {concept_dir}")
    if not activation_dir.is_dir():
        raise NotADirectoryError(f"Activation directory not found: {activation_dir}")

    return sae_dir, annotation_dir, concept_dir, activation_dir, config_path


def resolve_device(requested_device):
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        return torch.device("cpu")
    return device


def load_autoencoder(sae_dir, device):
    checkpoint_paths = sorted(Path(sae_dir).glob("*.pt"))
    if len(checkpoint_paths) != 1:
        raise ValueError(f"{sae_dir} must contain exactly one SAE checkpoint .pt file, found {len(checkpoint_paths)}.")
    checkpoint_path = checkpoint_paths[0]
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["checkpoint_path"] = str(checkpoint_path)
    autoencoder = make_autoencoder(
        int(checkpoint["input_dim"]),
        int(checkpoint["latent_dim"]),
        device,
    )
    autoencoder.load_state_dict(checkpoint["state_dict"])
    autoencoder.eval()
    return autoencoder, checkpoint


def load_kept_indices(sae_dir):
    path = Path(sae_dir) / "pruning" / "kept_indices.pt"
    if not path.exists():
        raise FileNotFoundError(f"Kept indices tensor not found: {path}")
    kept_indices = torch.load(path, map_location="cpu").long()
    if kept_indices.ndim != 1 or kept_indices.numel() == 0:
        raise ValueError(f"{path} must contain a non-empty 1D tensor of kept SAE unit indices.")
    return kept_indices


def load_activation_rows(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Activation file not found: {path}")
    rows = torch.load(path, map_location="cpu")
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError(f"{path} must contain a non-empty list of activation rows.")
    features = torch.stack([row["features"].detach().float().cpu() for row in rows])
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    return features, labels


def load_merged_concepts(path, num_kept_units):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Merged concept CSV not found: {path}")
    concepts = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        if not {"unit", "concept_name", "merged_from"}.issubset(fieldnames):
            raise ValueError(f"{path} must have unit, concept_name, and merged_from columns.")
        for row in reader:
            concept_name = (row["concept_name"] or "").strip()
            if not concept_name:
                continue
            unit_id = int(row["unit"])
            if unit_id in concepts:
                raise ValueError(f"Duplicate unit id {unit_id} in {path}.")
            merged_from = [int(v.strip()) for v in row["merged_from"].split(",") if v.strip()]
            if not merged_from:
                raise ValueError(f"Concept {unit_id} in {path} has empty merged_from.")
            out_of_range = [u for u in merged_from if u < 0 or u >= num_kept_units]
            if out_of_range:
                raise ValueError(
                    f"Concept {unit_id} in {path} has merged_from unit id(s) outside 0..{num_kept_units - 1}: "
                    f"{out_of_range}"
                )
            concepts[unit_id] = {
                "orig_concept_id": unit_id,
                "concept_name": concept_name,
                "merged_from": merged_from,
            }
    if not concepts:
        raise ValueError(f"{path} contains no concepts.")
    return concepts


def load_concept_mapping(path):
    path = Path(path)
    if not path.exists():
        return None, set()
    kept_map = {}
    dropped_orig_ids = set()
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            new_raw = (row.get("new_concept_id") or "").strip()
            orig_raw = (row.get("orig_concept_id") or "").strip()
            if not orig_raw:
                continue
            orig_id = int(orig_raw)
            if status == "dropped":
                dropped_orig_ids.add(orig_id)
                continue
            if status and status != "kept":
                continue
            if not new_raw:
                continue
            kept_map[int(new_raw)] = orig_id
    return kept_map, dropped_orig_ids


def parse_optional_int(raw):
    text = (raw or "").strip() if raw is not None else ""
    if text == "":
        return None
    return int(text)


def load_summary_csv(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Annotation summary CSV not found: {path}")
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        required = {"concept_id", "concept_name", "llm_sae_agreement", "n_samples"}
        if not required.issubset(fieldnames):
            raise ValueError(f"{path} must contain columns: {sorted(required)}.")
        for row in reader:
            cid = int(row["concept_id"])
            if cid in rows:
                raise ValueError(f"Duplicate concept_id {cid} in {path}.")
            rows[cid] = {
                "summary_concept_id": cid,
                "concept_name": (row["concept_name"] or "").strip(),
                "llm_sae_agreement": float(row["llm_sae_agreement"]),
                "n_samples": int(row["n_samples"]),
                "tp": parse_optional_int(row.get("tp")),
                "fp": parse_optional_int(row.get("fp")),
                "fn": parse_optional_int(row.get("fn")),
                "tn": parse_optional_int(row.get("tn")),
            }
    if not rows:
        raise ValueError(f"{path} contains no rows.")
    return rows


def resolve_annotated_mapping(summary_rows, merged_concepts, kept_map, ignore_name_mismatch):
    annotated_by_orig = {}
    for summary_cid, srow in sorted(summary_rows.items()):
        if kept_map is not None:
            if summary_cid not in kept_map:
                raise ValueError(
                    f"Summary concept_id {summary_cid} ('{srow['concept_name']}') was not found as 'kept' in concept_mapping.csv."
                )
            orig_cid = kept_map[summary_cid]
        else:
            orig_cid = summary_cid

        if orig_cid not in merged_concepts:
            raise ValueError(
                f"Annotated concept_id {summary_cid} (orig_id={orig_cid}, '{srow['concept_name']}') "
                "is not present in concept_names_merged.csv."
            )
        merged_name = merged_concepts[orig_cid]["concept_name"]
        if srow["concept_name"] != merged_name:
            msg = (
                f"Concept name mismatch for orig_id={orig_cid} (summary_id={summary_cid}): "
                f"summary='{srow['concept_name']}' vs merged='{merged_name}'."
            )
            if ignore_name_mismatch:
                print(f"Warning: {msg}")
            else:
                raise ValueError(msg + " Pass --ignore-name-mismatch to proceed anyway.")
        if orig_cid in annotated_by_orig:
            raise ValueError(f"Duplicate mapping to orig_concept_id {orig_cid}.")
        annotated_by_orig[orig_cid] = srow
    return annotated_by_orig


def compute_confusion_metrics(tp, fp, fn, tn):
    if None in (tp, fp, fn, tn):
        return {
            "mcc": None,
            "pred1_rate": None,
            "actual_pos_rate": None,
            "abs_pred1_bias": None,
            "tpr": None,
            "tnr": None,
        }
    tp_f, fp_f, fn_f, tn_f = float(tp), float(fp), float(fn), float(tn)
    total = tp_f + fp_f + fn_f + tn_f
    if total <= 0.0:
        return {
            "mcc": None,
            "pred1_rate": None,
            "actual_pos_rate": None,
            "abs_pred1_bias": None,
            "tpr": None,
            "tnr": None,
        }
    pred1_rate = (tp_f + fp_f) / total
    actual_pos_rate = (tp_f + fn_f) / total
    abs_pred1_bias = abs(pred1_rate - actual_pos_rate)
    denom_sq = (tp_f + fp_f) * (tp_f + fn_f) * (tn_f + fp_f) * (tn_f + fn_f)
    mcc = ((tp_f * tn_f - fp_f * fn_f) / math.sqrt(denom_sq)) if denom_sq > 0.0 else None
    tpr = (tp_f / (tp_f + fn_f)) if (tp_f + fn_f) > 0.0 else None
    tnr = (tn_f / (tn_f + fp_f)) if (tn_f + fp_f) > 0.0 else None
    return {
        "mcc": mcc,
        "pred1_rate": pred1_rate,
        "actual_pos_rate": actual_pos_rate,
        "abs_pred1_bias": abs_pred1_bias,
        "tpr": tpr,
        "tnr": tnr,
    }


def balanced_accuracy_from_preds(preds, labels, num_classes):
    confusion_ids = labels * num_classes + preds
    confusion = torch.bincount(confusion_ids, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = confusion.diag()
    support = confusion.sum(dim=1)
    recall = tp.float() / support.clamp_min(1).float()
    return float(recall[support > 0].mean().item())


def binary_auroc_from_logits(logits, labels, num_classes):
    if num_classes != 2:
        return None
    y_np = labels.numpy()
    if np.unique(y_np).size < 2:
        return None
    probs = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
    return float(roc_auc_score(y_np, probs))


def evaluate_logits(logits, labels, num_classes):
    ce_loss = float(F.cross_entropy(logits.float(), labels).item())
    preds = logits.argmax(dim=1)
    acc = float((preds == labels).float().mean().item())
    bal_acc = balanced_accuracy_from_preds(preds, labels, num_classes)
    auroc = binary_auroc_from_logits(logits, labels, num_classes)
    return {
        "ce_loss": ce_loss,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "auroc": auroc,
    }


def extract_decoder_kept_matrix(autoencoder, input_dim, latent_dim, kept_indices):
    weight = autoencoder.decoder.weight.detach().float().cpu()
    # UnitNormDecoder stores (input_dim, latent_dim); check this shape first because
    # expansion_factor == 1 makes input_dim == latent_dim.
    if weight.shape == (input_dim, latent_dim):
        return weight[:, kept_indices]
    if weight.shape == (latent_dim, input_dim):
        return weight[kept_indices, :].T
    raise ValueError(
        f"Unexpected SAE decoder weight shape {tuple(weight.shape)} for "
        f"input_dim={input_dim}, latent_dim={latent_dim}."
    )


def extract_activations_and_baselines(
    autoencoder,
    classifier_head,
    train_features,
    train_labels,
    val_features,
    val_labels,
    kept_indices,
    batch_size,
    device,
):
    autoencoder.eval()
    classifier_head.eval()
    kept_indices_dev = kept_indices.to(device)

    train_chunks = []
    with torch.no_grad():
        for start in range(0, train_features.shape[0], batch_size):
            batch = train_features[start : start + batch_size].to(device)
            learned, _ = forward_sae(autoencoder, batch)
            train_chunks.append(learned[:, kept_indices_dev].detach().float().cpu())
    z_train = torch.cat(train_chunks, dim=0)

    val_chunks = []
    orig_logits_chunks = []
    full_logits_chunks = []
    with torch.no_grad():
        for start in range(0, val_features.shape[0], batch_size):
            batch = val_features[start : start + batch_size].to(device)
            learned, reconstructed = forward_sae(autoencoder, batch)
            val_chunks.append(learned[:, kept_indices_dev].detach().float().cpu())
            orig_logits_chunks.append(classifier_head(batch).detach().float().cpu())
            full_logits_chunks.append(classifier_head(reconstructed).detach().float().cpu())

        input_dim = int(train_features.shape[1])
        zero_bias_feature = autoencoder.post_decoder_bias(torch.zeros(1, input_dim, device=device))
        b_eff = classifier_head(zero_bias_feature).detach().float().cpu().squeeze(0)
        zero_logit = classifier_head(torch.zeros(1, input_dim, device=device)).detach().float().cpu()

    z_val = torch.cat(val_chunks, dim=0)
    orig_logits = torch.cat(orig_logits_chunks, dim=0)
    full_logits = torch.cat(full_logits_chunks, dim=0)
    zero_logits = zero_logit.expand(val_labels.shape[0], -1)

    if not isinstance(classifier_head, torch.nn.Linear):
        raise TypeError(f"Expected torch.nn.Linear classifier head, got {type(classifier_head).__name__}.")
    W_fc = classifier_head.weight.detach().float().cpu()
    num_classes = int(W_fc.shape[0])
    if num_classes < 2:
        raise ValueError(f"Classifier head must have at least 2 output classes, got {num_classes}.")
    if int(train_labels.min()) < 0 or int(train_labels.max()) >= num_classes:
        raise ValueError(
            f"Train labels outside [0, {num_classes - 1}]: min={int(train_labels.min())}, max={int(train_labels.max())}."
        )
    if int(val_labels.min()) < 0 or int(val_labels.max()) >= num_classes:
        raise ValueError(
            f"Validation labels outside [0, {num_classes - 1}]: min={int(val_labels.min())}, max={int(val_labels.max())}."
        )

    latent_dim = int(autoencoder.config.n_learned_features)
    D_kept = extract_decoder_kept_matrix(autoencoder, input_dim, latent_dim, kept_indices)
    W_eff = W_fc @ D_kept
    L_base = z_val @ W_eff.T + b_eff

    orig_metrics = evaluate_logits(orig_logits, val_labels, num_classes)
    full_metrics = evaluate_logits(full_logits, val_labels, num_classes)
    kept_metrics = evaluate_logits(L_base, val_labels, num_classes)
    zero_metrics = evaluate_logits(zero_logits, val_labels, num_classes)

    denom = zero_metrics["ce_loss"] - orig_metrics["ce_loss"] + 1e-8
    full_metrics["recovered_loss"] = (zero_metrics["ce_loss"] - full_metrics["ce_loss"]) / denom
    kept_metrics["recovered_loss"] = (zero_metrics["ce_loss"] - kept_metrics["ce_loss"]) / denom

    baselines = {
        "num_classes": num_classes,
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "num_kept_units": int(kept_indices.numel()),
        "original_backbone": orig_metrics,
        "full_sae": full_metrics,
        "kept_sae": kept_metrics,
        "zero_baseline": zero_metrics,
    }
    return z_train, z_val, W_eff, b_eff, L_base, baselines


def compute_class_diff_terms(z_val, val_labels, W_eff, num_classes):
    if num_classes == 2:
        delta_w = W_eff[1] - W_eff[0]
        weight_norm = delta_w.abs()
        has_both = bool((val_labels == 0).any() and (val_labels == 1).any())
        if has_both:
            mean_1 = z_val[val_labels == 1].mean(dim=0)
            mean_0 = z_val[val_labels == 0].mean(dim=0)
            diff_signed = (mean_1 - mean_0) * delta_w
            diff_abs = diff_signed.abs()
        else:
            diff_signed = None
            diff_abs = torch.zeros(z_val.shape[1], dtype=torch.float32)
        return delta_w, weight_norm, diff_signed, diff_abs, None

    W_c = W_eff - W_eff.mean(dim=0, keepdim=True)
    weight_norm = W_c.norm(dim=0)
    class_means = [z_val[val_labels == c].mean(dim=0) for c in range(num_classes) if (val_labels == c).any()]
    if len(class_means) >= 2:
        class_std = torch.stack(class_means, dim=0).std(dim=0, unbiased=False)
        diff_abs = class_std * weight_norm
    else:
        diff_abs = torch.zeros(z_val.shape[1], dtype=torch.float32)
    return None, weight_norm, None, diff_abs, W_c


def run_saga_probe(
    z_train,
    train_labels,
    z_val,
    val_labels,
    num_classes,
    config,
    args,
    device,
):
    from glm_saga.elasticnet import IndexedTensorDataset, maximum_reg_loader, train_saga
    from torch.utils.data import DataLoader

    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_mean = z_train.mean(dim=0)
    train_std = z_train.std(dim=0, unbiased=False)
    active_cols = train_std > 1e-8

    z_train_std = torch.zeros_like(z_train)
    z_val_std = torch.zeros_like(z_val)
    if bool(active_cols.any()):
        z_train_std[:, active_cols] = (z_train[:, active_cols] - train_mean[active_cols]) / train_std[active_cols]
        z_val_std[:, active_cols] = (z_val[:, active_cols] - train_mean[active_cols]) / train_std[active_cols]

    saga_batch_size = int(config.get("saga_batch_size", 32))
    saga_auto_weight = bool(config.get("saga_auto_weight", False))
    n_iters = int(args.saga_n_iters if args.saga_n_iters is not None else config.get("saga_n_iters", 5000))
    step_size = float(args.saga_step_size if args.saga_step_size is not None else config.get("saga_step_size", 0.1))
    alpha = float(args.saga_alpha)

    sample_weights = None
    if saga_auto_weight:
        _, class_counts = torch.unique(train_labels, return_counts=True)
        class_weights = 1.0 / class_counts.float()
        class_weights = class_weights / class_weights.sum()
        sample_weights = class_weights[train_labels].to(device)

    train_dataset = IndexedTensorDataset(z_train_std, train_labels, sample_weight=sample_weights)
    train_loader = DataLoader(train_dataset, batch_size=saga_batch_size, shuffle=True)

    num_units = int(z_train.shape[1])
    linear = torch.nn.Linear(num_units, num_classes).to(device)
    linear.weight.data.zero_()
    linear.bias.data.zero_()

    if args.saga_lam is not None:
        lams = [float(args.saga_lam)]
    else:
        max_lam = float(maximum_reg_loader(train_loader, group=False, metadata=None, family="multinomial")) / max(
            0.001, alpha
        )
        if not math.isfinite(max_lam) or max_lam <= 0.0:
            lams = [0.0]
        elif args.saga_path_steps == 1:
            lams = [max_lam]
        else:
            min_lam = max_lam * float(args.saga_min_lam_ratio)
            lams = torch.logspace(math.log10(max_lam), math.log10(min_lam), args.saga_path_steps).tolist()

    state = None
    z_val_dev = z_val_std.to(device)
    n_ex = int(train_labels.shape[0])
    max_lam_nonzero = torch.zeros(num_units, dtype=torch.float32)
    path_records = []

    print(f"Running SAGA probe across {len(lams)} lambda step(s) (n_iters={n_iters}, lr={step_size}, alpha={alpha})...")
    for step_idx, lam_val in enumerate(lams):
        lam_f = float(lam_val)
        state = train_saga(
            linear,
            train_loader,
            step_size,
            n_iters,
            lam_f,
            alpha,
            table_device=None,
            preprocess=None,
            group=False,
            verbose=None,
            state=state,
            n_ex=n_ex,
            n_classes=num_classes,
            tol=1e-4,
            lookbehind=None,
            family="multinomial",
            logger=lambda *_args, **_kwargs: None,
        )

        with torch.no_grad():
            val_logits = linear(z_val_dev).detach().float().cpu()
            W = linear.weight.detach().float().cpu()

        metrics = evaluate_logits(val_logits, val_labels, num_classes)
        if num_classes == 2:
            w_signed = W[1] - W[0]
            w_abs = w_signed.abs()
        else:
            w_signed = None
            W_c = W - W.mean(dim=0, keepdim=True)
            w_abs = W_c.norm(dim=0)

        nonzero_unit_mask = w_abs > 1e-5
        max_lam_nonzero[nonzero_unit_mask] = torch.maximum(
            max_lam_nonzero[nonzero_unit_mask],
            torch.full((int(nonzero_unit_mask.sum().item()),), lam_f, dtype=torch.float32),
        )

        nnz_units = int(nonzero_unit_mask.sum().item())
        nnz_weights = int((W.abs() > 1e-5).sum().item())
        path_records.append(
            {
                "step": step_idx,
                "lam": lam_f,
                "val_ce_loss": metrics["ce_loss"],
                "val_accuracy": metrics["accuracy"],
                "val_balanced_accuracy": metrics["balanced_accuracy"],
                "val_auroc": metrics["auroc"],
                "nonzero_units": nnz_units,
                "nonzero_weights": nnz_weights,
                "w_abs": w_abs,
                "w_signed": w_signed,
            }
        )

    finite_records = [rec for rec in path_records if math.isfinite(rec["val_ce_loss"])]
    candidates = finite_records if finite_records else path_records
    best_rec = min(candidates, key=lambda rec: (rec["val_ce_loss"], rec["nonzero_units"], -rec["lam"]))

    path_rows = []
    for rec in path_records:
        path_rows.append(
            {
                "step": rec["step"],
                "lam": rec["lam"],
                "val_ce_loss": rec["val_ce_loss"],
                "val_accuracy": rec["val_accuracy"],
                "val_balanced_accuracy": rec["val_balanced_accuracy"],
                "val_auroc": rec["val_auroc"] if rec["val_auroc"] is not None else "",
                "nonzero_units": rec["nonzero_units"],
                "nonzero_weights": rec["nonzero_weights"],
                "is_selected": 1 if rec["step"] == best_rec["step"] else 0,
            }
        )

    return {
        "best_step": best_rec["step"],
        "best_lam": best_rec["lam"],
        "best_val_ce_loss": best_rec["val_ce_loss"],
        "best_val_accuracy": best_rec["val_accuracy"],
        "best_val_balanced_accuracy": best_rec["val_balanced_accuracy"],
        "best_val_auroc": best_rec["val_auroc"],
        "best_nonzero_units": best_rec["nonzero_units"],
        "w_abs": best_rec["w_abs"],
        "w_signed": best_rec["w_signed"],
        "max_lam_nonzero": max_lam_nonzero,
        "path_rows": path_rows,
    }


def compute_unit_metrics(
    z_train,
    z_val,
    val_labels,
    W_eff,
    L_base,
    kept_indices,
    baselines,
    merged_concepts,
    saga_result,
):
    num_units = int(kept_indices.numel())
    num_classes = baselines["num_classes"]
    base_ce = baselines["kept_sae"]["ce_loss"]
    base_acc = baselines["kept_sae"]["accuracy"]
    base_auroc = baselines["kept_sae"]["auroc"]

    train_mean = z_train.mean(dim=0)
    train_std = z_train.std(dim=0, unbiased=False)
    val_mean = z_val.mean(dim=0)
    val_std = z_val.std(dim=0, unbiased=False)
    train_active_count = (z_train > 0).sum(dim=0)
    val_active_count = (z_val > 0).sum(dim=0)
    n_train = float(z_train.shape[0])
    n_val = float(z_val.shape[0])

    delta_w, weight_norm, diff_signed, diff_abs, W_c = compute_class_diff_terms(
        z_val, val_labels, W_eff, num_classes
    )

    unit_to_cids = {j: [] for j in range(num_units)}
    unit_to_names = {j: [] for j in range(num_units)}
    unit_to_sizes = {j: [] for j in range(num_units)}
    for orig_cid, info in sorted(merged_concepts.items()):
        for u in info["merged_from"]:
            unit_to_cids[u].append(str(orig_cid))
            unit_to_names[u].append(info["concept_name"])
            unit_to_sizes[u].append(str(len(info["merged_from"])))

    y_val_np = val_labels.numpy()
    can_univariate_auc = num_classes == 2 and np.unique(y_val_np).size == 2
    z_val_np = z_val.numpy()

    unit_rows = []
    mean_ablation_delta_ce = torch.zeros(num_units, dtype=torch.float32)
    dla_val_std_vec = val_std * weight_norm

    for j in range(num_units):
        L_abl = L_base + (train_mean[j] - z_val[:, j]).unsqueeze(1) * W_eff[:, j].unsqueeze(0)
        m_abl = evaluate_logits(L_abl, val_labels, num_classes)
        d_ce = m_abl["ce_loss"] - base_ce
        d_acc = base_acc - m_abl["accuracy"]
        d_auc = (base_auroc - m_abl["auroc"]) if (base_auroc is not None and m_abl["auroc"] is not None) else None
        mean_ablation_delta_ce[j] = float(d_ce)

        L_zero = L_base - z_val[:, j].unsqueeze(1) * W_eff[:, j].unsqueeze(0)
        zero_ce = float(F.cross_entropy(L_zero, val_labels).item())
        d_zero_ce = zero_ce - base_ce

        if can_univariate_auc and float(val_std[j]) > 0.0:
            uni_auc = float(roc_auc_score(y_val_np, z_val_np[:, j]))
            uni_auc_abs = abs(uni_auc - 0.5)
        else:
            uni_auc = None
            uni_auc_abs = None

        if num_classes == 2:
            raw_mean_abs = float((z_val[:, j] * delta_w[j]).abs().mean().item())
            w_signed_val = float(delta_w[j].item())
        else:
            raw_mean_abs = float(z_val[:, j].abs().mean().item() * weight_norm[j].item())
            w_signed_val = ""

        if saga_result is not None:
            saga_w_abs = float(saga_result["w_abs"][j].item())
            saga_w_signed = float(saga_result["w_signed"][j].item()) if saga_result["w_signed"] is not None else ""
            saga_nz = int(saga_w_abs > 1e-5)
            saga_max_lam = float(saga_result["max_lam_nonzero"][j].item())
        else:
            saga_w_abs = ""
            saga_w_signed = ""
            saga_nz = ""
            saga_max_lam = ""

        unit_rows.append(
            {
                "post_pruning_unit_id": j,
                "orig_sae_unit_id": int(kept_indices[j].item()),
                "merged_concept_ids": "|".join(unit_to_cids[j]),
                "merged_concept_names": "|".join(unit_to_names[j]),
                "merged_group_size": "|".join(unit_to_sizes[j]),
                "train_active_count": int(train_active_count[j].item()),
                "train_active_rate": float(train_active_count[j].item()) / n_train,
                "val_active_count": int(val_active_count[j].item()),
                "val_active_rate": float(val_active_count[j].item()) / n_val,
                "train_mean": float(train_mean[j].item()),
                "train_std": float(train_std[j].item()),
                "val_mean": float(val_mean[j].item()),
                "val_std": float(val_std[j].item()),
                "dla_weight_norm": float(weight_norm[j].item()),
                "dla_weight_signed": w_signed_val,
                "dla_train_std": float((train_std[j] * weight_norm[j]).item()),
                "dla_val_std": float(dla_val_std_vec[j].item()),
                "dla_val_mean_abs_raw": raw_mean_abs,
                "dla_val_class_diff_signed": float(diff_signed[j].item()) if diff_signed is not None else "",
                "dla_val_class_diff": float(diff_abs[j].item()),
                "val_mean_ablation_delta_ce": float(d_ce),
                "val_mean_ablation_delta_acc": float(d_acc),
                "val_mean_ablation_delta_auroc": float(d_auc) if d_auc is not None else "",
                "val_zero_ablation_delta_ce": float(d_zero_ce),
                "val_univariate_auroc": uni_auc if uni_auc is not None else "",
                "val_univariate_auroc_abs": uni_auc_abs if uni_auc_abs is not None else "",
                "saga_weight_abs": saga_w_abs,
                "saga_weight_signed": saga_w_signed,
                "saga_nonzero_best": saga_nz,
                "saga_max_lam_nonzero": saga_max_lam,
            }
        )

    unit_tensors = {
        "train_mean": train_mean,
        "train_active_count": train_active_count,
        "dla_val_std": dla_val_std_vec,
        "mean_ablation_delta_ce": mean_ablation_delta_ce,
        "delta_w": delta_w,
        "W_c": W_c,
    }
    return unit_rows, unit_tensors


def assign_quadrants(rows, metric_key, agr_cutoff, allow_zero_split=False):
    ann_rows = [r for r in rows if r["status"] == "annotated"]
    if not ann_rows:
        return None, "no_annotated_rows"

    vals = np.array([float(r[metric_key]) for r in ann_rows], dtype=np.float64)
    cutoff = float(np.median(vals))
    if allow_zero_split and cutoff == 0.0:
        rule = f"> 0.0 (median was 0.0; agreement cutoff={agr_cutoff:.4f})"
        is_high = lambda v: v > 0.0
    else:
        rule = f">= {cutoff:.6g} (median; agreement cutoff={agr_cutoff:.4f})"
        is_high = lambda v: v >= cutoff

    q_key = {
        "group_dla_val_std": "quadrant_dla",
        "group_mean_ablation_delta_ce": "quadrant_ablation",
        "saga_group_weight_max": "quadrant_saga",
    }[metric_key]

    for row in rows:
        if row["status"] != "annotated":
            row[q_key] = ""
            continue
        high_c = is_high(float(row[metric_key]))
        high_a = float(row["llm_sae_agreement"]) >= agr_cutoff
        code = ("H" if high_c else "L") + ("H" if high_a else "L")
        row[q_key] = QUADRANT_LABELS[code]

    return cutoff, rule


def compute_concept_rows(
    merged_concepts,
    annotated_by_orig,
    dropped_orig_ids,
    z_train,
    z_val,
    val_labels,
    W_eff,
    L_base,
    baselines,
    unit_rows,
    unit_tensors,
    saga_result,
    agreement_threshold,
):
    num_classes = baselines["num_classes"]
    base_ce = baselines["kept_sae"]["ce_loss"]
    base_acc = baselines["kept_sae"]["accuracy"]
    base_auroc = baselines["kept_sae"]["auroc"]
    train_mean = unit_tensors["train_mean"]
    delta_w = unit_tensors["delta_w"]
    W_c = unit_tensors["W_c"]
    has_both_binary = num_classes == 2 and bool((val_labels == 0).any() and (val_labels == 1).any())

    concept_rows = []
    for orig_cid, info in sorted(merged_concepts.items()):
        U = info["merged_from"]
        U_tensor = torch.tensor(U, dtype=torch.long)

        if orig_cid in annotated_by_orig:
            srow = annotated_by_orig[orig_cid]
            status = "annotated"
            summary_cid = srow["summary_concept_id"]
            n_samples = srow["n_samples"]
            agreement = srow["llm_sae_agreement"]
            tp, fp, fn, tn = srow["tp"], srow["fp"], srow["fn"], srow["tn"]
            conf = compute_confusion_metrics(tp, fp, fn, tn)
        else:
            status = "not_in_annotation" if orig_cid in dropped_orig_ids else "skipped"
            summary_cid = ""
            n_samples = ""
            agreement = ""
            tp = fp = fn = tn = None
            conf = compute_confusion_metrics(None, None, None, None)

        L_abl = L_base + (train_mean[U_tensor] - z_val[:, U_tensor]) @ W_eff[:, U_tensor].T
        m_abl = evaluate_logits(L_abl, val_labels, num_classes)
        group_abl_ce = m_abl["ce_loss"] - base_ce
        group_abl_acc = base_acc - m_abl["accuracy"]
        group_abl_auc = (base_auroc - m_abl["auroc"]) if (base_auroc is not None and m_abl["auroc"] is not None) else ""

        L_zero = L_base - z_val[:, U_tensor] @ W_eff[:, U_tensor].T
        group_zero_ce = float(F.cross_entropy(L_zero, val_labels).item()) - base_ce

        if num_classes == 2:
            s_val = z_val[:, U_tensor] @ delta_w[U_tensor]
            s_train = z_train[:, U_tensor] @ delta_w[U_tensor]
            group_dla_val_std = float(s_val.std(unbiased=False).item())
            group_dla_train_std = float(s_train.std(unbiased=False).item())
            if has_both_binary:
                diff_signed = float((s_val[val_labels == 1].mean() - s_val[val_labels == 0].mean()).item())
                diff_abs = abs(diff_signed)
            else:
                diff_signed = ""
                diff_abs = 0.0
        else:
            S_val = z_val[:, U_tensor] @ W_c[:, U_tensor].T
            S_train = z_train[:, U_tensor] @ W_c[:, U_tensor].T
            group_dla_val_std = float(torch.sqrt(S_val.var(dim=0, unbiased=False).sum()).item())
            group_dla_train_std = float(torch.sqrt(S_train.var(dim=0, unbiased=False).sum()).item())
            diff_signed = ""
            c_means = [S_val[val_labels == c].mean(dim=0) for c in range(num_classes) if (val_labels == c).any()]
            if len(c_means) >= 2:
                stacked = torch.stack(c_means, dim=0)
                diff_abs = float(torch.sqrt(stacked.var(dim=0, unbiased=False).sum()).item())
            else:
                diff_abs = 0.0

        group_train_any = float((z_train[:, U_tensor] > 0).any(dim=1).float().mean().item())
        group_val_any = float((z_val[:, U_tensor] > 0).any(dim=1).float().mean().item())
        unit_train_rate_max = max(float(unit_rows[u]["train_active_rate"]) for u in U)
        unit_dla_vals = [float(unit_rows[u]["dla_val_std"]) for u in U]
        unit_abl_vals = [float(unit_rows[u]["val_mean_ablation_delta_ce"]) for u in U]

        if saga_result is not None:
            saga_ws = [float(saga_result["w_abs"][u].item()) for u in U]
            saga_lams = [float(saga_result["max_lam_nonzero"][u].item()) for u in U]
            saga_group_max = max(saga_ws)
            saga_group_l1 = sum(saga_ws)
            saga_group_lam = max(saga_lams)
            saga_group_nz = sum(1 for w in saga_ws if w > 1e-5)
        else:
            saga_group_max = ""
            saga_group_l1 = ""
            saga_group_lam = ""
            saga_group_nz = ""

        concept_rows.append(
            {
                "orig_concept_id": orig_cid,
                "summary_concept_id": summary_cid,
                "concept_name": info["concept_name"],
                "status": status,
                "n_units": len(U),
                "merged_from": ", ".join(str(u) for u in U),
                "n_samples": n_samples,
                "llm_sae_agreement": agreement,
                "tp": tp if tp is not None else "",
                "fp": fp if fp is not None else "",
                "fn": fn if fn is not None else "",
                "tn": tn if tn is not None else "",
                "mcc": conf["mcc"] if conf["mcc"] is not None else "",
                "pred1_rate": conf["pred1_rate"] if conf["pred1_rate"] is not None else "",
                "actual_pos_rate": conf["actual_pos_rate"] if conf["actual_pos_rate"] is not None else "",
                "abs_pred1_bias": conf["abs_pred1_bias"] if conf["abs_pred1_bias"] is not None else "",
                "tpr": conf["tpr"] if conf["tpr"] is not None else "",
                "tnr": conf["tnr"] if conf["tnr"] is not None else "",
                "group_train_any_active_rate": group_train_any,
                "group_val_any_active_rate": group_val_any,
                "unit_train_active_rate_max": unit_train_rate_max,
                "group_dla_train_std": group_dla_train_std,
                "group_dla_val_std": group_dla_val_std,
                "group_dla_val_class_diff_signed": diff_signed,
                "group_dla_val_class_diff": diff_abs,
                "unit_dla_val_std_max": max(unit_dla_vals),
                "unit_dla_val_std_sum": sum(unit_dla_vals),
                "group_mean_ablation_delta_ce": group_abl_ce,
                "group_mean_ablation_delta_acc": group_abl_acc,
                "group_mean_ablation_delta_auroc": group_abl_auc,
                "unit_mean_ablation_delta_ce_max": max(unit_abl_vals),
                "group_zero_ablation_delta_ce": group_zero_ce,
                "saga_group_weight_max": saga_group_max,
                "saga_group_weight_l1": saga_group_l1,
                "saga_group_max_lam_nonzero": saga_group_lam,
                "saga_group_nonzero_count": saga_group_nz,
                "quadrant_dla": "",
                "quadrant_ablation": "",
                "quadrant_saga": "",
            }
        )

    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    if not ann_rows:
        raise ValueError("No annotated concepts matched merged concepts.")

    agr_vals = np.array([float(r["llm_sae_agreement"]) for r in ann_rows], dtype=np.float64)
    agr_cutoff = float(agreement_threshold) if agreement_threshold is not None else float(np.median(agr_vals))

    cutoffs = {
        "agreement": agr_cutoff,
        "agreement_source": "cli" if agreement_threshold is not None else "median",
        "rules": {},
    }
    dla_cut, dla_rule = assign_quadrants(concept_rows, "group_dla_val_std", agr_cutoff, allow_zero_split=False)
    abl_cut, abl_rule = assign_quadrants(
        concept_rows, "group_mean_ablation_delta_ce", agr_cutoff, allow_zero_split=False
    )
    cutoffs["group_dla_val_std"] = dla_cut
    cutoffs["group_mean_ablation_delta_ce"] = abl_cut
    cutoffs["rules"]["quadrant_dla"] = dla_rule
    cutoffs["rules"]["quadrant_ablation"] = abl_rule

    if saga_result is not None:
        saga_cut, saga_rule = assign_quadrants(
            concept_rows, "saga_group_weight_max", agr_cutoff, allow_zero_split=True
        )
        cutoffs["saga_group_weight_max"] = saga_cut
        cutoffs["rules"]["quadrant_saga"] = saga_rule

    return concept_rows, cutoffs


def safe_correlation(scope, x_metric, y_metric, xs, ys):
    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if x not in ("", None) and y not in ("", None) and math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    n = len(pairs)
    if n < 3:
        return {
            "scope": scope,
            "x_metric": x_metric,
            "y_metric": y_metric,
            "n": n,
            "spearman_rho": "",
            "spearman_p": "",
            "pearson_r": "",
            "pearson_p": "",
            "note": "n < 3",
        }
    x_arr = np.array([p[0] for p in pairs], dtype=np.float64)
    y_arr = np.array([p[1] for p in pairs], dtype=np.float64)
    if np.std(x_arr) == 0.0 or np.std(y_arr) == 0.0:
        return {
            "scope": scope,
            "x_metric": x_metric,
            "y_metric": y_metric,
            "n": n,
            "spearman_rho": "",
            "spearman_p": "",
            "pearson_r": "",
            "pearson_p": "",
            "note": "constant input",
        }
    rho, rho_p = stats.spearmanr(x_arr, y_arr)
    r, r_p = stats.pearsonr(x_arr, y_arr)
    return {
        "scope": scope,
        "x_metric": x_metric,
        "y_metric": y_metric,
        "n": n,
        "spearman_rho": float(rho) if math.isfinite(rho) else "",
        "spearman_p": float(rho_p) if math.isfinite(rho_p) else "",
        "pearson_r": float(r) if math.isfinite(r) else "",
        "pearson_p": float(r_p) if math.isfinite(r_p) else "",
        "note": "",
    }


def compute_all_correlations(concept_rows, unit_rows, saga_enabled):
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    x_metrics = [
        "group_dla_val_std",
        "group_dla_val_class_diff",
        "group_mean_ablation_delta_ce",
        "group_zero_ablation_delta_ce",
    ]
    if saga_enabled:
        x_metrics.extend(["saga_group_weight_max", "saga_group_max_lam_nonzero"])
    x_metrics.extend(["group_train_any_active_rate", "n_units"])

    y_metrics = ["llm_sae_agreement"]
    if any(r["mcc"] != "" for r in ann_rows):
        y_metrics.append("mcc")
    if any(r["abs_pred1_bias"] != "" for r in ann_rows):
        y_metrics.append("abs_pred1_bias")

    records = []
    for y_m in y_metrics:
        for x_m in x_metrics:
            records.append(
                safe_correlation(
                    "annotated_concepts",
                    x_m,
                    y_m,
                    [r[x_m] for r in ann_rows],
                    [r[y_m] for r in ann_rows],
                )
            )

    for scope_name, rows in (("annotated_concepts", ann_rows), ("all_merged_concepts", concept_rows)):
        for target_m in ("group_dla_val_std", "group_mean_ablation_delta_ce"):
            records.append(
                safe_correlation(
                    scope_name,
                    "group_train_any_active_rate",
                    target_m,
                    [r["group_train_any_active_rate"] for r in rows],
                    [r[target_m] for r in rows],
                )
            )

    for target_m in ("dla_val_std", "val_mean_ablation_delta_ce"):
        records.append(
            safe_correlation(
                "all_kept_units",
                "train_active_rate",
                target_m,
                [r["train_active_rate"] for r in unit_rows],
                [r[target_m] for r in unit_rows],
            )
        )
    return records


def compute_weighted_summaries(concept_rows, saga_enabled):
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    agrs = np.array([float(r["llm_sae_agreement"]) for r in ann_rows], dtype=np.float64)
    mcc_pairs = [
        (r, float(r["mcc"]))
        for r in ann_rows
        if r["mcc"] != "" and math.isfinite(float(r["mcc"]))
    ]
    unweighted_agr = float(np.mean(agrs))
    unweighted_mcc = float(np.mean([m for _, m in mcc_pairs])) if mcc_pairs else None

    weight_keys = ["group_dla_val_std", "group_mean_ablation_delta_ce"]
    if saga_enabled:
        weight_keys.append("saga_group_weight_max")

    summary = {
        "n_annotated": len(ann_rows),
        "unweighted_mean_agreement": unweighted_agr,
        "unweighted_median_agreement": float(np.median(agrs)),
        "unweighted_mean_mcc": unweighted_mcc,
        "weighted": {},
    }
    for key in weight_keys:
        w = np.clip(np.array([float(r[key]) for r in ann_rows], dtype=np.float64), 0.0, None)
        w_sum = float(w.sum())
        w_agr = float(np.sum(w * agrs) / w_sum) if w_sum > 0.0 else None
        if mcc_pairs:
            wm = np.clip(np.array([float(r[key]) for r, _ in mcc_pairs], dtype=np.float64), 0.0, None)
            wm_sum = float(wm.sum())
            w_mcc = float(np.sum(wm * np.array([m for _, m in mcc_pairs], dtype=np.float64)) / wm_sum) if wm_sum > 0.0 else None
        else:
            w_mcc = None
        summary["weighted"][key] = {
            "mean_agreement": w_agr,
            "delta_vs_unweighted_pp": (w_agr - unweighted_agr) * 100.0 if w_agr is not None else None,
            "mean_mcc": w_mcc,
        }
    return summary


def compute_topk_summary(concept_rows, saga_enabled):
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    n_ann = len(ann_rows)
    if n_ann == 0:
        return []
    full_mean_agr = float(np.mean([float(r["llm_sae_agreement"]) for r in ann_rows]))

    k_candidates = {k for k in (3, 5, 10, 15, 20, 30, 50) if 1 <= k <= n_ann}
    for frac in (0.1, 0.2, 0.3, 0.5, 1.0):
        k_candidates.add(max(1, min(n_ann, int(round(n_ann * frac)))))
    k_candidates.add(n_ann)
    ks = sorted(k_candidates)

    ranking_metrics = ["group_dla_val_std", "group_mean_ablation_delta_ce"]
    if saga_enabled:
        ranking_metrics.append("saga_group_weight_max")
    ranking_metrics.append("group_train_any_active_rate")

    rows = []
    for metric in ranking_metrics:
        ordered = sorted(
            ann_rows,
            key=lambda r: (-float(r[metric]), int(r["orig_concept_id"])),
        )
        for k in ks:
            top = ordered[:k]
            agrs = np.array([float(r["llm_sae_agreement"]) for r in top], dtype=np.float64)
            mccs = np.array(
                [float(r["mcc"]) for r in top if r["mcc"] != "" and math.isfinite(float(r["mcc"]))],
                dtype=np.float64,
            )
            mean_agr = float(np.mean(agrs))
            std_agr = float(np.std(agrs, ddof=1)) if k >= 2 else ""
            rows.append(
                {
                    "ranking_metric": metric,
                    "top_k": k,
                    "n_annotated": n_ann,
                    "fraction_of_annotated": float(k) / float(n_ann),
                    "mean_agreement": mean_agr,
                    "median_agreement": float(np.median(agrs)),
                    "std_agreement": std_agr,
                    "mean_mcc": float(np.mean(mccs)) if mccs.size else "",
                    "median_mcc": float(np.median(mccs)) if mccs.size else "",
                    "delta_mean_agr_vs_all_pp": (mean_agr - full_mean_agr) * 100.0,
                    "min_metric_in_topk": float(top[-1][metric]),
                }
            )
    return rows


def kept_unit_grid(num_units):
    if num_units <= 200:
        return list(range(num_units, -1, -1))
    points = set(range(0, min(31, num_units + 1)))
    points.add(num_units)
    for val in np.geomspace(31, num_units, 120):
        points.add(int(round(float(val))))
    for val in np.linspace(31, num_units, 60):
        points.add(int(round(float(val))))
    return sorted((p for p in points if 0 <= p <= num_units), reverse=True)


def compute_cumulative_pruning_curves(
    z_val,
    val_labels,
    W_eff,
    b_eff,
    baselines,
    unit_rows,
    train_mean,
    saga_enabled,
):
    num_units = int(z_val.shape[1])
    num_classes = baselines["num_classes"]
    orig_ce = baselines["original_backbone"]["ce_loss"]
    zero_ce = baselines["zero_baseline"]["ce_loss"]
    kept_ce = baselines["kept_sae"]["ce_loss"]
    kept_rec_loss = baselines["kept_sae"]["recovered_loss"]
    denom = zero_ce - orig_ce + 1e-8

    orderings = {
        "frequency_train_count": sorted(
            range(num_units),
            key=lambda j: (int(unit_rows[j]["train_active_count"]), j),
        ),
        "dla_val_std": sorted(
            range(num_units),
            key=lambda j: (float(unit_rows[j]["dla_val_std"]), j),
        ),
        "mean_ablation_delta_ce": sorted(
            range(num_units),
            key=lambda j: (float(unit_rows[j]["val_mean_ablation_delta_ce"]), j),
        ),
    }
    if saga_enabled:
        orderings["saga_probe"] = sorted(
            range(num_units),
            key=lambda j: (
                float(unit_rows[j]["saga_max_lam_nonzero"]),
                float(unit_rows[j]["saga_weight_abs"]),
                j,
            ),
        )

    grid = kept_unit_grid(num_units)
    rows = []
    for method, prune_order in orderings.items():
        for k_kept in grid:
            pruned = prune_order[: num_units - k_kept]
            z_abl = z_val.clone()
            if pruned:
                pruned_idx = torch.tensor(pruned, dtype=torch.long)
                z_abl[:, pruned_idx] = train_mean[pruned_idx]
            logits = z_abl @ W_eff.T + b_eff
            metrics = evaluate_logits(logits, val_labels, num_classes)
            rec_loss = (zero_ce - metrics["ce_loss"]) / denom
            rows.append(
                {
                    "method": method,
                    "kept_units": k_kept,
                    "pruned_units": num_units - k_kept,
                    "val_ce_loss": metrics["ce_loss"],
                    "val_ce_increase_vs_kept": metrics["ce_loss"] - kept_ce,
                    "val_recovered_loss": rec_loss,
                    "val_recovered_loss_drop": kept_rec_loss - rec_loss,
                    "val_accuracy": metrics["accuracy"],
                    "val_balanced_accuracy": metrics["balanced_accuracy"],
                    "val_auroc": metrics["auroc"] if metrics["auroc"] is not None else "",
                }
            )
    return rows


def write_csv_atomic(path, fieldnames, rows):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def truncate_label(text, max_len=22):
    if len(text) <= max_len:
        return text
    return text[: max_len - 1] + "…"


def select_extreme_points(ann_rows, x_key, y_key, top_n):
    if top_n <= 0 or not ann_rows:
        return []
    chosen = {}
    xs = [float(row[x_key]) for row in ann_rows]
    ys = [float(row[y_key]) for row in ann_rows]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_span = (x_max - x_min) if x_max > x_min else 1.0
    y_span = (y_max - y_min) if y_max > y_min else 1.0

    by_x_desc = sorted(ann_rows, key=lambda r: (-float(r[x_key]), int(r["orig_concept_id"])))
    by_y_desc = sorted(ann_rows, key=lambda r: (-float(r[y_key]), int(r["orig_concept_id"])))
    high_x_low_y = sorted(
        ann_rows,
        key=lambda r: ((float(r[y_key]) - y_min) / y_span - (float(r[x_key]) - x_min) / x_span),
    )
    k_each = max(1, math.ceil(top_n / 3))
    for bucket in (by_x_desc[:k_each], by_y_desc[:k_each], high_x_low_y[:k_each]):
        for row in bucket:
            if len(chosen) >= top_n:
                break
            chosen[int(row["orig_concept_id"])] = row
    return list(chosen.values())


def lookup_corr_text(corr_rows, x_metric, y_metric):
    for row in corr_rows:
        if row["scope"] == "annotated_concepts" and row["x_metric"] == x_metric and row["y_metric"] == y_metric:
            if row["spearman_rho"] == "":
                return f"rho=n/a ({row['note']})"
            return f"rho={row['spearman_rho']:+.3f} (p={row['spearman_p']:.3g})"
    return ""


def plot_scatter_grid(path, concept_rows, corr_rows, cutoffs, saga_enabled, label_top_n, dpi):
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    if not ann_rows:
        return

    configure_fonts_for_texts([r["concept_name"] for r in ann_rows])
    specs = [
        ("group_dla_val_std", "quadrant_dla", "Group DLA std"),
        ("group_mean_ablation_delta_ce", "quadrant_ablation", "Group Mean Ablation dCE"),
    ]
    if saga_enabled:
        specs.append(("saga_group_weight_max", "quadrant_saga", "Group SAGA |w| max"))

    has_mcc = sum(1 for r in ann_rows if r["mcc"] != "") >= 3
    y_specs = [("llm_sae_agreement", "SAE-MLLM Agreement (%)", 100.0, 50.0, "Chance (50%)")]
    if has_mcc:
        y_specs.append(("mcc", "MCC", 1.0, 0.0, "Random (0.0)"))

    n_rows = len(y_specs)
    n_cols = len(specs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.3 * n_rows), squeeze=False)

    for row_idx, (y_key, y_label, y_scale, ref_y, ref_label) in enumerate(y_specs):
        valid_rows = [r for r in ann_rows if r[y_key] != "" and math.isfinite(float(r[y_key]))]
        for col_idx, (x_key, q_key, x_label) in enumerate(specs):
            ax = axes[row_idx][col_idx]
            for q_label in QUADRANT_LABELS.values():
                pts = [r for r in valid_rows if r[q_key] == q_label]
                if not pts:
                    continue
                ax.scatter(
                    [float(r[x_key]) for r in pts],
                    [float(r[y_key]) * y_scale for r in pts],
                    color=QUADRANT_COLORS[q_label],
                    alpha=0.78,
                    s=46,
                    edgecolor="white",
                    linewidth=0.5,
                    label=QUADRANT_SHORT[q_label] if (row_idx == 0 and col_idx == 0) else None,
                    zorder=3,
                )

            ax.axhline(ref_y, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
            if y_key == "llm_sae_agreement":
                ax.axhline(
                    cutoffs["agreement"] * y_scale,
                    color="#4b5563",
                    linestyle=":",
                    linewidth=1.1,
                    zorder=2,
                )
            x_cut = cutoffs.get(x_key)
            if x_cut is not None and math.isfinite(float(x_cut)):
                ax.axvline(float(x_cut), color="#4b5563", linestyle=":", linewidth=1.1, zorder=2)

            for r in select_extreme_points(valid_rows, x_key, y_key, label_top_n):
                ax.annotate(
                    f"{r['orig_concept_id']}: {truncate_label(r['concept_name'])}",
                    (float(r[x_key]), float(r[y_key]) * y_scale),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#111827",
                    alpha=0.9,
                )

            corr_str = lookup_corr_text(corr_rows, x_key, y_key)
            ax.set_xlabel(x_label, fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=10)
            ax.set_title(f"{x_label}\n{corr_str}", fontsize=10)
            if y_key == "llm_sae_agreement":
                ax.set_ylim(0, 105)
            ax.grid(True, linestyle=":", alpha=0.45)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_topk_curves(path, topk_rows, concept_rows, dpi):
    if not topk_rows:
        return
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    full_mean_agr = float(np.mean([float(r["llm_sae_agreement"]) for r in ann_rows])) * 100.0
    mccs = [float(r["mcc"]) for r in ann_rows if r["mcc"] != ""]
    has_mcc = len(mccs) >= 3

    n_cols = 2 if has_mcc else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(5.8 * n_cols, 4.4), squeeze=False)
    metric_styles = {
        "group_dla_val_std": ("DLA std", "#2563eb", "-o"),
        "group_mean_ablation_delta_ce": ("Mean Ablation dCE", "#059669", "-s"),
        "saga_group_weight_max": ("SAGA |w| max", "#7c3aed", "-^"),
        "group_train_any_active_rate": ("Train Active Rate", "#ea580c", "--d"),
    }

    for metric, (label, color, fmt) in metric_styles.items():
        sub = [r for r in topk_rows if r["ranking_metric"] == metric]
        if not sub:
            continue
        sub.sort(key=lambda r: int(r["top_k"]))
        ks = [int(r["top_k"]) for r in sub]
        axes[0][0].plot(
            ks,
            [float(r["mean_agreement"]) * 100.0 for r in sub],
            fmt,
            color=color,
            label=label,
            linewidth=1.8,
            markersize=5,
        )
        if has_mcc:
            mcc_pts = [(int(r["top_k"]), float(r["mean_mcc"])) for r in sub if r["mean_mcc"] != ""]
            if mcc_pts:
                axes[0][1].plot(
                    [p[0] for p in mcc_pts],
                    [p[1] for p in mcc_pts],
                    fmt,
                    color=color,
                    label=label,
                    linewidth=1.8,
                    markersize=5,
                )

    axes[0][0].axhline(full_mean_agr, color="#4b5563", linestyle="--", linewidth=1.2, label="All annotated mean")
    axes[0][0].axhline(50.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Chance (50%)")
    axes[0][0].set_xlabel("Top-K selected concepts", fontsize=10)
    axes[0][0].set_ylabel("Mean SAE-MLLM Agreement (%)", fontsize=10)
    axes[0][0].set_title("Top-K Concept Selection vs Agreement", fontsize=11)
    axes[0][0].grid(True, linestyle=":", alpha=0.45)
    axes[0][0].legend(loc="best", fontsize=8.5)
    axes[0][0].spines["top"].set_visible(False)
    axes[0][0].spines["right"].set_visible(False)

    if has_mcc:
        axes[0][1].axhline(float(np.mean(mccs)), color="#4b5563", linestyle="--", linewidth=1.2, label="All annotated mean")
        axes[0][1].axhline(0.0, color="#dc2626", linestyle=":", linewidth=1.1, label="Random (0.0)")
        axes[0][1].set_xlabel("Top-K selected concepts", fontsize=10)
        axes[0][1].set_ylabel("Mean MCC", fontsize=10)
        axes[0][1].set_title("Top-K Concept Selection vs MCC", fontsize=11)
        axes[0][1].grid(True, linestyle=":", alpha=0.45)
        axes[0][1].legend(loc="best", fontsize=8.5)
        axes[0][1].spines["top"].set_visible(False)
        axes[0][1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_pruning_curves(path, pruning_rows, baselines, dpi):
    if not pruning_rows:
        return
    has_auroc = baselines["kept_sae"]["auroc"] is not None
    n_cols = 3 if has_auroc else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.3), squeeze=False)

    method_styles = {
        "frequency_train_count": ("Frequency (train count)", "#ea580c", "--"),
        "dla_val_std": ("DLA std", "#2563eb", "-"),
        "mean_ablation_delta_ce": ("Mean Ablation dCE", "#059669", "-"),
        "saga_probe": ("SAGA probe", "#7c3aed", "-."),
    }

    for method, (label, color, linestyle) in method_styles.items():
        sub = [r for r in pruning_rows if r["method"] == method]
        if not sub:
            continue
        sub.sort(key=lambda r: int(r["kept_units"]))
        xs = [int(r["kept_units"]) for r in sub]
        axes[0][0].plot(xs, [float(r["val_ce_loss"]) for r in sub], label=label, color=color, linestyle=linestyle, lw=1.8)
        axes[0][1].plot(
            xs,
            [float(r["val_accuracy"]) * 100.0 for r in sub],
            label=label,
            color=color,
            linestyle=linestyle,
            lw=1.8,
        )
        if has_auroc:
            auc_pts = [(int(r["kept_units"]), float(r["val_auroc"])) for r in sub if r["val_auroc"] != ""]
            if auc_pts:
                axes[0][2].plot(
                    [p[0] for p in auc_pts],
                    [p[1] for p in auc_pts],
                    label=label,
                    color=color,
                    linestyle=linestyle,
                    lw=1.8,
                )

    panels = [
        (axes[0][0], "Val CE Loss", baselines["original_backbone"]["ce_loss"], baselines["kept_sae"]["ce_loss"]),
        (
            axes[0][1],
            "Val Accuracy (%)",
            baselines["original_backbone"]["accuracy"] * 100.0,
            baselines["kept_sae"]["accuracy"] * 100.0,
        ),
    ]
    if has_auroc:
        panels.append(
            (
                axes[0][2],
                "Val AUROC",
                baselines["original_backbone"]["auroc"],
                baselines["kept_sae"]["auroc"],
            )
        )

    for ax, ylabel, orig_v, kept_v in panels:
        ax.axhline(orig_v, color="#111827", linestyle=":", linewidth=1.2, label="Original backbone")
        ax.axhline(kept_v, color="#6b7280", linestyle="--", linewidth=1.1, label="Kept SAE (all)")
        ax.set_xlabel("Kept SAE units (mean ablation of pruned units)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{ylabel} vs Kept Units", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False, fontsize=8.5)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_frequency_vs_contribution(path, unit_rows, concept_rows, corr_rows, label_top_n, dpi):
    if not unit_rows:
        return
    annotated_cids = {str(r["orig_concept_id"]) for r in concept_rows if r["status"] == "annotated"}
    is_ann = []
    for row in unit_rows:
        cids = [c for c in row["merged_concept_ids"].split("|") if c]
        is_ann.append(any(c in annotated_cids for c in cids))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    y_specs = [
        ("dla_val_std", "Unit DLA std"),
        ("val_mean_ablation_delta_ce", "Unit Mean Ablation dCE"),
    ]

    for idx, (y_key, y_label) in enumerate(y_specs):
        ax = axes[idx]
        ann_pts = [r for r, flag in zip(unit_rows, is_ann) if flag]
        other_pts = [r for r, flag in zip(unit_rows, is_ann) if not flag]

        if other_pts:
            ax.scatter(
                [float(r["train_active_rate"]) * 100.0 for r in other_pts],
                [float(r[y_key]) for r in other_pts],
                color="#9ca3af",
                alpha=0.55,
                s=28,
                label="Unannotated / skipped unit" if idx == 0 else None,
                zorder=2,
            )
        if ann_pts:
            ax.scatter(
                [float(r["train_active_rate"]) * 100.0 for r in ann_pts],
                [float(r[y_key]) for r in ann_pts],
                color="#2563eb",
                alpha=0.72,
                s=34,
                label="Annotated concept unit" if idx == 0 else None,
                zorder=3,
            )

        if label_top_n > 0:
            by_y = sorted(unit_rows, key=lambda r: (-float(r[y_key]), int(r["post_pruning_unit_id"])))
            by_freq_low_y = sorted(
                unit_rows,
                key=lambda r: (-float(r["train_active_rate"]), float(r[y_key]), int(r["post_pruning_unit_id"])),
            )
            half = max(1, label_top_n // 2)
            picked = {}
            for r in by_y[:half] + by_freq_low_y[:half]:
                picked[int(r["post_pruning_unit_id"])] = r
            for r in picked.values():
                ax.annotate(
                    f"u{r['post_pruning_unit_id']}",
                    (float(r["train_active_rate"]) * 100.0, float(r[y_key])),
                    xytext=(4, 3),
                    textcoords="offset points",
                    fontsize=7.5,
                    color="#111827",
                )

        corr_text = ""
        for crow in corr_rows:
            if crow["scope"] == "all_kept_units" and crow["x_metric"] == "train_active_rate" and crow["y_metric"] == y_key:
                if crow["spearman_rho"] != "":
                    corr_text = f"rho={crow['spearman_rho']:+.3f} (p={crow['spearman_p']:.3g})"
                break

        ax.set_xlabel("Train Firing Rate (%)", fontsize=10)
        ax.set_ylabel(y_label, fontsize=10)
        ax.set_title(f"Firing Rate vs {y_label}\n{corr_text}", fontsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def format_opt(val, fmt=".4f"):
    if val in ("", None):
        return "n/a"
    return format(float(val), fmt)


def build_summary_text(
    sae_dir,
    annotation_dir,
    concept_dir,
    activation_dir,
    split,
    baselines,
    saga_result,
    concept_rows,
    cutoffs,
    corr_rows,
    weighted_summary,
    topk_rows,
    pruning_rows,
):
    lines = []
    lines.append("=== SAE Classification Contribution vs SAE-MLLM Agreement ===")
    lines.append(f"SAE dir:        {sae_dir}")
    lines.append(f"Annotation dir: {annotation_dir} (split={split})")
    lines.append(f"Concept dir:    {concept_dir}")
    lines.append(f"Activation dir: {activation_dir}")
    lines.append(
        f"Dimensions:     input_dim={baselines['input_dim']}, latent_dim={baselines['latent_dim']}, "
        f"kept_units={baselines['num_kept_units']}, num_classes={baselines['num_classes']}"
    )

    lines.append("\n--- Validation Reconstruction & Classification Baselines ---")
    for name, key in (
        ("Original backbone", "original_backbone"),
        ("Full SAE", "full_sae"),
        ("Kept SAE", "kept_sae"),
        ("Zero baseline", "zero_baseline"),
    ):
        m = baselines[key]
        rec = format_opt(m.get("recovered_loss"), ".4f")
        lines.append(
            f"  {name:<18}: val_ce={m['ce_loss']:.5f}, val_acc={m['accuracy'] * 100:.2f}%, "
            f"val_bal_acc={m['balanced_accuracy'] * 100:.2f}%, val_auroc={format_opt(m['auroc'])}, "
            f"recovered_loss={rec}"
        )

    if saga_result is not None:
        lines.append(
            f"  SAGA probe (best):  step={saga_result['best_step']}, lam={saga_result['best_lam']:.6g}, "
            f"val_ce={saga_result['best_val_ce_loss']:.5f}, "
            f"val_acc={saga_result['best_val_accuracy'] * 100:.2f}%, "
            f"val_auroc={format_opt(saga_result['best_val_auroc'])}, "
            f"nonzero_units={saga_result['best_nonzero_units']}/{baselines['num_kept_units']}"
        )

    status_counts = {}
    for r in concept_rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    lines.append(
        "\n--- Concept Inventory ---\n"
        f"  total_merged={len(concept_rows)} | "
        + ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
    )

    lines.append("\n--- Unweighted vs Contribution-Weighted Agreement ---")
    lines.append(
        f"  Unweighted (n={weighted_summary['n_annotated']}): "
        f"mean_agr={weighted_summary['unweighted_mean_agreement'] * 100:.2f}%, "
        f"median_agr={weighted_summary['unweighted_median_agreement'] * 100:.2f}%, "
        f"mean_mcc={format_opt(weighted_summary['unweighted_mean_mcc'])}"
    )
    for key, wres in weighted_summary["weighted"].items():
        delta_str = f" ({wres['delta_vs_unweighted_pp']:+.2f} pp)" if wres["delta_vs_unweighted_pp"] is not None else ""
        lines.append(
            f"  Weighted by {key:<28}: "
            f"mean_agr={format_opt(wres['mean_agreement'] * 100 if wres['mean_agreement'] is not None else None, '.2f')}%"
            f"{delta_str}, mean_mcc={format_opt(wres['mean_mcc'])}"
        )

    lines.append("\n--- Correlations (Spearman / Pearson) ---")
    for row in corr_rows:
        if row["spearman_rho"] == "":
            lines.append(f"  [{row['scope']}] {row['x_metric']} vs {row['y_metric']}: n/a ({row['note']}, n={row['n']})")
        else:
            lines.append(
                f"  [{row['scope']}] {row['x_metric']} vs {row['y_metric']} (n={row['n']}): "
                f"Spearman rho={row['spearman_rho']:+.3f} (p={row['spearman_p']:.3g}), "
                f"Pearson r={row['pearson_r']:+.3f} (p={row['pearson_p']:.3g})"
            )

    lines.append("\n--- Quadrant Breakdown (Annotated Concepts) ---")
    lines.append(f"  Agreement cutoff ({cutoffs['agreement_source']}): {cutoffs['agreement'] * 100:.2f}%")
    ann_rows = [r for r in concept_rows if r["status"] == "annotated"]
    q_cols = [("quadrant_dla", "group_dla_val_std"), ("quadrant_ablation", "group_mean_ablation_delta_ce")]
    if saga_result is not None:
        q_cols.append(("quadrant_saga", "saga_group_weight_max"))
    for q_col, m_col in q_cols:
        lines.append(f"  {q_col} cutoff: {cutoffs['rules'][q_col]}")
        for q_label in QUADRANT_LABELS.values():
            q_rows = [r for r in ann_rows if r[q_col] == q_label]
            q_rows.sort(key=lambda r: -float(r[m_col]))
            preview = ", ".join(f"{r['orig_concept_id']}:{truncate_label(r['concept_name'], 18)}" for r in q_rows[:5])
            lines.append(f"    {q_label:<28} ({len(q_rows):>2}): {preview}")

    lines.append("\n--- Top-K Concept Selection ---")
    for metric in ("group_dla_val_std", "group_mean_ablation_delta_ce", "saga_group_weight_max", "group_train_any_active_rate"):
        sub = [r for r in topk_rows if r["ranking_metric"] == metric]
        if not sub:
            continue
        picks = [r for r in sub if r["top_k"] in {3, 5, 10, 20, sub[-1]["top_k"]}]
        parts = [
            f"k={r['top_k']}:{r['mean_agreement'] * 100:.1f}%({r['delta_mean_agr_vs_all_pp']:+.1f}pp)"
            for r in picks
        ]
        lines.append(f"  {metric:<30}: " + ", ".join(parts))

    lines.append("\n--- Cumulative Unit Pruning (Val CE Increase vs Kept Baseline) ---")
    kept_n = baselines["num_kept_units"]
    probe_targets = sorted({k for k in (kept_n, max(1, kept_n // 2), 30, 20, 10, 5, 3) if k <= kept_n}, reverse=True)
    for method in ("frequency_train_count", "dla_val_std", "mean_ablation_delta_ce", "saga_probe"):
        sub = {int(r["kept_units"]): r for r in pruning_rows if r["method"] == method}
        if not sub:
            continue
        parts = []
        for target_k in probe_targets:
            nearest_k = min(sub.keys(), key=lambda k: abs(k - target_k))
            rec = sub[nearest_k]
            parts.append(
                f"k={nearest_k}:acc={rec['val_accuracy'] * 100:.1f}%/dCE={rec['val_ce_increase_vs_kept']:+.4f}"
            )
        lines.append(f"  {method:<22}: " + ", ".join(parts))

    return "\n".join(lines)


def run_analysis(args):
    sae_dir, annotation_dir, concept_dir, activation_dir, config_path = validate_args(args)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = resolve_device(args.device or config.get("device", "cuda"))

    autoencoder, checkpoint = load_autoencoder(sae_dir, device)
    kept_indices = load_kept_indices(sae_dir)
    num_kept_units = int(kept_indices.numel())

    train_features, train_labels = load_activation_rows(activation_dir / "activations_train.pt")
    val_features, val_labels = load_activation_rows(activation_dir / "activations_val.pt")
    merged_concepts = load_merged_concepts(concept_dir / "concept_names_merged.csv", num_kept_units)
    kept_map, dropped_orig_ids = load_concept_mapping(annotation_dir / "concept_mapping.csv")
    summary_rows = load_summary_csv(annotation_dir / f"annotation_summary_{args.split}.csv")
    annotated_by_orig = resolve_annotated_mapping(
        summary_rows, merged_concepts, kept_map, ignore_name_mismatch=bool(args.ignore_name_mismatch)
    )

    batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else checkpoint.get("sae_config", {}).get("batch_size", 256)
    )
    classifier_head = get_classifier_head(config, device)

    z_train, z_val, W_eff, b_eff, L_base, baselines = extract_activations_and_baselines(
        autoencoder,
        classifier_head,
        train_features,
        train_labels,
        val_features,
        val_labels,
        kept_indices,
        batch_size,
        device,
    )

    saga_result = None
    if not args.skip_saga:
        saga_result = run_saga_probe(
            z_train,
            train_labels,
            z_val,
            val_labels,
            baselines["num_classes"],
            config,
            args,
            device,
        )

    unit_rows, unit_tensors = compute_unit_metrics(
        z_train,
        z_val,
        val_labels,
        W_eff,
        L_base,
        kept_indices,
        baselines,
        merged_concepts,
        saga_result,
    )
    concept_rows, cutoffs = compute_concept_rows(
        merged_concepts,
        annotated_by_orig,
        dropped_orig_ids,
        z_train,
        z_val,
        val_labels,
        W_eff,
        L_base,
        baselines,
        unit_rows,
        unit_tensors,
        saga_result,
        args.agreement_threshold,
    )

    saga_enabled = saga_result is not None
    corr_rows = compute_all_correlations(concept_rows, unit_rows, saga_enabled)
    weighted_summary = compute_weighted_summaries(concept_rows, saga_enabled)
    topk_rows = compute_topk_summary(concept_rows, saga_enabled)
    pruning_rows = compute_cumulative_pruning_curves(
        z_val,
        val_labels,
        W_eff,
        b_eff,
        baselines,
        unit_rows,
        unit_tensors["train_mean"],
        saga_enabled,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path("outputs")
        / "analysis"
        / "contribution_vs_agreement"
        / f"{annotation_dir.name}_{args.split}_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    write_csv_atomic(output_dir / "unit_contributions.csv", UNIT_FIELDNAMES, unit_rows)
    write_csv_atomic(output_dir / "concept_contribution_vs_agreement.csv", CONCEPT_FIELDNAMES, concept_rows)
    write_csv_atomic(output_dir / "correlations.csv", CORRELATION_FIELDNAMES, corr_rows)
    write_csv_atomic(output_dir / "topk_agreement_summary.csv", TOPK_FIELDNAMES, topk_rows)
    write_csv_atomic(output_dir / "cumulative_pruning_curve.csv", PRUNING_FIELDNAMES, pruning_rows)
    if saga_result is not None:
        write_csv_atomic(output_dir / "saga_path.csv", SAGA_PATH_FIELDNAMES, saga_result["path_rows"])

    plot_scatter_grid(
        output_dir / "scatter_contribution_vs_agreement.png",
        concept_rows,
        corr_rows,
        cutoffs,
        saga_enabled,
        args.label_top_n,
        args.dpi,
    )
    plot_topk_curves(output_dir / "topk_agreement_curve.png", topk_rows, concept_rows, args.dpi)
    plot_pruning_curves(output_dir / "cumulative_pruning_curve.png", pruning_rows, baselines, args.dpi)
    plot_frequency_vs_contribution(
        output_dir / "frequency_vs_contribution.png",
        unit_rows,
        concept_rows,
        corr_rows,
        args.label_top_n,
        args.dpi,
    )

    summary_text = build_summary_text(
        sae_dir,
        annotation_dir,
        concept_dir,
        activation_dir,
        args.split,
        baselines,
        saga_result,
        concept_rows,
        cutoffs,
        corr_rows,
        weighted_summary,
        topk_rows,
        pruning_rows,
    )
    (output_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")

    run_info = {
        "timestamp": timestamp,
        "sae_dir": str(sae_dir),
        "annotation_dir": str(annotation_dir),
        "concept_dir": str(concept_dir),
        "activation_dir": str(activation_dir),
        "config": str(config_path),
        "split": args.split,
        "device": str(device),
        "batch_size": batch_size,
        "skip_saga": bool(args.skip_saga),
        "baselines": baselines,
        "cutoffs": cutoffs,
        "weighted_summary": weighted_summary,
        "saga": (
            {
                "best_step": saga_result["best_step"],
                "best_lam": saga_result["best_lam"],
                "best_val_ce_loss": saga_result["best_val_ce_loss"],
                "best_val_accuracy": saga_result["best_val_accuracy"],
                "best_val_balanced_accuracy": saga_result["best_val_balanced_accuracy"],
                "best_val_auroc": saga_result["best_val_auroc"],
                "best_nonzero_units": saga_result["best_nonzero_units"],
            }
            if saga_result is not None
            else None
        ),
    }
    (output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print(summary_text)
    print(f"\nSaved outputs to {output_dir}")
    return output_dir


def main():
    args = parse_args()
    run_analysis(args)


if __name__ == "__main__":
    main()
