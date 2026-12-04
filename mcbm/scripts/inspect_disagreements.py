import argparse
import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mcbm.data.utils import (
    get_classes,
    get_image_path,
    get_llm_image_transform,
    get_target_model,
)
from mcbm.scripts.train_sae import forward_sae, make_autoencoder


CATEGORY_ORDER = ("FN", "FP", "TP", "TN")

CATEGORY_SPECS = {
    "reference": {
        "row_title": "Reference\n(Train Top SAE)",
        "sheet_filename": "sheet_reference.png",
        "heatmap_sheet_filename": "sheet_reference_heatmap.png",
        "sheet_title": "Reference (Train Top SAE Activations)",
        "color": "#0f766e",
        "bg_color": "#ccfbf1",
    },
    "FN": {
        "row_title": "FN\n(SAE=1, LLM=0)",
        "sheet_filename": "sheet_FN_sae1_llm0.png",
        "heatmap_sheet_filename": "sheet_FN_sae1_llm0_heatmap.png",
        "sheet_title": "FN: SAE=1 (Active) vs LLM=0 (Absent)",
        "color": "#c2410c",
        "bg_color": "#ffedd5",
    },
    "FP": {
        "row_title": "FP\n(SAE=0, LLM=1)",
        "sheet_filename": "sheet_FP_sae0_llm1.png",
        "heatmap_sheet_filename": None,
        "sheet_title": "FP: SAE=0 (Inactive) vs LLM=1 (Present)",
        "color": "#7e22ce",
        "bg_color": "#f3e8ff",
    },
    "TP": {
        "row_title": "TP\n(SAE=1, LLM=1)",
        "sheet_filename": "sheet_TP_sae1_llm1.png",
        "heatmap_sheet_filename": "sheet_TP_sae1_llm1_heatmap.png",
        "sheet_title": "TP: SAE=1 (Active) & LLM=1 (Present)",
        "color": "#15803d",
        "bg_color": "#dcfce7",
    },
    "TN": {
        "row_title": "TN\n(SAE=0, LLM=0)",
        "sheet_filename": "sheet_TN_sae0_llm0.png",
        "heatmap_sheet_filename": None,
        "sheet_title": "TN: SAE=0 (Inactive) & LLM=0 (Absent)",
        "color": "#374151",
        "bg_color": "#f3f4f6",
    },
}

SAMPLES_FIELDNAMES = [
    "concept_id",
    "concept_name",
    "category",
    "rank_in_category",
    "image_name",
    "sae_label",
    "llm_label",
    "sae_activation",
    "cos_sim_to_active_centroid",
    "class_label",
    "class_name",
]

INDEX_FIELDNAMES = [
    "concept_id",
    "orig_concept_id",
    "concept_name",
    "n_units",
    "n_samples",
    "agreement",
    "tp",
    "fp",
    "fn",
    "tn",
    "pred1_rate",
    "tp_mean_act",
    "fn_mean_act",
    "fp_mean_cos",
    "tn_mean_cos",
    "summary_match",
    "output_subdir",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Visually inspect disagreements (FN/FP) vs agreements (TP/TN) between SAE activations "
            "and LLM annotations without making any LLM API calls."
        )
    )
    parser.add_argument(
        "--annotation-dir",
        required=True,
        help="Annotation directory containing annotations_<split>.pt (raw or *_cbm_ready).",
    )
    parser.add_argument(
        "--split",
        choices=["test", "train"],
        default="test",
        help="Annotation split to inspect (default: test).",
    )
    parser.add_argument(
        "--output-dir",
        help=(
            "Output directory for inspection sheets and tables. "
            "Defaults to outputs/analysis/disagreement_inspection/<annotation_dir>_<split>_<timestamp>."
        ),
    )
    parser.add_argument("--config", help="Optional override path to dataset config JSON.")
    parser.add_argument(
        "--concept-dir",
        help="Optional override path to merged concept directory containing concept_names_merged.csv.",
    )
    parser.add_argument("--activation-dir", help="Optional override path to activation directory.")
    parser.add_argument("--sae-dir", help="Optional override path to SAE directory.")
    parser.add_argument("--device", help="Torch device override, e.g. cuda, cuda:0, or cpu.")
    parser.add_argument(
        "--units",
        help="Comma-separated concept_ids (keys in annotations_<split>.pt) to inspect, e.g. 10,11,30.",
    )
    parser.add_argument(
        "--max-agreement",
        type=float,
        help="Inspect only concepts with reconstructed llm_sae_agreement <= this value (in [0, 1]).",
    )
    parser.add_argument(
        "--lowest-k",
        type=int,
        help="Sort filtered concepts by ascending agreement and inspect the lowest K concepts.",
    )
    parser.add_argument(
        "--max-per-group",
        type=int,
        default=16,
        help="Maximum images per category (TP, FP, FN, TN) in standalone sheets and individual exports (default: 16).",
    )
    parser.add_argument(
        "--num-reference",
        type=int,
        default=10,
        help="Maximum train top-SAE-activating reference images per concept (0 to disable, default: 10).",
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=4,
        help="Number of columns in standalone category sheets (default: 4).",
    )
    parser.add_argument(
        "--overview-cols",
        type=int,
        default=5,
        help="Number of sample columns per row in comparison_overview.png (default: 5).",
    )
    parser.add_argument(
        "--save-individual",
        action="store_true",
        help="Also export individual .jpg images organized into TP/FP/FN/TN/reference subfolders.",
    )
    parser.add_argument(
        "--with-heatmap",
        action="store_true",
        help="Load the backbone model and render SAE decoder-vector heatmap sheets for reference, FN, and TP.",
    )
    parser.add_argument(
        "--raw-image",
        action="store_true",
        help="Show original uncropped images instead of applying get_llm_image_transform.",
    )
    parser.add_argument(
        "--ignore-name-mismatch",
        action="store_true",
        help="Warn instead of raising an error if concept names differ between annotations and concept_names_merged.csv.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output PNG DPI (default: 150).",
    )
    return parser.parse_args()


def parse_units(value):
    if value is None:
        return None
    units = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        unit = int(stripped)
        if unit < 0:
            raise ValueError(f"--units cannot contain negative ids, got {unit}.")
        units.append(unit)
    if not units:
        raise ValueError("--units must contain at least one concept id.")
    return set(units)


def validate_args(args):
    annotation_dir = Path(args.annotation_dir)
    if not annotation_dir.is_dir():
        raise NotADirectoryError(f"Annotation directory not found: {annotation_dir}")

    if args.max_agreement is not None and (
        not math.isfinite(args.max_agreement) or args.max_agreement < 0.0 or args.max_agreement > 1.0
    ):
        raise ValueError(f"--max-agreement must be in [0, 1], got {args.max_agreement}.")
    if args.lowest_k is not None and args.lowest_k < 1:
        raise ValueError(f"--lowest-k must be >= 1, got {args.lowest_k}.")
    if args.max_per_group < 1:
        raise ValueError(f"--max-per-group must be >= 1, got {args.max_per_group}.")
    if args.num_reference < 0:
        raise ValueError(f"--num-reference must be >= 0, got {args.num_reference}.")
    if args.columns < 1:
        raise ValueError(f"--columns must be >= 1, got {args.columns}.")
    if args.overview_cols < 1:
        raise ValueError(f"--overview-cols must be >= 1, got {args.overview_cols}.")
    if args.dpi < 1:
        raise ValueError(f"--dpi must be >= 1, got {args.dpi}.")

    requested_units = parse_units(args.units)
    return annotation_dir, requested_units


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


def resolve_pipeline_paths(args, annotation_dir):
    annotation_run_info = read_json_if_exists(annotation_dir / "run_info.json")
    concept_dir = first_non_empty(args.concept_dir, annotation_run_info.get("concept_dir"))
    concept_run_info = read_json_if_exists(concept_dir / "run_info.json") if concept_dir else {}

    sae_dir = first_non_empty(
        args.sae_dir,
        annotation_run_info.get("sae_dir"),
        concept_run_info.get("sae_dir"),
    )
    sae_run_info = read_json_if_exists(sae_dir / "run_info.json") if sae_dir else {}

    activation_dir = first_non_empty(
        args.activation_dir,
        annotation_run_info.get("activation_dir"),
        concept_run_info.get("activation_dir"),
        sae_run_info.get("activation_dir"),
    )
    config_path = first_non_empty(
        args.config,
        annotation_run_info.get("config"),
        concept_run_info.get("config"),
        sae_run_info.get("config"),
    )

    missing = []
    if config_path is None:
        missing.append("--config")
    if concept_dir is None:
        missing.append("--concept-dir")
    if activation_dir is None:
        missing.append("--activation-dir")
    if sae_dir is None:
        missing.append("--sae-dir")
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
    if not sae_dir.is_dir():
        raise NotADirectoryError(f"SAE directory not found: {sae_dir}")

    return config_path, concept_dir, activation_dir, sae_dir


def resolve_device(requested_device):
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        return torch.device("cpu")
    return device


def load_annotations_pt(path):
    if not path.exists():
        raise FileNotFoundError(f"Annotation file not found: {path}")
    data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict):
        raise TypeError(f"{path} must contain a dictionary keyed by concept_id.")
    normalized = {}
    for raw_id, detail in data.items():
        concept_id = int(raw_id)
        if concept_id in normalized:
            raise ValueError(f"Duplicate concept_id {concept_id} in {path}.")
        if not isinstance(detail, dict) or "images" not in detail or "labels" not in detail:
            raise ValueError(f"Invalid entry for concept_id {concept_id} in {path}.")
        if len(detail["images"]) != len(detail["labels"]):
            raise ValueError(
                f"Concept {concept_id} in {path} has {len(detail['images'])} images "
                f"and {len(detail['labels'])} labels."
            )
        normalized[concept_id] = detail
    return normalized


def load_concept_mapping(path):
    if not path.exists():
        return None
    mapping = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            new_raw = (row.get("new_concept_id") or "").strip()
            orig_raw = (row.get("orig_concept_id") or "").strip()
            if status and status != "kept":
                continue
            if not new_raw or not orig_raw:
                continue
            mapping[int(new_raw)] = int(orig_raw)
    return mapping


def load_merged_concepts(path):
    if not path.exists():
        raise FileNotFoundError(f"Merged concept CSV not found: {path}")
    concepts = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        if not {"unit", "concept_name", "merged_from"}.issubset(fieldnames):
            raise ValueError(f"{path} must have unit, concept_name, and merged_from columns.")
        for row in reader:
            concept_name = row["concept_name"].strip()
            if not concept_name:
                continue
            unit_id = int(row["unit"])
            merged_from = [int(v.strip()) for v in row["merged_from"].split(",") if v.strip()]
            concepts[unit_id] = {
                "concept_id": unit_id,
                "concept_name": concept_name,
                "merged_from": merged_from,
            }
    if not concepts:
        raise ValueError(f"{path} contains no concepts.")
    return concepts


def load_summary_csv(path):
    if not path.exists():
        return None
    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = int(row["concept_id"])
            entry = {
                "concept_id": cid,
                "concept_name": (row.get("concept_name") or "").strip(),
                "llm_sae_agreement": float(row["llm_sae_agreement"]),
                "n_samples": int(row["n_samples"]),
            }
            for col in ("tp", "fp", "fn", "tn"):
                raw_val = (row.get(col) or "").strip()
                if raw_val != "":
                    entry[col] = int(raw_val)
            rows[cid] = entry
    return rows


def load_activation_rows(path):
    if not path.exists():
        raise FileNotFoundError(f"Activation file not found: {path}")
    rows = torch.load(path, map_location="cpu")
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError(f"{path} must contain a non-empty list of activation rows.")
    features = torch.stack([row["features"].detach().float().cpu() for row in rows])
    image_names = [str(row["image_name"]) for row in rows]
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)
    return features, image_names, labels


def image_split_for_activation_split(config, activation_file_split):
    if activation_file_split == "val" and config.get("val_split") is not None:
        return "train"
    return activation_file_split


def load_annotation_activations(config, activation_dir, split):
    activation_dir = Path(activation_dir)
    if split == "train":
        parts = []
        for source_split in ("train", "val"):
            features, image_names, labels = load_activation_rows(
                activation_dir / f"activations_{source_split}.pt"
            )
            image_split = image_split_for_activation_split(config, source_split)
            image_splits = [image_split] * len(image_names)
            parts.append((features, image_names, labels, image_splits))

        features = torch.cat([part[0] for part in parts], dim=0)
        image_names = [name for part in parts for name in part[1]]
        labels = torch.cat([part[2] for part in parts], dim=0)
        image_splits = [split_name for part in parts for split_name in part[3]]
        return features, image_names, labels, image_splits

    features, image_names, labels = load_activation_rows(activation_dir / "activations_test.pt")
    image_splits = ["test"] * len(image_names)
    return features, image_names, labels, image_splits


def load_reference_activations(activation_dir):
    features, image_names, labels = load_activation_rows(Path(activation_dir) / "activations_train.pt")
    image_splits = ["train"] * len(image_names)
    return features, image_names, labels, image_splits


def load_autoencoder(sae_dir, device):
    checkpoint_paths = sorted(Path(sae_dir).glob("*.pt"))
    if len(checkpoint_paths) != 1:
        raise ValueError(f"{sae_dir} must contain exactly one SAE checkpoint .pt file.")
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
        raise FileNotFoundError(f"kept_indices.pt not found: {path}")
    kept_indices = torch.load(path, map_location="cpu").long()
    if kept_indices.ndim != 1:
        raise ValueError(f"{path} must contain a 1D tensor of kept SAE unit indices.")
    return kept_indices


def original_unit_ids(post_pruning_unit_ids, kept_indices):
    unit_ids = torch.tensor(post_pruning_unit_ids, dtype=torch.long)
    if unit_ids.numel() == 0:
        raise ValueError("A merged concept must contain at least one source unit.")
    if int(unit_ids.min().item()) < 0 or int(unit_ids.max().item()) >= int(kept_indices.numel()):
        raise ValueError(
            f"merged_from contains unit ids outside the post-pruning range 0..{kept_indices.numel() - 1}."
        )
    return kept_indices[unit_ids].tolist()


def concept_activation(autoencoder, features, unit_ids, batch_size, device):
    """Exact replica of mcbm.scripts.annotate_concepts.concept_activation."""
    unit_ids_tensor = torch.tensor(unit_ids, dtype=torch.long, device=device)
    chunks = []

    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            end = min(start + batch_size, features.shape[0])
            batch = features[start:end].to(device)
            learned, _ = forward_sae(autoencoder, batch)
            chunks.append(learned[:, unit_ids_tensor].detach().cpu())

    activations = torch.cat(chunks, dim=0)
    if activations.shape[1] == 1:
        return activations[:, 0]

    scales = []
    valid_unit_indices = []
    for unit_index in range(activations.shape[1]):
        positive_values = activations[:, unit_index][activations[:, unit_index] > 0]
        if positive_values.numel() == 0:
            continue
        scales.append(torch.quantile(positive_values, 0.95))
        valid_unit_indices.append(unit_index)

    if not valid_unit_indices:
        return torch.zeros(features.shape[0])

    scales = torch.stack(scales)
    normalized = activations[:, valid_unit_indices] / scales
    return normalized.max(dim=1).values


def decoder_vector_for_unit(autoencoder, unit, input_dim, device):
    weight = autoencoder.decoder.weight.detach()
    if weight.shape[0] == input_dim:
        vector = weight[:, int(unit)]
    elif weight.shape[1] == input_dim:
        vector = weight[int(unit)]
    else:
        raise ValueError(
            f"Cannot read decoder vector from decoder weight with shape {tuple(weight.shape)}."
        )
    return vector.to(device)


def concept_decoder_vector(autoencoder, unit_ids, input_dim, device):
    vectors = [
        decoder_vector_for_unit(autoencoder, unit_id, input_dim, device)
        for unit_id in unit_ids
    ]
    return torch.stack(vectors).mean(dim=0)


def get_nested_module(model, layer_name):
    module = model
    for part in layer_name.split("."):
        module = getattr(module, part)
    return module


def get_parent_module(model, layer_name):
    parts = layer_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def get_feature_map_module(model, feature_layer):
    if feature_layer in {"layer1", "layer2", "layer3", "layer4"}:
        stage_number = int(feature_layer[-1])
        modules = [model.conv1, model.bn1, model.relu, model.maxpool]
        modules.extend(getattr(model, f"layer{index}") for index in range(1, stage_number + 1))
        return torch.nn.Sequential(*modules)

    parent, final_name = get_parent_module(model, feature_layer)
    if "pool" in final_name.lower() and isinstance(parent, torch.nn.Sequential):
        return torch.nn.Sequential(*list(parent.children())[:-1])
    return get_nested_module(model, feature_layer)


def compute_concept_map(image, model_fmaps, preprocess, concept_vector, device):
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        fmap = model_fmaps(image_tensor)
        if isinstance(fmap, (tuple, list)):
            fmap = fmap[0]
        fmap = fmap.squeeze(0)
        if fmap.ndim != 3:
            raise ValueError(f"Expected 3D feature map, got shape {tuple(fmap.shape)}.")
        concept_map = torch.sum(fmap * concept_vector.reshape(-1, 1, 1), dim=0)
        concept_map = torch.relu(concept_map)
    return concept_map


def compute_heatmap_threshold(top_images, model_fmaps, preprocess, concept_vector, device):
    max_values = []
    for image in top_images:
        concept_map = compute_concept_map(image, model_fmaps, preprocess, concept_vector, device)
        max_values.append(float(concept_map.max().detach().cpu()))
    return 0.5 * float(np.mean(max_values))


def render_heatmap_image(
    image,
    model_fmaps,
    preprocess,
    llm_image_transform,
    concept_vector,
    heatmap_threshold,
    device,
):
    concept_map = compute_concept_map(image, model_fmaps, preprocess, concept_vector, device)
    concept_map_max = concept_map.max() + 1e-8
    threshold = heatmap_threshold / concept_map_max
    concept_map = concept_map / concept_map_max

    llm_image = llm_image_transform(image).convert("RGB")
    image_array = np.asarray(llm_image, dtype=np.float32)
    image_height, image_width = image_array.shape[:2]
    concept_map_resized = F.interpolate(
        concept_map.unsqueeze(0).unsqueeze(0),
        size=(image_height, image_width),
        mode="bilinear",
        align_corners=False,
    )
    mask = torch.where(concept_map_resized[0][0] >= threshold, 1.0, 0.2).cpu().numpy()
    blend_weight = (0.3 + 0.7 * mask)[..., None]
    rendered_array = np.clip(np.round(image_array * blend_weight), 0, 255).astype(np.uint8)
    return Image.fromarray(rendered_array, mode="RGB")


def load_class_names_safe(dataset_name):
    try:
        raw_names = get_classes(dataset_name)
    except (FileNotFoundError, KeyError):
        return None
    names = [name.strip() for name in raw_names if name.strip()]
    return names if names else None


def resolve_class_name(class_label, class_names):
    if class_names is not None and 0 <= class_label < len(class_names):
        return class_names[class_label]
    return f"class_{class_label}"


def load_pil_image(dataset_name, split, image_name):
    return Image.open(get_image_path(dataset_name, split, image_name)).convert("RGB")


def build_image_index_map(image_names):
    mapping = {}
    duplicates = 0
    for idx, name in enumerate(image_names):
        if name in mapping:
            duplicates += 1
        mapping[name] = idx
    if duplicates:
        print(f"Warning: found {duplicates} duplicate image_name entries in activations.")
    return mapping


def parse_binary_llm_label(raw_label, concept_id, image_name):
    if isinstance(raw_label, bool):
        raise ValueError(
            f"Concept {concept_id}, image {image_name}: expected integer 0 or 1, got bool {raw_label!r}."
        )
    try:
        val = int(raw_label)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Concept {concept_id}, image {image_name}: invalid label {raw_label!r}."
        ) from exc
    if val not in (0, 1):
        raise ValueError(
            f"Concept {concept_id}, image {image_name}: label must be 0 or 1, got {val}."
        )
    return val


def classify_quadrant(sae_label, llm_label):
    if sae_label == 1 and llm_label == 1:
        return "TP"
    if sae_label == 0 and llm_label == 1:
        return "FP"
    if sae_label == 1 and llm_label == 0:
        return "FN"
    return "TN"


def check_summary_match(concept_id, n_samples, agreement, counts, summary_rows):
    if summary_rows is None or concept_id not in summary_rows:
        return ""
    row = summary_rows[concept_id]
    matches = (
        n_samples == row["n_samples"]
        and abs(agreement - row["llm_sae_agreement"]) <= 1e-6
    )
    if matches:
        for key in ("tp", "fp", "fn", "tn"):
            if key in row and counts[key.upper()] != row[key]:
                matches = False
                break
    if not matches:
        print(
            f"Warning: concept {concept_id} mismatch vs annotation_summary CSV: "
            f"reconstructed n={n_samples}, agr={agreement:.6f}, counts={counts}; "
            f"csv={row}"
        )
    return matches


def evaluate_concepts(
    annotations,
    merged_concepts,
    concept_mapping,
    summary_rows,
    requested_units,
    max_agreement,
    lowest_k,
    autoencoder,
    kept_indices,
    features,
    labels,
    image_splits,
    image_to_index,
    class_names,
    sae_batch_size,
    device,
    ignore_name_mismatch,
):
    candidate_ids = sorted(annotations)
    if requested_units is not None:
        missing_units = sorted(requested_units - set(candidate_ids))
        if missing_units:
            raise ValueError(
                f"Requested units not found in annotations: {missing_units}"
            )
        candidate_ids = [cid for cid in candidate_ids if cid in requested_units]

    evaluated = []
    input_dim = features.shape[1]

    for concept_id in candidate_ids:
        detail = annotations[concept_id]
        ann_name = str(detail.get("concept") or "").strip()
        orig_id = concept_mapping[concept_id] if concept_mapping is not None else concept_id
        if concept_mapping is not None and concept_id not in concept_mapping:
            raise KeyError(
                f"Concept {concept_id} is present in annotations but missing from kept rows in concept_mapping.csv."
            )
        if orig_id not in merged_concepts:
            raise KeyError(
                f"Concept {concept_id} (orig_concept_id={orig_id}) not found in concept_names_merged.csv."
            )

        merged_info = merged_concepts[orig_id]
        merged_name = merged_info["concept_name"]
        if ann_name and ann_name != merged_name:
            msg = (
                f"Concept name mismatch for concept_id={concept_id} (orig_id={orig_id}): "
                f"annotation='{ann_name}' vs merged_csv='{merged_name}'."
            )
            if not ignore_name_mismatch:
                raise ValueError(msg)
            print(f"Warning: {msg}")

        concept_name = ann_name or merged_name
        unit_ids = original_unit_ids(merged_info["merged_from"], kept_indices)
        activations = concept_activation(
            autoencoder,
            features,
            unit_ids,
            sae_batch_size,
            device,
        )

        raw_records = []
        for image_name, raw_label in zip(detail["images"], detail["labels"]):
            if raw_label is None:
                continue
            llm_label = parse_binary_llm_label(raw_label, concept_id, image_name)
            key = str(image_name)
            if key not in image_to_index:
                raise KeyError(
                    f"Image '{key}' for concept {concept_id} not found in activation split."
                )
            row_idx = image_to_index[key]
            act = float(activations[row_idx].item())
            sae_label = 1 if act > 0.0 else 0
            class_label = int(labels[row_idx].item())
            raw_records.append(
                {
                    "row_idx": row_idx,
                    "image_name": key,
                    "image_split": image_splits[row_idx],
                    "sae_label": sae_label,
                    "llm_label": llm_label,
                    "sae_activation": act,
                    "class_label": class_label,
                    "class_name": resolve_class_name(class_label, class_names),
                    "category": classify_quadrant(sae_label, llm_label),
                }
            )

        if not raw_records:
            print(f"Warning: skipping concept {concept_id} ({concept_name}) because it has 0 non-null labels.")
            continue

        active_row_indices = [rec["row_idx"] for rec in raw_records if rec["sae_label"] == 1]
        if active_row_indices:
            centroid = features[active_row_indices].mean(dim=0, keepdim=True)
        else:
            centroid = concept_decoder_vector(
                autoencoder,
                unit_ids,
                input_dim,
                device,
            ).detach().cpu().view(1, -1)

        sample_row_tensor = torch.tensor([rec["row_idx"] for rec in raw_records], dtype=torch.long)
        cos_sims = F.cosine_similarity(centroid, features[sample_row_tensor], dim=1).tolist()
        for rec, cos_sim in zip(raw_records, cos_sims):
            rec["cos_sim"] = float(cos_sim)

        grouped = {cat: [] for cat in CATEGORY_ORDER}
        for rec in raw_records:
            grouped[rec["category"]].append(rec)

        for cat in ("TP", "FN"):
            grouped[cat].sort(
                key=lambda item: (-item["sae_activation"], -item["cos_sim"], item["image_name"])
            )
        for cat in ("FP", "TN"):
            grouped[cat].sort(
                key=lambda item: (-item["cos_sim"], item["image_name"])
            )

        for cat in CATEGORY_ORDER:
            for rank, rec in enumerate(grouped[cat], start=1):
                rec["rank_in_category"] = rank

        counts = {cat: len(grouped[cat]) for cat in CATEGORY_ORDER}
        n_samples = len(raw_records)
        agreement = (counts["TP"] + counts["TN"]) / n_samples
        pred1_rate = (counts["TP"] + counts["FP"]) / n_samples
        summary_match = check_summary_match(concept_id, n_samples, agreement, counts, summary_rows)

        if max_agreement is not None and agreement > max_agreement:
            continue

        evaluated.append(
            {
                "concept_id": concept_id,
                "orig_concept_id": orig_id,
                "concept_name": concept_name,
                "n_units": len(unit_ids),
                "unit_ids": unit_ids,
                "n_samples": n_samples,
                "agreement": agreement,
                "pred1_rate": pred1_rate,
                "counts": counts,
                "grouped": grouped,
                "summary_match": summary_match,
            }
        )

    evaluated.sort(key=lambda item: (item["agreement"], item["concept_id"]))
    if lowest_k is not None:
        evaluated = evaluated[:lowest_k]
    return evaluated


def slugify(text, max_len=40):
    ascii_clean = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    if not ascii_clean:
        return "concept"
    return ascii_clean[:max_len].strip("_") or "concept"


def short_image_name(image_name, max_len=24):
    name = Path(image_name).name
    if len(name) <= max_len:
        return name
    head = (max_len - 3) // 2
    tail = max_len - 3 - head
    return f"{name[:head]}...{name[-tail:]}"


def mean_or_blank(items, key):
    if not items:
        return ""
    return float(np.mean([item[key] for item in items]))


def format_caption(category, item):
    short_name = short_image_name(item["image_name"])
    if category == "reference":
        return f"#{item['rank']} act={item['sae_activation']:.2f}"
    # \n{item['class_name']} | {short_name}
    if category in ("TP", "FN"):
        return (
            f"#{item['rank_in_category']} act={item['sae_activation']:.2f} "
            f"cos={item['cos_sim']:.2f}"
            # \n{item['class_name']} | {short_name}
        )
    return (
        f"#{item['rank_in_category']} cos={item['cos_sim']:.2f} act=0\n"
        # f"{item['class_name']} | {short_name}"
    )


def select_reference_items(
    ref_features,
    ref_image_names,
    ref_labels,
    ref_image_splits,
    autoencoder,
    unit_ids,
    sae_batch_size,
    device,
    class_names,
    limit,
):
    if limit <= 0 or ref_features is None:
        return []
    activations = concept_activation(
        autoencoder,
        ref_features,
        unit_ids,
        sae_batch_size,
        device,
    )
    active_indices = torch.where(activations > 0)[0]
    if active_indices.numel() == 0:
        return []
    sorted_positions = torch.argsort(activations[active_indices], descending=True)
    top_indices = active_indices[sorted_positions][:limit].tolist()
    items = []
    for rank, row_idx in enumerate(top_indices, start=1):
        class_label = int(ref_labels[row_idx].item())
        items.append(
            {
                "rank": rank,
                "row_idx": row_idx,
                "image_name": ref_image_names[row_idx],
                "image_split": ref_image_splits[row_idx],
                "sae_activation": float(activations[row_idx].item()),
                "class_label": class_label,
                "class_name": resolve_class_name(class_label, class_names),
            }
        )
    return items


def load_display_image(dataset_name, item, image_transform, raw_image, image_cache):
    cache_key = (item["image_split"], item["image_name"])
    raw_pil = image_cache.get(cache_key)
    if raw_pil is None:
        raw_pil = load_pil_image(dataset_name, item["image_split"], item["image_name"])
        image_cache[cache_key] = raw_pil
    if raw_image or image_transform is None:
        return raw_pil
    return image_transform(raw_pil)


def render_comparison_overview(
    path,
    concept_info,
    split,
    row_entries,
    overview_cols,
    dataset_name,
    image_transform,
    raw_image,
    image_cache,
    dpi,
):
    n_rows = len(row_entries)
    fig_width = max(10.0, 2.7 * overview_cols + 2.2)
    fig_height = max(4.5, 2.8 * n_rows + 1.1)
    fig, axes = plt.subplots(
        n_rows,
        overview_cols,
        figsize=(fig_width, fig_height),
        squeeze=False,
    )

    for row_idx, (category, items) in enumerate(row_entries):
        spec = CATEGORY_SPECS[category]
        shown_items = items[:overview_cols]
        row_label = f"{spec['row_title']}\n(n={len(items)})"

        for col_idx in range(overview_cols):
            ax = axes[row_idx, col_idx]
            ax.set_xticks([])
            ax.set_yticks([])

            if col_idx == 0:
                ax.set_ylabel(
                    row_label,
                    fontsize=9.5,
                    fontweight="bold",
                    color=spec["color"],
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=12,
                    bbox={
                        "boxstyle": "round,pad=0.35",
                        "facecolor": spec["bg_color"],
                        "edgecolor": spec["color"],
                        "linewidth": 1.2,
                    },
                )

            if col_idx < len(shown_items):
                item = shown_items[col_idx]
                img = load_display_image(
                    dataset_name,
                    item,
                    image_transform,
                    raw_image,
                    image_cache,
                )
                ax.imshow(img)
                ax.set_title(
                    format_caption(category, item),
                    fontsize=7.5,
                    pad=4,
                    color="#111827",
                )
                for spine in ax.spines.values():
                    spine.set_edgecolor(spec["color"])
                    spine.set_linewidth(1.4)
            else:
                if col_idx == 0 and len(shown_items) == 0:
                    ax.text(
                        0.5,
                        0.5,
                        "No samples",
                        ha="center",
                        va="center",
                        fontsize=10,
                        color="#6b7280",
                        transform=ax.transAxes,
                    )
                    ax.set_facecolor("#f9fafb")
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#d1d5db")
                        spine.set_linewidth(1.0)
                else:
                    ax.axis("off")

    counts = concept_info["counts"]
    suptitle = (
        f"Concept {concept_info['concept_id']}: \"{concept_info['concept_name']}\" ({split}) | "
        f"agr={concept_info['agreement']:.3f} | "
        f"TP={counts['TP']} FP={counts['FP']} FN={counts['FN']} TN={counts['TN']} | "
        f"units={concept_info['n_units']}"
    )
    fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.11, 0.01, 0.99, 0.96])
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def render_standalone_sheet(
    path,
    title,
    category,
    items,
    columns,
    render_fn,
    dpi,
):
    if not items:
        return
    n_items = len(items)
    n_cols = min(columns, n_items)
    n_rows = math.ceil(n_items / n_cols)
    spec = CATEGORY_SPECS[category]

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.9 * n_cols, 3.1 * n_rows + 0.7),
        squeeze=False,
    )
    for idx in range(n_rows * n_cols):
        row_idx = idx // n_cols
        col_idx = idx % n_cols
        ax = axes[row_idx, col_idx]
        if idx < n_items:
            item = items[idx]
            img = render_fn(item)
            ax.imshow(img)
            ax.set_title(format_caption(category, item), fontsize=8.0, pad=4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(spec["color"])
                spine.set_linewidth(1.2)
        else:
            ax.axis("off")

    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=spec["color"], y=0.99)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_samples_csv(path, concept_info):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLES_FIELDNAMES)
        writer.writeheader()
        for category in CATEGORY_ORDER:
            for item in concept_info["grouped"][category]:
                writer.writerow(
                    {
                        "concept_id": concept_info["concept_id"],
                        "concept_name": concept_info["concept_name"],
                        "category": category,
                        "rank_in_category": item["rank_in_category"],
                        "image_name": item["image_name"],
                        "sae_label": item["sae_label"],
                        "llm_label": item["llm_label"],
                        "sae_activation": f"{item['sae_activation']:.6f}",
                        "cos_sim_to_active_centroid": f"{item['cos_sim']:.6f}",
                        "class_label": item["class_label"],
                        "class_name": item["class_name"],
                    }
                )


def save_individual_group(out_dir, category, items, render_fn):
    if not items:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in items:
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(item["image_name"]).stem).strip("_") or "image"
        if category == "reference":
            filename = f"{item['rank']:03d}_act{item['sae_activation']:.2f}_{stem}.jpg"
        elif category in ("TP", "FN"):
            filename = (
                f"{item['rank_in_category']:03d}_act{item['sae_activation']:.2f}"
                f"_cos{item['cos_sim']:.2f}_{stem}.jpg"
            )
        else:
            filename = f"{item['rank_in_category']:03d}_cos{item['cos_sim']:.2f}_{stem}.jpg"
        img = render_fn(item)
        img.convert("RGB").save(out_dir / filename, format="JPEG", quality=95)


def write_index_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary_table(rows):
    print("\n=== Disagreement Inspection Summary ===")
    header = (
        f"{'id':>4} | {'agr':>6} | {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} | "
        f"{'fn_act':>7} | {'fp_cos':>7} | {'match':<5} | concept_name"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        fn_act = f"{row['fn_mean_act']:.3f}" if row["fn_mean_act"] != "" else "   -   "
        fp_cos = f"{row['fp_mean_cos']:.3f}" if row["fp_mean_cos"] != "" else "   -   "
        match_s = str(row["summary_match"]) if row["summary_match"] != "" else "-"
        print(
            f"{row['concept_id']:>4} | {row['agreement']:>6.3f} | "
            f"{row['tp']:>4} {row['fp']:>4} {row['fn']:>4} {row['tn']:>4} | "
            f"{fn_act:>7} | {fp_cos:>7} | {match_s:<5} | {row['concept_name']}"
        )


def prepare_output_dir(args, annotation_dir):
    if args.output_dir is not None:
        return Path(args.output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (
        Path("outputs")
        / "analysis"
        / "disagreement_inspection"
        / f"{annotation_dir.name}_{args.split}_{timestamp}"
    )


def main():
    args = parse_args()
    annotation_dir, requested_units = validate_args(args)
    config_path, concept_dir, activation_dir, sae_dir = resolve_pipeline_paths(
        args,
        annotation_dir,
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = resolve_device(args.device or config.get("device", "cuda"))

    annotations = load_annotations_pt(annotation_dir / f"annotations_{args.split}.pt")
    summary_rows = load_summary_csv(annotation_dir / f"annotation_summary_{args.split}.csv")
    concept_mapping = load_concept_mapping(annotation_dir / "concept_mapping.csv")
    merged_concepts = load_merged_concepts(concept_dir / "concept_names_merged.csv")

    autoencoder, checkpoint = load_autoencoder(sae_dir, device)
    kept_indices = load_kept_indices(sae_dir)
    sae_batch_size = int(
        checkpoint.get("sae_config", {}).get(
            "batch_size",
            config.get("sae_batch_size", 32),
        )
    )
    input_dim = int(checkpoint["input_dim"])

    features, image_names, labels, image_splits = load_annotation_activations(
        config,
        activation_dir,
        args.split,
    )
    image_to_index = build_image_index_map(image_names)
    class_names = load_class_names_safe(config["dataset"])

    selected_concepts = evaluate_concepts(
        annotations=annotations,
        merged_concepts=merged_concepts,
        concept_mapping=concept_mapping,
        summary_rows=summary_rows,
        requested_units=requested_units,
        max_agreement=args.max_agreement,
        lowest_k=args.lowest_k,
        autoencoder=autoencoder,
        kept_indices=kept_indices,
        features=features,
        labels=labels,
        image_splits=image_splits,
        image_to_index=image_to_index,
        class_names=class_names,
        sae_batch_size=sae_batch_size,
        device=device,
        ignore_name_mismatch=args.ignore_name_mismatch,
    )

    if not selected_concepts:
        print("No concepts matched the specified filters.")
        return

    need_references = args.num_reference > 0 or args.with_heatmap
    if need_references:
        ref_features, ref_image_names, ref_labels, ref_image_splits = load_reference_activations(
            activation_dir
        )
    else:
        ref_features = ref_image_names = ref_labels = ref_image_splits = None

    image_transform = None if args.raw_image else get_llm_image_transform(config["backbone"])
    llm_image_transform = get_llm_image_transform(config["backbone"]) if args.with_heatmap else None

    model_fmaps = None
    backbone_preprocess = None
    if args.with_heatmap:
        target_model, backbone_preprocess = get_target_model(config["backbone"], device)
        target_model.eval()
        model_fmaps = get_feature_map_module(target_model, config["feature_layer"]).to(device).eval()

    output_dir = prepare_output_dir(args, annotation_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing inspection outputs for {len(selected_concepts)} concept(s) to {output_dir}")

    index_rows = []
    for concept_info in selected_concepts:
        concept_id = concept_info["concept_id"]
        concept_name = concept_info["concept_name"]
        subdir_name = f"concept_{concept_id:04d}_{slugify(concept_name)}"
        concept_out_dir = output_dir / subdir_name
        concept_out_dir.mkdir(parents=True, exist_ok=True)

        ref_limit = args.num_reference if args.num_reference > 0 else (10 if args.with_heatmap else 0)
        all_ref_items = select_reference_items(
            ref_features=ref_features,
            ref_image_names=ref_image_names,
            ref_labels=ref_labels,
            ref_image_splits=ref_image_splits,
            autoencoder=autoencoder,
            unit_ids=concept_info["unit_ids"],
            sae_batch_size=sae_batch_size,
            device=device,
            class_names=class_names,
            limit=max(ref_limit, 10) if args.with_heatmap else ref_limit,
        )
        ref_items = all_ref_items[: args.num_reference] if args.num_reference > 0 else []

        write_samples_csv(concept_out_dir / "samples.csv", concept_info)

        image_cache = {}
        row_entries = []
        if args.num_reference > 0:
            row_entries.append(("reference", ref_items))
        for cat in CATEGORY_ORDER:
            row_entries.append((cat, concept_info["grouped"][cat]))

        render_comparison_overview(
            path=concept_out_dir / "comparison_overview.png",
            concept_info=concept_info,
            split=args.split,
            row_entries=row_entries,
            overview_cols=args.overview_cols,
            dataset_name=config["dataset"],
            image_transform=image_transform,
            raw_image=args.raw_image,
            image_cache=image_cache,
            dpi=args.dpi,
        )

        def default_render(item, cache=image_cache):
            return load_display_image(
                config["dataset"],
                item,
                image_transform,
                args.raw_image,
                cache,
            )

        if args.num_reference > 0 and ref_items:
            render_standalone_sheet(
                path=concept_out_dir / CATEGORY_SPECS["reference"]["sheet_filename"],
                title=(
                    f"Concept {concept_id}: \"{concept_name}\" | "
                    f"{CATEGORY_SPECS['reference']['sheet_title']} (top {len(ref_items)})"
                ),
                category="reference",
                items=ref_items,
                columns=args.columns,
                render_fn=default_render,
                dpi=args.dpi,
            )

        for cat in CATEGORY_ORDER:
            cat_items = concept_info["grouped"][cat][: args.max_per_group]
            if not cat_items:
                continue
            spec = CATEGORY_SPECS[cat]
            render_standalone_sheet(
                path=concept_out_dir / spec["sheet_filename"],
                title=(
                    f"Concept {concept_id}: \"{concept_name}\" ({args.split}) | "
                    f"{spec['sheet_title']} (showing {len(cat_items)}/{concept_info['counts'][cat]})"
                ),
                category=cat,
                items=cat_items,
                columns=args.columns,
                render_fn=default_render,
                dpi=args.dpi,
            )

        heatmap_cache = {}
        heatmap_render = None
        if args.with_heatmap:
            threshold_source_items = all_ref_items[:10]
            if not threshold_source_items:
                fallback_active = (
                    concept_info["grouped"]["TP"] + concept_info["grouped"]["FN"]
                )
                fallback_active.sort(key=lambda item: -item["sae_activation"])
                threshold_source_items = fallback_active[:10]

            if threshold_source_items:
                concept_vector = concept_decoder_vector(
                    autoencoder,
                    concept_info["unit_ids"],
                    input_dim,
                    device,
                )
                threshold_raw_images = [
                    load_display_image(
                        config["dataset"],
                        item,
                        None,
                        True,
                        image_cache,
                    )
                    for item in threshold_source_items
                ]
                heatmap_threshold = compute_heatmap_threshold(
                    threshold_raw_images,
                    model_fmaps,
                    backbone_preprocess,
                    concept_vector,
                    device,
                )

                def heatmap_render(
                    item,
                    h_cache=heatmap_cache,
                    i_cache=image_cache,
                    c_vec=concept_vector,
                    h_thresh=heatmap_threshold,
                ):
                    key = (item["image_split"], item["image_name"])
                    if key not in h_cache:
                        raw_pil = load_display_image(
                            config["dataset"],
                            item,
                            None,
                            True,
                            i_cache,
                        )
                        h_cache[key] = render_heatmap_image(
                            raw_pil,
                            model_fmaps,
                            backbone_preprocess,
                            llm_image_transform,
                            c_vec,
                            h_thresh,
                            device,
                        )
                    return h_cache[key]

                if args.num_reference > 0 and ref_items:
                    render_standalone_sheet(
                        path=concept_out_dir / CATEGORY_SPECS["reference"]["heatmap_sheet_filename"],
                        title=(
                            f"Concept {concept_id}: \"{concept_name}\" | "
                            f"{CATEGORY_SPECS['reference']['sheet_title']} Heatmap"
                        ),
                        category="reference",
                        items=ref_items,
                        columns=args.columns,
                        render_fn=heatmap_render,
                        dpi=args.dpi,
                    )
                for cat in ("FN", "TP"):
                    cat_items = concept_info["grouped"][cat][: args.max_per_group]
                    if not cat_items:
                        continue
                    spec = CATEGORY_SPECS[cat]
                    render_standalone_sheet(
                        path=concept_out_dir / spec["heatmap_sheet_filename"],
                        title=(
                            f"Concept {concept_id}: \"{concept_name}\" ({args.split}) | "
                            f"{spec['sheet_title']} Heatmap"
                        ),
                        category=cat,
                        items=cat_items,
                        columns=args.columns,
                        render_fn=heatmap_render,
                        dpi=args.dpi,
                    )

        if args.save_individual:
            indiv_root = concept_out_dir / "individual"
            if args.num_reference > 0 and ref_items:
                save_individual_group(indiv_root / "reference", "reference", ref_items, default_render)
                if heatmap_render is not None:
                    save_individual_group(
                        indiv_root / "reference_heatmap",
                        "reference",
                        ref_items,
                        heatmap_render,
                    )
            for cat in CATEGORY_ORDER:
                cat_items = concept_info["grouped"][cat][: args.max_per_group]
                if not cat_items:
                    continue
                save_individual_group(indiv_root / cat, cat, cat_items, default_render)
                if heatmap_render is not None and cat in ("FN", "TP"):
                    save_individual_group(
                        indiv_root / f"{cat}_heatmap",
                        cat,
                        cat_items,
                        heatmap_render,
                    )

        counts = concept_info["counts"]
        index_rows.append(
            {
                "concept_id": concept_id,
                "orig_concept_id": concept_info["orig_concept_id"],
                "concept_name": concept_name,
                "n_units": concept_info["n_units"],
                "n_samples": concept_info["n_samples"],
                "agreement": concept_info["agreement"],
                "tp": counts["TP"],
                "fp": counts["FP"],
                "fn": counts["FN"],
                "tn": counts["TN"],
                "pred1_rate": concept_info["pred1_rate"],
                "tp_mean_act": mean_or_blank(concept_info["grouped"]["TP"], "sae_activation"),
                "fn_mean_act": mean_or_blank(concept_info["grouped"]["FN"], "sae_activation"),
                "fp_mean_cos": mean_or_blank(concept_info["grouped"]["FP"], "cos_sim"),
                "tn_mean_cos": mean_or_blank(concept_info["grouped"]["TN"], "cos_sim"),
                "summary_match": concept_info["summary_match"],
                "output_subdir": subdir_name,
            }
        )

    csv_rows = []
    for row in index_rows:
        csv_rows.append(
            {
                **row,
                "agreement": f"{row['agreement']:.6f}",
                "pred1_rate": f"{row['pred1_rate']:.6f}",
                "tp_mean_act": f"{row['tp_mean_act']:.6f}" if row["tp_mean_act"] != "" else "",
                "fn_mean_act": f"{row['fn_mean_act']:.6f}" if row["fn_mean_act"] != "" else "",
                "fp_mean_cos": f"{row['fp_mean_cos']:.6f}" if row["fp_mean_cos"] != "" else "",
                "tn_mean_cos": f"{row['tn_mean_cos']:.6f}" if row["tn_mean_cos"] != "" else "",
            }
        )
    write_index_csv(output_dir / "index.csv", csv_rows)

    run_info = {
        "created_at": datetime.now().isoformat(),
        "annotation_dir": str(annotation_dir),
        "split": args.split,
        "config": str(config_path),
        "concept_dir": str(concept_dir),
        "activation_dir": str(activation_dir),
        "sae_dir": str(sae_dir),
        "device": str(device),
        "units": sorted(requested_units) if requested_units is not None else None,
        "max_agreement": args.max_agreement,
        "lowest_k": args.lowest_k,
        "max_per_group": args.max_per_group,
        "num_reference": args.num_reference,
        "columns": args.columns,
        "overview_cols": args.overview_cols,
        "save_individual": bool(args.save_individual),
        "with_heatmap": bool(args.with_heatmap),
        "raw_image": bool(args.raw_image),
        "n_exported_concepts": len(index_rows),
    }
    (output_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print_summary_table(index_rows)
    print(f"\nSaved index to {output_dir / 'index.csv'}")


if __name__ == "__main__":
    main()
