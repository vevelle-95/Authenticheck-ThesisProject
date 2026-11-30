"""Prepare, cross-fit, train, and validate our models. Final testing is separate."""

import argparse
from importlib.metadata import version
import json
import subprocess
import sys
from pathlib import Path

from model_contract import (
    ASPECTS, BASE_MODEL, BATCH_SIZE, DEFAULT_BUNDLE, DEFAULT_DATA_PATH,
    DEFAULT_WORK_DIR, EPOCHS, INPUT_VERSION, MAX_LENGTH,
    MODEL_VERSION, SENSORY_POLICY, SENTIMENT_TARGET_POLICY, TAXONOMY_VERSION, SEED,
    QUALITY_TEXT_POLICY, ROBERTA_TARGET_COLUMN,
)
from model_data import load_experiment, load_reviews, prepare_splits
from training_augmentation import augmentation_summary
from stage1.train_roberta import QUALITY_WEIGHTING_POLICIES
from stage2.train_xgboost import XGB_WEIGHTING_POLICIES

ROOT = Path(__file__).resolve().parent


def run_script(script, *arguments):
    print(f"Starting {script}", flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / script), *map(str, arguments)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--splits", help="Explicit split manifest for this experiment")
    parser.add_argument("--augmentations", help="Optional approved training-only augmentation CSV")
    parser.add_argument("--allow-unreviewed-augmentations", action="store_true", help="Experimental run: include pending drafts without marking them approved")
    parser.add_argument("--output", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument('--absa-encoder', default='roberta-base', help='Independent Stage 2 RoBERTa + BiGRU encoder')
    parser.add_argument('--absa-epochs', type=int, help='Stage 2 epochs; defaults to --epochs')
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED, help="Training seed; saved split assignments stay fixed")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--low-memory", action="store_true", help="Activation checkpointing, Adafactor, CUDA FP16")
    parser.add_argument("--start-at", choices=("oof", "roberta", "features", "xgboost", "absa"), default="oof")
    parser.add_argument("--gpu-memory-gb", type=float, help="VRAM target in decimal GB; reserves 0.3 GB for CUDA overhead")
    parser.add_argument("--resume-roberta", help="Saved final RoBERTa checkpoint; requires --start-at roberta")
    parser.add_argument("--require-cuda", action="store_true", help="Fail instead of silently running training on CPU")
    parser.add_argument('--quality-weighting', choices=QUALITY_WEIGHTING_POLICIES, default='uniform')
    parser.add_argument('--xgboost-sample-weighting', choices=XGB_WEIGHTING_POLICIES, default='row-balanced')
    from stage1.features import add_research_media_arguments
    add_research_media_arguments(parser)
    args = parser.parse_args()
    if args.absa_epochs is not None and args.absa_epochs < 1:
        parser.error('--absa-epochs must be positive')
    if not args.splits and (not args.validate_only or args.augmentations):
        parser.error("--splits is required for this experiment")
    if args.allow_unreviewed_augmentations and not args.augmentations:
        parser.error("--allow-unreviewed-augmentations requires --augmentations")
    if args.resume_roberta and args.start_at != "roberta":
        parser.error("--resume-roberta requires --start-at roberta so completed OOF models are not retrained")
    args.data = str(Path(args.data).resolve())
    if args.splits:
        args.splits = str(Path(args.splits).resolve())
    if args.augmentations:
        args.augmentations = str(Path(args.augmentations).resolve())
    args.output = str(Path(args.output).resolve())
    args.work_dir = str(Path(args.work_dir).resolve())
    if Path(args.base_model).is_dir():
        args.base_model = str(Path(args.base_model).resolve())
    if Path(args.absa_encoder).is_dir():
        args.absa_encoder = str(Path(args.absa_encoder).resolve())
    frame = load_reviews(args.data, require_annotations=True)
    if args.validate_only:
        if args.augmentations:
            frame = load_experiment(args.data, args.splits, args.augmentations, require_annotations=True,
                                    allow_unreviewed=args.allow_unreviewed_augmentations)
        print("Augmentation usage:", json.dumps(augmentation_summary(frame)))
        print(f"Validated {len(frame)} records; weights and partitions were not changed.")
        return
    assigned = prepare_splits(frame, args.splits)
    if args.augmentations:
        assigned = load_experiment(args.data, args.splits, args.augmentations, require_annotations=True,
                                   allow_unreviewed=args.allow_unreviewed_augmentations)
    print("Augmentation usage:", json.dumps(augmentation_summary(assigned)), flush=True)
    print(assigned.partition.value_counts().to_string(), flush=True)
    if args.prepare_only:
        return
    if args.require_cuda:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this Python environment; install CUDA-enabled PyTorch before training")
        print(f"Training GPU: {torch.cuda.get_device_name(0)}", flush=True)
    bundle, work = Path(args.output), Path(args.work_dir)
    common = ["--data", args.data, "--splits", args.splits]
    if args.augmentations:
        common += ["--augmentations", args.augmentations]
    if args.allow_unreviewed_augmentations:
        common += ["--allow-unreviewed-augmentations"]
    fitting = ["--epochs", args.epochs, "--batch-size", args.batch_size, "--max-length", args.max_length,
               "--seed", args.seed]
    if args.low_memory:
        fitting.append("--low-memory")
    stages = ("oof", "roberta", "features", "xgboost", "absa")
    def run_stage(stage, script, *arguments):
        if stages.index(stage) >= stages.index(args.start_at):
            if args.gpu_memory_gb is not None and stage != "xgboost":
                arguments = (*arguments, "--gpu-memory-gb", args.gpu_memory_gb)
            run_script(script, *arguments)
    if args.start_at == "oof":
        for destination in (bundle, work):
            if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
                raise FileExistsError(f"Use a fresh output directory: {destination}")
    run_stage("oof", "stage1/generate_oof_features.py", *common, *fitting, "--base-model", args.base_model,
               '--quality-weighting', args.quality_weighting,
               "--output", work / "oof_probabilities.csv", "--fold-dir", bundle / "oof")
    run_stage("roberta", "stage1/train_roberta.py", *common, *fitting, "--base-model", args.base_model,
               '--quality-weighting', args.quality_weighting,
               "--output", bundle / "dost_roberta",
               *(["--resume-from-checkpoint", args.resume_roberta] if args.resume_roberta else []),
               *(["--require-cuda"] if args.require_cuda else []))
    media = [item for name in ("media_manifest", "image_cache", "clip_image_revision", "clip_text_revision")
             if (value := getattr(args, name)) for item in ("--" + name.replace("_", "-"), value)]
    run_stage("features", "stage1/extract_6d_features.py", *common, "--oof", work / "oof_probabilities.csv",
               "--model", bundle / "dost_roberta", "--output", work / "6d_features.csv", *media)
    run_stage("xgboost", "stage2/train_xgboost.py", *common, "--features", work / "6d_features.csv",
               "--seed", args.seed,
               '--sample-weighting', args.xgboost_sample_weighting,
               "--output", bundle / "xgboost_meta_classifier.json")
    absa_fitting = ["--epochs", args.absa_epochs if args.absa_epochs is not None else args.epochs,
                    "--batch-size", args.batch_size, "--max-length", args.max_length, "--seed", args.seed]
    if args.low_memory:
        absa_fitting.append('--low-memory')
    run_stage("absa", "stage2/fine_tune_roberta_bigru.py", *common, *absa_fitting, "--encoder", args.absa_encoder,
               "--output", bundle / "absa_model")
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "manifest.json").write_text(json.dumps({
        "input_version": INPUT_VERSION, "taxonomy_version": TAXONOMY_VERSION,
        "sensory_domain_policy": SENSORY_POLICY,
        "sentiment_target_policy": SENTIMENT_TARGET_POLICY,
        "aspects": list(ASPECTS), "splits": str(Path(args.splits).resolve()),
        "test_evaluated": False, "low_memory_training": args.low_memory, "gpu_memory_target_gb": args.gpu_memory_gb,
        "augmentations": args.augmentations,
        "augmentation_policy": ("experimental-unreviewed-training-only-source-product-and-fold-v1"
                                if args.allow_unreviewed_augmentations else "approved-training-only-source-product-and-fold-v1"),
        "augmentation_usage": augmentation_summary(assigned),
        "model_version": MODEL_VERSION, "seed": args.seed,
        "quality_text_input": "review_text paired with bounded product_title + product_description",
        "quality_text_policy": QUALITY_TEXT_POLICY,
        "quality_weighting": args.quality_weighting,
        "xgboost_sample_weighting": args.xgboost_sample_weighting,
        "quality_target_columns": {"roberta": ROBERTA_TARGET_COLUMN, "xgboost": "ground_truth"},
        "absa_text_input": "review_text",
        "absa_architecture": "roberta_bigru", "absa_encoder": args.absa_encoder,
        "environment": {name: version(name) for name in (
            "torch", "transformers", "datasets", "scikit-learn", "xgboost", "sentence-transformers",
        )},
    }, indent=2), encoding="utf-8")
    print(f"Training/validation complete: {bundle}. Run stage2/evaluate_models.py separately for final testing.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"ERROR: {error}") from error
