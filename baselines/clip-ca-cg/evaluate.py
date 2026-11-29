"""Evaluate a frozen selected checkpoint on the shared held-out test partition."""

import argparse

from datasets.authenticheck_data import fingerprint, load_experiment
from inference import predict_frame
from runtime import load_checkpoint, load_config, resolve_path, write_json, default_checkpoint
from training.eval import compute_metrics, evaluation_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--csv")
    parser.add_argument("--splits", required=True)
    parser.add_argument("--augmentations", help="Training-only CSV; paths resolve from the baseline folder")
    parser.add_argument("--allow-unreviewed-augmentations", action="store_true", help="Match a checkpoint trained with pending experimental drafts")
    parser.add_argument("--checkpoint", help="Defaults to best.pt inside the configured checkpoint_dir")
    parser.add_argument("--output", default="outputs/test_metrics.json")
    from runtime import add_research_arguments, configure_research
    add_research_arguments(parser)
    args = parser.parse_args()
    output_path = resolve_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"Report already exists: {output_path}; choose another filename")
    config = configure_research(load_config(args.config), args)
    augmentation_path = args.augmentations or config["data"].get("augmentations")
    assigned = load_experiment(
        resolve_path(args.csv or config["data"]["csv"]),
        resolve_path(args.splits or config["data"]["splits"]),
        resolve_path(augmentation_path) if augmentation_path else None,
        allow_unreviewed=args.allow_unreviewed_augmentations,
    )
    checkpoint_path = resolve_path(args.checkpoint) if args.checkpoint else default_checkpoint(config)
    checkpoint = load_checkpoint(checkpoint_path)
    from model_data import original_reviews, split_assignment_fingerprint
    from model_contract import EVALUATION_REPORT_VERSION
    metadata = checkpoint["training_metadata"]
    originals = original_reviews(assigned)
    if metadata.get("split_assignment_sha256") != split_assignment_fingerprint(assigned):
        raise ValueError("Baseline split provenance differs from this experiment")
    if metadata["dataset_sha256"] != fingerprint(assigned):
        raise ValueError("Evaluation dataset differs from the training dataset")
    for partition, name in [("train", "fit_review_ids"), ("validation", "validation_review_ids")]:
        expected = set(originals.loc[originals.partition.eq(partition) & originals.label.eq(0), "review_id"])
        if set(metadata[name]) != expected:
            raise ValueError(f"Checkpoint {partition} membership differs from shared splits")
    from datasets.clip_cache import ClipFeatureCache
    cache = ClipFeatureCache(config)
    if cache.metadata != metadata["clip_encoder"]:
        raise ValueError("Baseline cache/encoder/media differs from training")
    if cache.signature.get("media_manifest_sha256") != metadata.get("media_manifest_sha256"):
        raise ValueError("Baseline frozen media differs from training")
    test = assigned[assigned.partition.eq("test") & assigned.label.eq(0)]
    predictions, raw, _ = predict_frame(test, checkpoint_path)
    from stage2.evaluate_models import component_identity, file_hash
    report = {
        "report_version": EVALUATION_REPORT_VERSION,
        "model_identity": component_identity(checkpoint_path),
        "tokenizer_identity": component_identity(resolve_path(checkpoint["config"]["output"]["checkpoint_dir"]) / "tokenizer"),
        "clip_encoder": cache.metadata,
        "source_file_sha256": file_hash(resolve_path(args.csv or config["data"]["csv"])),
        "augmentation_usage": metadata.get("augmentation_usage"),
        "model_version": checkpoint["model_version"], "partition": "test",
        "review_count": len(test), "product_count": test.product_id.nunique(),
        "scope": "standalone ABSA on ground-truth Authentic reviews, ten shared aspects",
        "dataset_sha256": fingerprint(assigned),
        "metrics": compute_metrics(raw, checkpoint["threshold"]),
        "absa_evaluation": evaluation_report(test, raw, checkpoint), "predictions": predictions,
    }
    report["absa_evaluation"]["split_assignment_sha256"] = split_assignment_fingerprint(assigned)
    report["absa_evaluation"]["media_manifest_sha256"] = metadata.get("media_manifest_sha256")
    for partition in ("train", "validation"):
        cohort = originals[originals.partition.eq(partition) & originals.label.eq(0)]
        report["absa_evaluation"][f"{partition}_review_ids"] = sorted(cohort.review_id.tolist())
        report["absa_evaluation"][f"{partition}_sha256"] = fingerprint(cohort)
    write_json(output_path, report, overwrite=False)
    print("Held-out report saved:", output_path)


if __name__ == "__main__":
    main()
