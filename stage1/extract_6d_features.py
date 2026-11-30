"""Build XGBoost train/validation features; test features belong to final evaluation."""

import argparse
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from PIL import Image
from stage1.features import FeatureExtractor, add_research_media_arguments, load_image
from stage1.frozen_media import FrozenMedia
from model_contract import (
    DEFAULT_DATA_PATH, DEFAULT_FEATURES_PATH, DEFAULT_OOF_PATH, DEFAULT_ROBERTA_DIR,
    FEATURE_COLUMNS, INPUT_VERSION, ROBERTA_TARGET_COLUMN, quality_input_text,
)
from model_data import fingerprint, load_experiment, original_reviews, split_assignment_fingerprint


def cache_image(url, directory):
    path = directory / (hashlib.sha256(url.encode()).hexdigest() + ".png")
    if path.exists():
        try:
            with Image.open(path) as image:
                image.load()
            return path
        except (OSError, ValueError):
            pass
    image = load_image(url)
    if image is None:
        return None
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)
    return path


def build_features(assigned, oof_path, output, model_dir, extractor=None, *, verify_model=True):
    oof_path = Path(oof_path)
    oof = pd.read_csv(oof_path, dtype={"review_id": str, "product_id": str})
    metadata = json.loads(oof_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    if (metadata.get("dataset_sha256") != fingerprint(assigned) or metadata.get("input_version") != INPUT_VERSION
            or metadata.get("target_column") != ROBERTA_TARGET_COLUMN):
        raise ValueError("OOF features belong to a different dataset/input contract")
    if metadata.get("split_assignment_sha256") != split_assignment_fingerprint(assigned):
        raise ValueError("OOF provenance does not match this split assignment")
    training = assigned[assigned.partition.eq("train")]
    originals = original_reviews(assigned)
    prediction_cohort = original_reviews(training)
    if metadata.get("prediction_cohort_sha256") != fingerprint(prediction_cohort):
        raise ValueError("OOF prediction cohort must identify the original reviews")
    folds = metadata.get("folds", [])
    if len(folds) != 5 or {item.get("fold") for item in folds} != set(range(5)):
        raise ValueError("OOF metadata must include all five fitting/prediction cohorts")
    for item in folds:
        fit = training[training.fold.ne(item["fold"])]
        held = prediction_cohort[prediction_cohort.fold.eq(item["fold"])]
        if (set(item.get("fit_review_ids", [])) != set(fit.review_id)
                or set(item.get("predicted_review_ids", [])) != set(held.review_id)
                or set(item.get("fit_product_ids", [])) != set(fit.product_id)
                or set(item.get("predicted_product_ids", [])) != set(held.product_id)):
            raise ValueError("OOF provenance does not match the training folds")
    if verify_model:
        final_metadata = json.loads(Path(model_dir, "training_metadata.json").read_text(encoding="utf-8"))
        if final_metadata.get('quality_weighting', 'uniform') != metadata.get('quality_weighting', 'uniform'):
            raise ValueError('OOF and final RoBERTa use different quality weighting policies; regenerate matching OOF features')
        validation = assigned[assigned.partition.eq("validation")]
        if (final_metadata.get("target_column") != ROBERTA_TARGET_COLUMN
                or final_metadata.get("input_version") != INPUT_VERSION
                or set(final_metadata.get("fit_review_ids", [])) != set(training.review_id)
                or set(final_metadata.get("validation_review_ids", [])) != set(validation.review_id)
                or final_metadata.get("training_sha256") != fingerprint(training)):
            raise ValueError("Final RoBERTa checkpoint does not match this training/validation experiment")
    if oof.review_id.duplicated().any() or set(oof.review_id) != set(prediction_cohort.review_id):
        raise ValueError("OOF features must cover original training reviews exactly once")
    aligned = prediction_cohort[["review_id", "product_id", "fold"]].merge(
        oof, on=["review_id", "product_id", "fold"], validate="one_to_one",
    )
    if len(aligned) != len(prediction_cohort) or not aligned.apply(
        lambda row: row.probability_source == f"oof_fold_{row.fold}", axis=1,
    ).all():
        raise ValueError("OOF product/fold provenance mismatch")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # A changed checkpoint, OOF file, dataset, or split gets fresh row results.
    provenance = {
        "dataset": fingerprint(assigned), "input_version": INPUT_VERSION,
        "media": extractor.media_provenance() if isinstance(extractor, FeatureExtractor) else None,
        "splits": assigned[["review_id", "partition", "fold"]].to_dict("records"),
        "oof": hashlib.sha256(oof_path.read_bytes()).hexdigest(),
        "model": str(Path(model_dir).resolve()),
        "model_files": [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                        for p in sorted(Path(model_dir).glob("*")) if p.is_file()],
    }
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    checkpoints = output.parent / (output.stem + ".progress") / signature
    checkpoints.mkdir(parents=True, exist_ok=True)
    lookup = aligned.set_index("review_id")
    records = []
    source = originals[originals.partition.ne("test")].to_dict("records")
    started = time.monotonic()
    completed = {p.stem for p in checkpoints.glob("*.json")}
    pending = [row for row in source if hashlib.sha256(row["review_id"].encode()).hexdigest() not in completed]
    initial_count = len(source) - len(pending)
    print(f"Feature extraction: resuming {initial_count}/{len(source)} saved reviews", flush=True)
    with ThreadPoolExecutor(max_workers=4) as downloads:
        futures = {}
        if extractor is None:
            extractor = FeatureExtractor(model_dir)
        if isinstance(extractor, FeatureExtractor) and not isinstance(extractor.image_loader, FrozenMedia):
            image_dir = output.parent / "image_cache"
            image_dir.mkdir(parents=True, exist_ok=True)
            urls = dict.fromkeys(url for row in pending for url in row["image_urls"])
            print(f"Preparing {len(urls)} image URLs with four download workers", flush=True)
            futures = {url: downloads.submit(cache_image, url, image_dir) for url in urls}

            def cached_loader(url):
                path = futures[url].result()
                if path is None:
                    return None
                with Image.open(path) as image:
                    return image.convert("RGB")

            extractor.image_loader = cached_loader
        try:
            for index, row in enumerate(source, 1):
                checkpoint = checkpoints / (hashlib.sha256(row["review_id"].encode()).hexdigest() + ".json")
                if checkpoint.exists():
                    records.append(json.loads(checkpoint.read_text(encoding="utf-8")))
                    continue
                probabilities = lookup.loc[row["review_id"], list(FEATURE_COLUMNS[:4])].tolist() if row["partition"] == "train" else None
                features, best, scores = extractor.extract(
                    quality_input_text(row), row["image_urls"], row["star_rating"], probabilities,
                )
                record = {
                    "review_id": row["review_id"], "product_id": row["product_id"],
                    "partition": row["partition"], "fold": row["fold"], "ground_truth": row["label"],
                    "probability_source": f"oof_fold_{row['fold']}" if row["partition"] == "train" else "final_roberta",
                    **dict(zip(FEATURE_COLUMNS, features)), "best_image_url": best,
                    "image_scores": json.dumps(scores),
                }
                temporary = checkpoint.with_suffix(".tmp")
                temporary.write_text(json.dumps(record), encoding="utf-8")
                os.replace(temporary, checkpoint)
                records.append(record)
                if index == 1 or index % 10 == 0 or index == len(source):
                    elapsed = time.monotonic() - started
                    processed = len(records) - initial_count
                    remaining = elapsed / max(1, processed) * (len(source) - len(records))
                    print(f"Feature extraction: {index}/{len(source)}, elapsed={elapsed / 60:.1f}m, estimated remaining={remaining / 60:.1f}m; saved progress", flush=True)
        except BaseException:
            for future in futures.values():
                future.cancel()
            raise
    pd.DataFrame(records).to_csv(output, index=False)
    output.with_suffix(".metadata.json").write_text(json.dumps({
        "input_version": INPUT_VERSION, "dataset_sha256": fingerprint(assigned),
        "original_cohort_sha256": fingerprint(originals),
        "split_assignment_sha256": split_assignment_fingerprint(assigned),
        "media": extractor.media_provenance() if isinstance(extractor, FeatureExtractor) else None,
        "quality_weighting": metadata.get('quality_weighting', 'uniform'),
    }, indent=2), encoding="utf-8")
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--splits", required=True, help="Explicit experiment split manifest")
    parser.add_argument("--augmentations", help="Approved training-only augmentation CSV; use the same file throughout the experiment")
    parser.add_argument("--allow-unreviewed-augmentations", action="store_true", help="Experimental run: include pending drafts without marking them approved")
    parser.add_argument("--oof", default=str(DEFAULT_OOF_PATH))
    parser.add_argument("--output", default=str(DEFAULT_FEATURES_PATH))
    parser.add_argument("--model", default=str(DEFAULT_ROBERTA_DIR))
    parser.add_argument("--gpu-memory-gb", type=float)
    add_research_media_arguments(parser)
    args = parser.parse_args()
    from gpu_memory import configure_gpu_memory
    configure_gpu_memory(args.gpu_memory_gb)
    assigned = load_experiment(args.data, args.splits, args.augmentations,
                               allow_unreviewed=args.allow_unreviewed_augmentations)
    extractor = FeatureExtractor(args.model)
    extractor.configure_research_media(args)
    result = build_features(assigned, args.oof, args.output, args.model, extractor=extractor)
    print(f"Saved {len(result)} train/validation feature rows. Test products were not processed.")


if __name__ == "__main__":
    main()
