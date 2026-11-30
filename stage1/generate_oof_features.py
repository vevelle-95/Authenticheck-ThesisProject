"""Cross-fit RoBERTa on five training folds, never on validation/test products."""

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
from stage1.train_roberta import fit_roberta, predict_probabilities, QUALITY_WEIGHTING_POLICIES
from model_contract import (
    BASE_MODEL, BATCH_SIZE, DEFAULT_BUNDLE, DEFAULT_DATA_PATH, DEFAULT_OOF_PATH,
    EPOCHS, FEATURE_COLUMNS, INPUT_VERSION, MAX_LENGTH, SEED, ROBERTA_TARGET_COLUMN,
)
from model_data import fingerprint, load_experiment, original_reviews, split_assignment_fingerprint
from model_device import empty_device_cache


def generate_oof(assigned, output, fold_dir, *, base_model=BASE_MODEL,
                 epochs=EPOCHS, batch_size=BATCH_SIZE, max_length=MAX_LENGTH,
                 fit=fit_roberta, predict=predict_probabilities, low_memory=False, quality_weighting='uniform', seed=SEED):
    if quality_weighting not in QUALITY_WEIGHTING_POLICIES:
        raise ValueError('Unknown quality weighting policy')
    training = assigned[assigned.partition.eq("train")].copy()
    prediction_cohort = original_reviews(training)
    if set(training.fold) != set(range(5)):
        raise ValueError("Five saved training folds are required")
    for fold in range(5):
        if set(training.loc[training.fold.ne(fold), "text_target"]) != {0, 1, 2, 3}:
            raise ValueError(f"OOF fold {fold} fitting requires all four text_label classes")
    rows, provenance = [], []
    for fold in range(5):
        fitting = training[training.fold.ne(fold)]
        held = prediction_cohort[prediction_cohort.fold.eq(fold)]
        if set(fitting.product_id) & set(held.product_id):
            raise ValueError("Product overlap inside an OOF fold")
        print(f"OOF fold {fold + 1}/5: fitting {len(fitting)}, predicting {len(held)}", flush=True)
        model, tokenizer = fit(
            fitting, None, Path(fold_dir) / f"fold_{fold}", base_model=base_model,
            epochs=epochs, batch_size=batch_size, max_length=max_length, seed=seed,
            **({"low_memory": True} if low_memory else {}),
            **({'quality_weighting': quality_weighting} if quality_weighting != 'uniform' else {}),
        )
        gc.collect()
        values = predict(model, tokenizer, held, batch_size=batch_size) if low_memory else predict(model, tokenizer, held)
        if np.asarray(values).shape != (len(held), 4):
            raise ValueError("OOF predictor returned an unexpected shape")
        for record, probabilities in zip(held.to_dict("records"), values):
            rows.append({
                "review_id": record["review_id"], "product_id": record["product_id"], "fold": fold,
                "probability_source": f"oof_fold_{fold}",
                **dict(zip(FEATURE_COLUMNS[:4], map(float, probabilities))),
            })
        provenance.append({
            "fold": fold, "fit_review_ids": fitting.review_id.tolist(),
            "predicted_review_ids": held.review_id.tolist(),
            "fit_product_ids": sorted(set(fitting.product_id)),
            "predicted_product_ids": sorted(set(held.product_id)),
        })
        del model, tokenizer
        gc.collect()
        empty_device_cache()
    frame = pd.DataFrame(rows)
    if frame.review_id.duplicated().any() or set(frame.review_id) != set(prediction_cohort.review_id):
        raise ValueError("Every original training review must receive exactly one OOF prediction")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    output.with_suffix(".metadata.json").write_text(json.dumps({
        "input_version": INPUT_VERSION, "dataset_sha256": fingerprint(assigned),
        "target_column": ROBERTA_TARGET_COLUMN, "seed": seed,
        "prediction_cohort_sha256": fingerprint(prediction_cohort),
        "split_assignment_sha256": split_assignment_fingerprint(assigned),
        "quality_weighting": quality_weighting,
        "folds": provenance,
    }, indent=2), encoding="utf-8")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--splits", required=True, help="Explicit experiment split manifest")
    parser.add_argument("--augmentations", help="Approved training-only augmentation CSV; use the same file throughout the experiment")
    parser.add_argument("--allow-unreviewed-augmentations", action="store_true", help="Experimental run: include pending drafts without marking them approved")
    parser.add_argument("--output", default=str(DEFAULT_OOF_PATH))
    parser.add_argument("--fold-dir", default=str(DEFAULT_BUNDLE / "oof"))
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--low-memory", action="store_true")
    parser.add_argument("--gpu-memory-gb", type=float)
    parser.add_argument('--quality-weighting', choices=QUALITY_WEIGHTING_POLICIES, default='uniform')
    args = parser.parse_args()
    from gpu_memory import configure_gpu_memory
    configure_gpu_memory(args.gpu_memory_gb)
    assigned = load_experiment(args.data, args.splits, args.augmentations,
                               allow_unreviewed=args.allow_unreviewed_augmentations)
    generate_oof(assigned, args.output, args.fold_dir, base_model=args.base_model,
                 epochs=args.epochs, batch_size=args.batch_size, max_length=args.max_length, low_memory=args.low_memory,
                 quality_weighting=args.quality_weighting, seed=args.seed)


if __name__ == "__main__":
    main()
