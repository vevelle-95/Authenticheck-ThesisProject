"""Final held-out evaluation of our models and our filtering ablation only."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from model_contract import ABSA_EVALUATION_PROTOCOL, EVALUATION_REPORT_VERSION, ASPECTS, CLASS_NAMES, DEFAULT_BUNDLE, INPUT_VERSION, POLARITIES, ROBERTA_TARGET_COLUMN, SENSORY_POLICY, SENTIMENT_TARGET_POLICY, quality_input_text, sentiment_index
from model_data import fingerprint, load_experiment, original_reviews, split_assignment_fingerprint
from training_augmentation import augmentation_summary
from model_metrics import classification_metrics, absa_evaluation_report, aspect_filtering_ablation
from stage1.features import add_research_media_arguments
from stage2.online_inference import OnlineInference, aggregate_products
from model_contract import review_text_is_blank, BLANK_REVIEW_POLICY


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def component_identity(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(
        file for file in path.rglob("*") if file.is_file()
        and not any(part.startswith(("checkpoint-", ".")) for part in file.relative_to(path).parts)
    )
    if not files:
        raise ValueError(f"No model artifacts found under {path}")
    return {str(file.relative_to(path) if path.is_dir() else file.name): file_hash(file) for file in files}


def check_training_provenance(assigned, bundle, absa_dir=None):
    bundle = Path(bundle)
    training = assigned[assigned.partition.eq("train")]
    validation = assigned[assigned.partition.eq("validation")]
    weighting = []
    split_sha = split_assignment_fingerprint(assigned)
    for path, authentic_only in (
        (bundle / "dost_roberta" / "training_metadata.json", False),
        (bundle / "xgboost_meta_classifier.metadata.json", False),
        (Path(absa_dir) / "training_metadata.json" if absa_dir else bundle / "absa_model" / "training_metadata.json", True),
    ):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if not authentic_only:
            weighting.append(metadata.get('quality_weighting', 'uniform'))
        if path.parent.name == "dost_roberta" and (
                metadata.get("input_version") != INPUT_VERSION
                or metadata.get("target_column") != ROBERTA_TARGET_COLUMN):
            raise ValueError(f"{path}: RoBERTa input contract or text_label target does not match")
        fit = training if path == bundle / "dost_roberta" / "training_metadata.json" else original_reviews(training)
        if authentic_only:
            fit = fit[fit.label.eq(0)]
        val = validation[validation.label.eq(0)] if authentic_only else validation
        if set(metadata.get("fit_review_ids", [])) != set(fit.review_id) or set(metadata.get("validation_review_ids", [])) != set(val.review_id):
            raise ValueError(f"{path}: training/validation membership does not match the split manifest")
        if "dataset_sha256" in metadata and metadata["dataset_sha256"] != fingerprint(assigned):
            raise ValueError(f"{path}: dataset fingerprint mismatch")
        if "split_assignment_sha256" in metadata and metadata["split_assignment_sha256"] != split_sha:
            raise ValueError(f"{path}: split assignment fingerprint mismatch")
        if "training_sha256" in metadata and metadata["training_sha256"] != fingerprint(fit):
            raise ValueError(f"{path}: training contents or augmentation lineage changed")
    if len(set(weighting)) != 1:
        raise ValueError('RoBERTa and XGBoost quality weighting policies disagree')


def add_aspect_ablation_from_report(report):
    """Re-score frozen predictions; never reload models, labels, images or splits."""
    if (report.get('partition') != 'test' or report.get('report_version') != EVALUATION_REPORT_VERSION
            or report.get('absa_evaluation', {}).get('protocol') != ABSA_EVALUATION_PROTOCOL):
        raise ValueError('Expected a current single-polarity held-out test report')
    filtered, unfiltered = report['filtered_reviews'], report['unfiltered_reviews']
    if len(unfiltered) != report['review_count']:
        raise ValueError('Saved review count does not match predictions')
    authentic = {row['id']: row for row in unfiltered if row['ground_truth'] == 'authentic'}
    records = report['absa_evaluation']['records']
    if len({row['review_id'] for row in records}) != len(records) or {row['review_id'] for row in records} != set(authentic):
        raise ValueError('Saved gold annotations must cover ground-truth Authentic reviews exactly once')
    annotations = {row['review_id']: row for row in records}
    for review_id, row in authentic.items():
        if annotations[review_id]['product_id'] != row['product_id']:
            raise ValueError('Saved gold product IDs disagree with predictions')
    gold = [{'id': row['id'], 'product_id': row['product_id'], 'label': row['ground_truth'],
             'aspectSentiment': annotations[row['id']]['gold_pairs'] if row['ground_truth'] == 'authentic' else []}
            for row in unfiltered]
    return {**report, 'aspect_filtering_ablation': aspect_filtering_ablation(gold, filtered, unfiltered)}


def evaluate_own_models(test, pipe, stage1_rows=None, *, include_evidence=True):
    pipe.check_artifacts()
    absa, tokenizer = pipe._load_absa()
    aspect_predictions = absa.predict(
        test.review_text.tolist(), tokenizer, batch_size=pipe.batch_size, include_evidence=include_evidence,
    )
    records = test.to_dict("records")
    extracted = []
    if stage1_rows is None:
        for start in range(0, len(records), pipe.batch_size):
            extracted.extend(pipe.quality_batch([
                (quality_input_text(record), record["image_urls"], record["star_rating"])
                for record in records[start:start + pipe.batch_size]
            ]))
    else:
        for record in records:
            saved = stage1_rows[record["review_id"]]
            extracted.append((saved["features"], saved.get("best_image_url"), CLASS_NAMES.index(saved["label"]),
                              [saved["probabilities"][name] for name in CLASS_NAMES]))
    filtered, unfiltered, gold, quality_predictions, text_predictions = [], [], [], [], []
    absa_records = []
    gold_inputs = [(record["review_text"], annotation["category"]) for record in records if record["label"] == 0
                   for annotation in record["annotations"]]
    gold_probabilities = iter(absa.predict_sentiment(
        [text for text, _ in gold_inputs], [category for _, category in gold_inputs], tokenizer,
        batch_size=pipe.batch_size,
    ))
    for record, aspects, (features, best, verdict, probabilities) in zip(records, aspect_predictions, extracted, strict=True):
        text_verdict = int(np.argmax(features[:4]))
        blank_review = review_text_is_blank(record["review_text"])
        if blank_review:
            verdict = text_verdict = 2
            probabilities = [0.0, 0.0, 1.0, 0.0]
            features = [0.0, 0.0, 1.0, 0.0, 0.0, features[5]]
            best = None
            aspects = []
        quality_predictions.append(verdict)
        text_predictions.append(text_verdict)
        common = {
            "id": record["review_id"], "product_id": record["product_id"], "text": record["review_text"],
            "label": CLASS_NAMES[verdict], "ground_truth": CLASS_NAMES[record["label"]],
            "text_label": CLASS_NAMES[record["text_target"]], "roberta_prediction": CLASS_NAMES[text_verdict],
            "probabilities": dict(zip(CLASS_NAMES, probabilities)),
            "roberta_probabilities": dict(zip(CLASS_NAMES, features[:4])), "features": features,
            "best_image_url": best,
        }
        common["quality_decision_source"] = BLANK_REVIEW_POLICY if blank_review else "trained_model"
        unfiltered.append({**common, "aspectSentiment": aspects})
        filtered.append({**common, "aspectSentiment": aspects if verdict == 0 else []})
        gold.append({
            "id": record["review_id"], "product_id": record["product_id"], "label": CLASS_NAMES[record["label"]],
            "aspectSentiment": [
                {"category": annotation["category"], "sentiment": POLARITIES[annotation["sentiment"]],
                 "source_evidence": annotation.get("source_evidence", [])}
                for annotation in record["annotations"]
            ] if record["label"] == 0 else [],
        })
        if record["label"] == 0:
            categories = [annotation["category"] for annotation in record["annotations"]]
            probabilities = [next(gold_probabilities) for _ in categories]
            absa_records.append({
                "review_id": record["review_id"], "product_id": record["product_id"],
                "review_text": record["review_text"],
                "image_urls": record["image_urls"],
                "gold_pairs": [{"category": annotation["category"], "sentiment": POLARITIES[annotation["sentiment"]].lower(),
                                "source_evidence": annotation.get("source_evidence", [])}
                               for annotation in record["annotations"]],
                "predicted_categories": [category for category in ASPECTS if any(item["category"] == category for item in aspects)],
                "predicted_pairs": [{"category": item["category"], "sentiment": item["sentiment"].lower()} for item in aspects],
                "gold_category_predictions": [{"category": category, "sentiment": POLARITIES[sentiment_index(values)].lower(),
                    "probabilities": dict(zip(POLARITIES, values))}
                    for category, values in zip(categories, probabilities)],
            })
    absa_report = absa_evaluation_report(absa_records, aspect_threshold=absa.threshold,
                                          aspect_thresholds=absa.aspect_thresholds)
    absa_products = {row["product_id"]: row for row in absa_report["per_product_metrics"]}
    by_id = {row["id"]: index for index, row in enumerate(filtered)}
    per_product = []
    for product, rows in test.groupby("product_id"):
        indices = [by_id[review_id] for review_id in rows.review_id]
        targets = rows.label.tolist()
        per_product.append({
            "product_id": product,
            "quality_xgboost": classification_metrics(targets, [quality_predictions[index] for index in indices], range(4)),
            "quality_text_only": classification_metrics(targets, [text_predictions[index] for index in indices], range(4)),
            "quality_roberta_text_target": classification_metrics(rows.text_target.tolist(), [text_predictions[index] for index in indices], range(4)),
            "gold_category_sentiment": absa_products.get(product, {}).get("gold_category_sentiment"),
        })
    filtered_scores = {row["product_id"]: row["aggregateSentiment"] for row in aggregate_products(filtered)}
    unfiltered_scores = {row["product_id"]: row["aggregateSentiment"] for row in aggregate_products(unfiltered, authentic_only=False)}
    ground_truth_scores = {row["product_id"]: row["aggregateSentiment"] for row in aggregate_products(gold)}
    errors = []
    for product, truth in ground_truth_scores.items():
        with_filter, without_filter = filtered_scores[product], unfiltered_scores[product]
        defined = truth is not None and with_filter is not None and without_filter is not None
        errors.append({
            "product_id": product, "ground_truth": truth, "filtered": with_filter, "unfiltered": without_filter,
            "filtered_absolute_error": abs(with_filter - truth) if truth is not None and with_filter is not None else None,
            "unfiltered_absolute_error": abs(without_filter - truth) if truth is not None and without_filter is not None else None,
            "paired_eligible": defined,
            "improvement": abs(without_filter - truth) - abs(with_filter - truth) if defined else None,
        })
    return {
        "report_version": EVALUATION_REPORT_VERSION,
        "clause_evidence": "included" if include_evidence else "omitted",
        "partition": "test", "review_count": len(test), "product_count": test.product_id.nunique(),
        "quality_xgboost": classification_metrics(test.label.tolist(), quality_predictions, range(4)),
        "quality_text_only": classification_metrics(test.label.tolist(), text_predictions, range(4)),
        "quality_roberta_text_target": classification_metrics(test.text_target.tolist(), text_predictions, range(4)),
        "quality_metric_targets": {
            "quality_xgboost": "ground_truth",
            "quality_text_only": "ground_truth (RoBERTa-only ablation of final classification)",
            "quality_roberta_text_target": ROBERTA_TARGET_COLUMN,
        },
        "blank_review_policy": {
            "policy": BLANK_REVIEW_POLICY,
            "rule_applied_count": int(test.review_text.str.strip().eq("").sum()),
            "note": "Both quality comparisons include the same deterministic blank-to-LIV rule. Rule outputs are not learned-model probabilities.",
        },
        "quality_nonblank_only": {
            "quality_xgboost": classification_metrics(
                [row['ground_truth'] for row in unfiltered if row['quality_decision_source'] == 'trained_model'],
                [row['label'] for row in unfiltered if row['quality_decision_source'] == 'trained_model'], CLASS_NAMES),
            "quality_text_only": classification_metrics(
                [row['ground_truth'] for row in unfiltered if row['quality_decision_source'] == 'trained_model'],
                [row['roberta_prediction'] for row in unfiltered if row['quality_decision_source'] == 'trained_model'], CLASS_NAMES),
        },
        "gold_category_sentiment": absa_report["metrics"]["gold_category_sentiment"],
        "category_detection": absa_report["metrics"]["category_detection"],
        "aspect_sentiment_pairs": absa_report["metrics"]["aspect_sentiment_pairs"],
        "absa_evaluation": absa_report,
        "per_product_metrics": per_product, "filtering_ablation": errors,
        "aspect_filtering_ablation": aspect_filtering_ablation(gold, filtered, unfiltered),
        "excluded_ablation_products": sum(not row["paired_eligible"] for row in errors),
        "filtered_reviews": filtered, "unfiltered_reviews": unfiltered,
        "product_aggregates": {"ground_truth": aggregate_products(gold),
                               "filtered": aggregate_products(filtered),
                               "unfiltered": aggregate_products(unfiltered, authentic_only=False)},
        "aggregation_unit": "one_review_category",
        "sensory_domain_policy": SENSORY_POLICY,
        "sentiment_target_policy": SENTIMENT_TARGET_POLICY,
        "statistical_tests": "Use scripts/analyze_sops.py with this frozen report and a compatible baseline report for SOP 1.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data")
    source.add_argument("--from-report", help="Add per-aspect errors to saved test predictions without model inference")
    parser.add_argument("--splits", help="Frozen split manifest used by the model")
    parser.add_argument("--augmentations", help="Approved training-only augmentation CSV; use the same file throughout the experiment")
    parser.add_argument("--allow-unreviewed-augmentations", action="store_true", help="Experimental run: include pending drafts without marking them approved")
    parser.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    parser.add_argument("--absa-dir", help="Use a separately calibrated ABSA checkpoint with this Stage 1 bundle")
    parser.add_argument("--reuse-stage1-report", help="Reuse frozen Stage 1 test predictions from a matching report")
    parser.add_argument("--output", default="results/own_model_test.json")
    parser.add_argument("--batch-size", type=int, help="Inference batch size, from 1 to 32")
    parser.add_argument("--omit-evidence", action="store_true", help="Skip clause evidence passes; preserve scores and metrics")
    add_research_media_arguments(parser)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("A final test report already exists at this path; use a new experiment output")
    if args.from_report:
        result = add_aspect_ablation_from_report(json.loads(Path(args.from_report).read_text(encoding='utf-8')))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        print(f"Saved report with per-aspect errors to {output}; existing predictions unchanged")
        return
    if not args.splits:
        parser.error("--splits is required when evaluating a model")
    assigned = load_experiment(args.data, args.splits, args.augmentations, require_annotations=True,
                               allow_unreviewed=args.allow_unreviewed_augmentations)
    check_training_provenance(assigned, args.bundle, args.absa_dir)
    bundle = Path(args.bundle)
    pipe = OnlineInference(bundle / "dost_roberta", bundle / "xgboost_meta_classifier.json",
                           args.absa_dir or bundle / "absa_model", batch_size=args.batch_size)
    pipe.extractor.configure_research_media(args)
    stage1_identity = {
        "roberta": component_identity(pipe.roberta_model),
        "xgboost": component_identity(pipe.xgb_path),
        "xgboost_metadata": component_identity(Path(pipe.xgb_path).with_suffix(".metadata.json")),
        "input_policy": INPUT_VERSION, "split_sha256": file_hash(args.splits),
        "media": pipe.extractor.media_provenance(),
    }
    training_media = json.loads(pipe.xgb_path.with_suffix(".metadata.json").read_bytes()).get("training_media")
    if training_media and training_media.get("mode") == "frozen" and training_media != stage1_identity["media"]:
        raise ValueError("Evaluation requires the same frozen media and encoder preprocessing used for training")
    absa_identity = component_identity(pipe.absa_dir)
    test = assigned[assigned.partition.eq("test")]
    stage1_rows = None
    if args.reuse_stage1_report:
        source = json.loads(Path(args.reuse_stage1_report).read_text(encoding="utf-8"))
        if (stage1_identity["media"]["mode"] != "frozen"
                or source.get("report_version") != EVALUATION_REPORT_VERSION
                or source.get("stage1_identity") != stage1_identity):
            raise ValueError("Frozen Stage 1 reuse requires matching model files, split, input and frozen media")
        if source.get("partition") != "test" or source.get("dataset_sha256") != fingerprint(assigned):
            raise ValueError("Frozen Stage 1 report must describe this test dataset and split")
        rows = source.get("unfiltered_reviews", [])
        stage1_rows = {row["id"]: row for row in rows}
        if len(rows) != len(stage1_rows) or set(stage1_rows) != set(test.review_id):
            raise ValueError("Frozen Stage 1 report must cover each current test review exactly once")
        for record in test.to_dict("records"):
            saved = stage1_rows[record["review_id"]]
            if (saved["product_id"] != record["product_id"] or saved["text"] != record["review_text"]
                    or saved["ground_truth"] != CLASS_NAMES[record["label"]]
                    or saved["text_label"] != CLASS_NAMES[record["text_target"]]
                    or len(saved["features"]) != 6):
                raise ValueError(f"Frozen Stage 1 row differs from the current dataset: {record['review_id']}")
    result = evaluate_own_models(test, pipe, stage1_rows, include_evidence=not args.omit_evidence)
    if args.reuse_stage1_report:
        result["stage1_reused_from"] = str(Path(args.reuse_stage1_report).resolve())
    result["absa_evaluation"]["split_assignment_sha256"] = split_assignment_fingerprint(assigned)
    result["absa_evaluation"]["media_manifest_sha256"] = stage1_identity["media"]["manifest_sha256"]
    result["stage1_identity"] = stage1_identity
    result["absa_identity"] = absa_identity
    result["source_file_sha256"] = file_hash(args.data)
    result["augmentation_usage"] = augmentation_summary(assigned)
    result["dataset_sha256"] = fingerprint(assigned)
    for partition in ("train", "validation"):
        originals = original_reviews(assigned)
        cohort = originals[originals.partition.eq(partition) & originals.label.eq(0)]
        result["absa_evaluation"][f"{partition}_review_ids"] = sorted(cohort.review_id.tolist())
        result["absa_evaluation"][f"{partition}_sha256"] = fingerprint(cohort)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved held-out results to {output}")


if __name__ == "__main__":
    main()
