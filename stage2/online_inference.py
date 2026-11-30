"""Our multimodal review gate followed by fixed-category ABSA and aggregation."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from transformers import AutoTokenizer

from stage2 import absa_model
from stage2.absa_loading import load_absa_model, validate_absa_config
from stage1.features import FeatureExtractor
from model_contract import ASPECTS, CLASS_NAMES, FEATURE_COLUMNS, INPUT_VERSION, POLARITIES, SENSORY_POLICY, SENTIMENT_TARGET_POLICY, TAXONOMY_VERSION, category_polarities, parse_image_urls, quality_input_text, quality_input_parts, normalize_rating, review_text_is_blank, BLANK_REVIEW_POLICY
from model_device import get_device

DEFAULT_XGB_PATH = absa_model.MODELS_DIR / "xgboost_meta_classifier.json"
DEFAULT_OUTPUT_PATH = absa_model.DATA_DIR / "online_inference_results.json"
API_CLASS_NAMES = list(CLASS_NAMES)


class OnlineInference:
    def __init__(self, roberta_model, xgb_path, absa_dir, threshold=None, *, development_mode=False, batch_size=None):
        self.roberta_model = Path(roberta_model)
        self.xgb_path = Path(xgb_path)
        self.absa_dir = Path(absa_dir)
        self.threshold = threshold
        self.development_mode = development_mode
        self.batch_size = int(os.getenv("AUTHENTICHECK_INFERENCE_BATCH_SIZE", "4")) if batch_size is None else batch_size
        if not 1 <= self.batch_size <= 32:
            raise ValueError("Inference batch size must be from 1 to 32")
        self.device = get_device()
        self.extractor = FeatureExtractor(self.roberta_model)
        if development_mode:
            self.extractor.image_loader = lambda _url: None
        self._xgb = self._absa = self._absa_tokenizer = None

    def check_artifacts(self):
        required = [
            self.roberta_model / "config.json",
            self.xgb_path, self.xgb_path.with_suffix(".metadata.json"),
            self.absa_dir / "absa_config.json", self.absa_dir / "model.pt",
            self.absa_dir / "encoder" / "config.json", self.absa_dir / "tokenizer" / "tokenizer_config.json",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if not any((self.roberta_model / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            missing.append(str(self.roberta_model / "model.safetensors"))
        if missing:
            raise FileNotFoundError("Train an input-compatible bundle first. Missing artifacts: " + ", ".join(missing))
        text = json.loads((self.roberta_model / "config.json").read_text(encoding="utf-8"))
        meta = json.loads(self.xgb_path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
        absa = json.loads((self.absa_dir / "absa_config.json").read_text(encoding="utf-8"))
        if text.get("input_contract_version") != INPUT_VERSION or meta.get("input_version") != INPUT_VERSION:
            raise ValueError("Stage 1 input contract mismatch; regenerate OOF/features and retrain RoBERTa/XGBoost with review-preserving token budgets")
        if meta.get("feature_columns") != list(FEATURE_COLUMNS) or meta.get("class_order") != list(CLASS_NAMES):
            raise ValueError("XGBoost feature/class order mismatch")
        if text.get('quality_weighting', 'uniform') != meta.get('quality_weighting', 'uniform'):
            raise ValueError('RoBERTa and XGBoost weighting policies disagree; use a matched trained bundle')
        validate_absa_config(absa)

    def preload(self):
        self.check_artifacts()
        self.extractor.load_text()
        if not self.development_mode:
            self.extractor.load_clip()
        self._load_xgb()
        self._load_absa()

    def _load_xgb(self):
        if self._xgb is None:
            from xgboost import XGBClassifier
            self._xgb = XGBClassifier()
            self._xgb.load_model(self.xgb_path)
        return self._xgb

    def _load_absa(self):
        if self._absa is None:
            self._absa = load_absa_model(self.absa_dir).to(self.device).eval()
            self._absa_tokenizer = AutoTokenizer.from_pretrained(self._absa.tokenizer_dir, local_files_only=True)
        return self._absa, self._absa_tokenizer

    def extract_features(self, text, image_urls, star_rating):
        features, best, scores = self.extractor.extract(text, image_urls, star_rating)
        return features, features[:4], features[4], features[5], best

    def classify(self, features):
        frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        probabilities = self._load_xgb().predict_proba(frame)[0].tolist()
        return max(range(4), key=probabilities.__getitem__), probabilities

    def quality_batch(self, inputs):
        blank = [not quality_input_parts(text)[0].strip() for text, _, _ in inputs]
        if any(blank):
            active = iter(self.quality_batch([item for item, empty in zip(inputs, blank) if not empty])) if not all(blank) else iter(())
            return [([0.0, 0.0, 1.0, 0.0, 0.0, normalize_rating(item[2])], None, 2, [0.0, 0.0, 1.0, 0.0])
                    if empty else next(active) for item, empty in zip(inputs, blank)]
        if self.batch_size == 1:
            rows = []
            for item in inputs:
                features, _, _, _, best = self.extract_features(*item)
                verdict, probabilities = self.classify(features)
                rows.append((features, best, verdict, probabilities))
            return rows

        extracted = self.extractor.extract_batch(inputs)
        probabilities = self._load_xgb().predict_proba(
            pd.DataFrame([features for features, _, _ in extracted], columns=FEATURE_COLUMNS)
        ).tolist()
        return [(features, best, max(range(4), key=values.__getitem__), values)
                for (features, best, _), values in zip(extracted, probabilities, strict=True)]

    def aspect_sentiment(self, text, product_category=""):
        model, tokenizer = self._load_absa()
        return model.predict([text], tokenizer, threshold=self.threshold)[0]

    def run(self, df):
        self.check_artifacts()

        text_col = "review_text" if "review_text" in df else "text"
        if text_col not in df:
            raise ValueError("review_text or text is required")

        results, verdicts = [], []
        source = df.to_dict("records")
        for start in range(0, len(source), self.batch_size):
            rows = source[start:start + self.batch_size]
            inputs = [(quality_input_text(row),
                       row.get("review_image_urls", row.get("image_urls", row.get("image_url"))),
                       row.get("star_rating")) for row in rows]
            quality = self.quality_batch(inputs)
            accepted = [row[text_col] for row, (_, _, verdict, _) in zip(rows, quality, strict=True) if verdict == 0]
            if accepted:
                if self.batch_size == 1:
                    predictions = [self.aspect_sentiment(accepted[0])]
                else:
                    model, tokenizer = self._load_absa()
                    predictions = model.predict(accepted, tokenizer, threshold=self.threshold, batch_size=self.batch_size)
                if len(predictions) != len(accepted):
                    raise ValueError("ABSA results do not cover the Authentic subset")
                aspects = iter(predictions)
            else:
                aspects = iter(())
            for row, (features, best, verdict, probabilities) in zip(rows, quality, strict=True):
                review_text = row[text_col]
                p_text, similarity, rating = features[:4], features[4], features[5]
                entry = {
                    "id": str(row.get("review_id", row.get("id", ""))),
                    "product_id": str(row.get("product_id", "")),
                    "text": review_text, "starRating": float(row["star_rating"]), "label": CLASS_NAMES[verdict],
                    "confidence": round(max(probabilities), 4),
                    "probabilities": dict(zip(CLASS_NAMES, (round(value, 4) for value in probabilities))),
                    "features": {"p_text": dict(zip(CLASS_NAMES, p_text)), "s_clip": similarity, "r_star": rating},
                    "signals": ["Compact development encoder product-context evidence" if self.development_mode else "RoBERTa product-context and buyer-review evidence",
                                "Buyer images omitted in development mode; CLIP score is 0" if self.development_mode else
                                "M-CLIP matched buyer-image similarity" if best else "No usable buyer image; CLIP score is 0",
                                "Normalized star rating"],
                    "bestImageUrl": best,
                }
                if review_text_is_blank(review_text):
                    entry.update(decisionSource=BLANK_REVIEW_POLICY, confidence=None,
                                 signals=["Blank buyer review text: automatically classified as LIV"],
                                 aspectSentiment=[])
                if verdict == 0:
                    entry["aspectSentiment"] = next(aspects)

                results.append(entry)
                verdicts.append(CLASS_NAMES[verdict])

        return {**build_summary(df, verdicts, results), "reviews": results}


def valid_aspects(review):
    return ((category, POLARITIES[polarity].lower())
            for category, polarity in category_polarities(review.get("aspectSentiment", [])).items())


def aggregate_products(results, authentic_only=True):
    groups = {}
    for review in results:
        product = str(review.get("product_id", ""))
        group = groups.setdefault(product, {"product_id": product, "values": [], "reviewCount": 0})
        group["reviewCount"] += 1
        if authentic_only and review.get("label") != "authentic":
            continue
        group["values"].extend({"negative": -1, "neutral": 0, "positive": 1}[polarity]
                               for _, polarity in valid_aspects(review))
    return [{
        "product_id": product, "reviewCount": group["reviewCount"], "aspectCount": len(group["values"]),
        "aggregateSentiment": sum(group["values"]) / len(group["values"]) if group["values"] else None,
    } for product, group in groups.items()]


def aggregate_aspects(results):
    groups = {}
    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for review in results:
        if review.get("label") != "authentic":
            continue
        for category, polarity in valid_aspects(review):
            counts[polarity] += 1
            bucket = groups.setdefault(category, {"name": category, "mentions": 0, "positive": 0})
            bucket["mentions"] += 1
            bucket["positive"] += int(polarity == "positive")
    return [{
        "name": category, "mentions": groups[category]["mentions"],
        "positivePercent": round(100 * groups[category]["positive"] / groups[category]["mentions"], 2),
    } for category in ASPECTS if category in groups], counts


def build_summary(df, verdicts, results=None):
    results = results or []
    counts = {name: verdicts.count(name) for name in CLASS_NAMES}
    authentic_ratings = [row["starRating"] for row in results if row.get("label") == "authentic"]
    aspects, sentiments = aggregate_aspects(results)
    product_summaries = aggregate_products(results)
    aspect_count = sum(row["aspectCount"] for row in product_summaries)
    overall = (sum(row["aggregateSentiment"] * row["aspectCount"] for row in product_summaries
                   if row["aggregateSentiment"] is not None) / aspect_count) if aspect_count else None

    return {
        "reviewCount": len(df), 
        "authenticShare": 100 * counts["authentic"] / len(df) if len(df) else 0,
        "verifiedRating": sum(authentic_ratings) / len(authentic_ratings) if authentic_ratings else None,
        "counts": counts, 
        "sentimentCounts": sentiments, 
        "aspects": aspects,
        "aggregateSentiment": overall, 
        "perProduct": product_summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--roberta-model", default=str(absa_model.STAGE1_MODEL_DIR))
    parser.add_argument("--xgb-path", default=str(DEFAULT_XGB_PATH))
    parser.add_argument("--absa-dir", default=str(absa_model.DEFAULT_ABSA_MODEL_DIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, help="Inference batch size, from 1 to 32")
    args = parser.parse_args()
    pipe = OnlineInference(args.roberta_model, args.xgb_path, args.absa_dir, args.threshold, batch_size=args.batch_size)
    output = pipe.run(pd.read_csv(args.data, keep_default_na=False))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
