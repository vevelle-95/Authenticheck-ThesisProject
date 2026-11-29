"""Ten-aspect detection and single-polarity metrics shared with AuthentiCheck."""

import numpy as np
import torch

from datasets.authenticheck_data import ASPECTS, SENTIMENTS
from model_metrics import multilabel_metrics, classification_metrics, absa_evaluation_report
from training.engine import move_inputs


@torch.no_grad()
def collect_predictions(model, dataloader, device, *, mask_image_inputs=False):
    """Collect model outputs, optionally removing every visual input at inference.

    ``mask_image_inputs`` is deliberately an inference ablation, not a
    replacement for training a text-only model.  It removes both sources of
    visual information used by this model: ResNet photo regions and the cached
    CLIP image vector.  The text tokens, checkpoint, thresholds, and review
    order remain unchanged.
    """
    model.eval()
    detection, sentiments, gold_aspects, gold_sentiments = [], [], [], []
    for batch in dataloader:
        inputs = move_inputs(batch, device)
        if mask_image_inputs:
            inputs["images"] = torch.zeros_like(inputs["images"])
            inputs["image_mask"] = torch.zeros_like(inputs["image_mask"], dtype=torch.bool)
            inputs["clip_image"] = torch.zeros_like(inputs["clip_image"])
        outputs = model(**inputs)
        detection.append(torch.sigmoid(outputs["aspect_logits"]).float().cpu().numpy())
        sentiments.append(torch.softmax(outputs["sentiment_logits"], dim=-1).float().cpu().numpy())
        if "aspect_targets" in batch:
            gold_aspects.append(batch["aspect_targets"].numpy())
            gold_sentiments.append(batch["sentiment_targets"].numpy())
    if not detection:
        raise ValueError("Evaluation/prediction partition is empty")
    return {
        "aspect_probabilities": np.concatenate(detection),
        "sentiment_probabilities": np.concatenate(sentiments),
        "aspect_targets": np.concatenate(gold_aspects) if gold_aspects else None,
        "sentiment_targets": np.concatenate(gold_sentiments) if gold_sentiments else None,
    }


def compute_metrics(outputs, threshold):
    gold = outputs["aspect_targets"]
    detection = multilabel_metrics(gold, outputs["aspect_probabilities"] >= threshold, ASPECTS)
    detection["per_category"] = detection["per_label"]
    active = gold.astype(bool)
    polarity = classification_metrics(outputs["sentiment_targets"][active],
        outputs["sentiment_probabilities"][active].argmax(-1), range(len(SENTIMENTS)))
    return {
        "aspects": list(ASPECTS), "sentiments": list(SENTIMENTS), "threshold": float(threshold),
        "category_detection": detection,
        "gold_category_sentiment": polarity,
    }


def select_threshold(outputs):
    candidates = [(compute_metrics(outputs, value), float(value)) for value in np.linspace(0.1, 0.9, 17)]
    metrics, threshold = max(candidates, key=lambda pair: (
        pair[0]["category_detection"]["macro_f1"], -abs(pair[1] - 0.5),
    ))
    return threshold, metrics


def evaluation_report(frame, outputs, checkpoint):
    records = []
    predicted = outputs["sentiment_probabilities"].argmax(-1)
    for index, row in enumerate(frame.to_dict("records")):
        gold = outputs["sentiment_targets"][index]
        detected = outputs["aspect_probabilities"][index] >= checkpoint["threshold"]
        active = outputs["aspect_targets"][index].astype(bool)
        def pairs(values, selected):
            return [{"category": category, "sentiment": SENTIMENTS[int(values[aspect])]}
                    for aspect, category in enumerate(ASPECTS) if selected[aspect]]
        records.append({"review_id": row["review_id"], "product_id": row["product_id"],
                        "image_urls": row.get("image_urls", []),
                        "review_text": row["review_text"], "gold_pairs": pairs(gold, active),
                        "predicted_categories": [category for aspect, category in enumerate(ASPECTS) if detected[aspect]],
                        "predicted_pairs": pairs(predicted[index], detected),
                        "gold_category_predictions": pairs(predicted[index], active)})
    return absa_evaluation_report(records, aspect_threshold=checkpoint["threshold"])
