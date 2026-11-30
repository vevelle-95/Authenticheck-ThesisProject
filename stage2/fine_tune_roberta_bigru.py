"""Fine-tune RoBERTa + BiGRU on Authentic reviews; select using validation only."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, set_seed

from model_contract import DEFAULT_DATA_PATH, SEED, category_polarities
from model_data import load_experiment, original_reviews, fingerprint, split_assignment_fingerprint
from model_device import get_device
from training_augmentation import augmentation_summary
from stage2.fine_tune_absa import build_targets, batch_forward, evaluate_loader
from stage2.roberta_bigru_absa import RobertaBiGRUABSA, BASE_ENCODER, MODEL_VERSION


def train_absa(assigned, output, *, encoder=BASE_ENCODER, epochs=10, batch_size=2,
               max_length=128, seed=SEED, learning_rate=2e-5, accumulation_steps=4, low_memory=False):
    if min(epochs, batch_size, max_length, accumulation_steps) < 1 or learning_rate <= 0:
        raise ValueError('Epochs, sizes, accumulation steps, and learning rate must be positive')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use a fresh ABSA output directory: {output}')
    originals = original_reviews(assigned)
    training = originals[originals.partition.eq('train') & originals.label.eq(0)]
    validation = assigned[assigned.partition.eq('validation') & assigned.label.eq(0)]
    polarities = {p for annotations in training.annotations for p in category_polarities(annotations).values()}
    if polarities != {0, 1, 2}:
        raise ValueError('ABSA training needs Authentic examples for Negative, Neutral, and Positive')
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    train_loader = DataLoader(build_targets(training, tokenizer, max_length), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(build_targets(validation, tokenizer, max_length), batch_size=batch_size)
    device = get_device()
    model = RobertaBiGRUABSA(encoder, max_length=max_length).to(device)
    fp16 = device.type == 'cuda'
    if low_memory:
        from transformers import Adafactor
        model.encoder.config.use_cache = False
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        optimizer = Adafactor(model.parameters(), lr=learning_rate, relative_step=False,
                              scale_parameter=False, warmup_init=False)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.01)
    scaler = torch.amp.GradScaler('cuda', enabled=fp16)
    metadata = dict(model_version=MODEL_VERSION, architecture='roberta_bigru', seed=seed,
        dataset_sha256=fingerprint(assigned), original_cohort_sha256=fingerprint(originals),
        split_assignment_sha256=split_assignment_fingerprint(assigned),
        fit_review_ids=training.review_id.tolist(), validation_review_ids=validation.review_id.tolist(),
        augmentation_usage=augmentation_summary(training), epochs=epochs, batch_size=batch_size,
        gradient_accumulation_steps=accumulation_steps, learning_rate=learning_rate,
        max_length=max_length, encoder=str(encoder), dropout=.1, weight_decay=.01,
        device=str(device), torch_version=torch.__version__, fp16=fp16, low_memory_training=low_memory,
        optimizer='adafactor' if low_memory else 'adamw',
        selection_metric='validation_mean_detection_and_gold_category_sentiment_macro_f1',
        aggregation_unit='one_review_category', history=[])
    best = -1.
    for epoch in range(1, epochs+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for step, batch in enumerate(train_loader, 1):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits, sentiments, targets, polarities, eligible = batch_forward(model, batch, device)
                loss = model.compute_loss(logits, sentiments, targets, polarities, eligible)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite ABSA training loss')
            group_start = ((step-1)//accumulation_steps)*accumulation_steps
            group_size = min(accumulation_steps, len(train_loader)-group_start)
            scaler.scale(loss/group_size).backward()
            if step % accumulation_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            if step == 1 or step % 40 == 0 or step == len(train_loader):
                print(f'BiGRU ABSA epoch {epoch}/{epochs}: batch {step}/{len(train_loader)}', flush=True)
        metrics = evaluate_loader(model, val_loader, device, tune=True, fp16=fp16,
                                   product_ids=validation.product_id.tolist())
        score = (metrics['detection']['macro_f1']+metrics['sentiment']['macro_f1'])/2
        metadata['history'].append(dict(epoch=epoch, loss=float(np.mean(losses)),
                                        clip_selection_score=score, **metrics))
        if score > best:
            best = score
            model.threshold = metrics['threshold']
            model.aspect_thresholds = metrics['aspect_thresholds']
            model.save_pretrained(output, tokenizer)
            metadata.update(best_epoch=epoch, validation_metrics=metrics)
        temporary = output/'training_metadata.json.tmp'
        temporary.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        temporary.replace(output/'training_metadata.json')
        print(json.dumps(dict(epoch=epoch, selection_score=score,
                              detection_macro_f1=metrics['detection']['macro_f1'],
                              sentiment_macro_f1=metrics['sentiment']['macro_f1'],
                              joint_macro_f1=metrics['aspect_sentiment_pairs']['macro_f1'])), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=str(DEFAULT_DATA_PATH))
    parser.add_argument('--splits', required=True)
    parser.add_argument('--augmentations')
    parser.add_argument('--allow-unreviewed-augmentations', action='store_true')
    parser.add_argument('--encoder', default=BASE_ENCODER)
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--low-memory', action='store_true')
    parser.add_argument('--gpu-memory-gb', type=float)
    args = parser.parse_args()
    from gpu_memory import configure_gpu_memory
    configure_gpu_memory(args.gpu_memory_gb)
    assigned = load_experiment(args.data, args.splits, args.augmentations, require_annotations=True,
                              allow_unreviewed=args.allow_unreviewed_augmentations)
    train_absa(assigned, args.output, encoder=args.encoder, epochs=args.epochs,
               batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
               learning_rate=args.learning_rate, accumulation_steps=args.gradient_accumulation_steps,
               low_memory=args.low_memory)


if __name__ == '__main__':
    main()
