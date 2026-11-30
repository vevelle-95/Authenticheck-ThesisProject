"""RoBERTa token features, bidirectional GRU, and the existing two ABSA heads."""
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoConfig, AutoModel

from model_contract import ASPECTS, POLARITIES, SENSORY_POLICY, SENTIMENT_TARGET_POLICY, TAXONOMY_VERSION
from stage2.absa_model import ABSAHeadModel, ABSA_MAX_LENGTH

BASE_ENCODER = 'roberta-base'
MODEL_VERSION = 'fixed-category-roberta-bigru-v1'


class RobertaBiGRUABSA(ABSAHeadModel):
    def __init__(self, encoder_name_or_dir=BASE_ENCODER, dropout=0.1, *, encoder=None,
                 threshold=0.5, max_length=ABSA_MAX_LENGTH, aspect_thresholds=None):
        super().__init__(encoder_name_or_dir, dropout, encoder=encoder, threshold=threshold,
                         max_length=max_length, aspect_thresholds=aspect_thresholds)
        self.gru = nn.GRU(self.encoder.config.hidden_size, 128, bidirectional=True, batch_first=True)
        self.aspect_head = nn.Linear(256, len(ASPECTS))
        self.sentiment_head = nn.Linear(256, len(POLARITIES))

    def _pooled(self, input_ids, attention_mask):
        sequence = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        packed = pack_padded_sequence(sequence, attention_mask.sum(1).clamp_min(1).cpu(),
                                      batch_first=True, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=input_ids.shape[1])
        weights = attention_mask.unsqueeze(-1).to(encoded.dtype)
        return self.dropout((encoded * weights).sum(1) / weights.sum(1).clamp_min(1))

    def save_pretrained(self, save_dir, tokenizer):
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(save_dir/'encoder')
        tokenizer.save_pretrained(save_dir/'tokenizer')
        temporary = save_dir/'model.pt.tmp'
        torch.save(self.state_dict(), temporary)
        temporary.replace(save_dir/'model.pt')
        config = dict(model_version=MODEL_VERSION, architecture='roberta_bigru',
                      taxonomy_version=TAXONOMY_VERSION, sensory_domain_policy=SENSORY_POLICY,
                      sentiment_target_policy=SENTIMENT_TARGET_POLICY, aspects=list(ASPECTS),
                      polarities=list(POLARITIES), encoder=self.encoder_name,
                      hidden_size=self.encoder.config.hidden_size, gru_hidden_size=128,
                      representation_size=256, dropout=self.dropout_rate, threshold=self.threshold,
                      aspect_thresholds=self.aspect_thresholds, max_length=self.max_length)
        temporary = save_dir/'absa_config.json.tmp'
        temporary.write_text(json.dumps(config, indent=2), encoding='utf-8')
        temporary.replace(save_dir/'absa_config.json')

    @classmethod
    def from_pretrained(cls, model_dir):
        from stage2.absa_loading import validate_absa_config
        model_dir = Path(model_dir)
        saved = json.loads((model_dir/'absa_config.json').read_text(encoding='utf-8'))
        validate_absa_config(saved)
        if (saved['model_version'] != MODEL_VERSION or saved.get('architecture') != 'roberta_bigru'
                or saved.get('gru_hidden_size') != 128 or saved.get('representation_size') != 256):
            raise ValueError('Expected a RoBERTa + BiGRU ABSA checkpoint with 256-dimensional representations')
        config = AutoConfig.from_pretrained(model_dir/'encoder', local_files_only=True)
        model = cls(saved['encoder'], saved['dropout'], encoder=AutoModel.from_config(config),
                    threshold=saved['threshold'], max_length=saved['max_length'],
                    aspect_thresholds=saved.get('aspect_thresholds', {}))
        model.load_state_dict(torch.load(model_dir/'model.pt', map_location='cpu', weights_only=True))
        model.tokenizer_dir = model_dir/'tokenizer'
        return model
