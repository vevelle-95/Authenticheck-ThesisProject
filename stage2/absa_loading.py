"""Load either supported ABSA architecture from its saved artifact metadata."""
import json
from pathlib import Path

from model_contract import ASPECTS, POLARITIES, TAXONOMY_VERSION, SENSORY_POLICY, SENTIMENT_TARGET_POLICY
from stage2.absa_model import ABSAHeadModel, MODEL_VERSION as ORIGINAL_VERSION
from stage2.roberta_bigru_absa import RobertaBiGRUABSA, MODEL_VERSION as BIGRU_VERSION


def validate_absa_config(config):
    if config.get('model_version') not in (ORIGINAL_VERSION, BIGRU_VERSION):
        raise ValueError('Unsupported ABSA architecture version')
    if (config.get('taxonomy_version') != TAXONOMY_VERSION or config.get('aspects') != list(ASPECTS)
            or config.get('polarities') != list(POLARITIES)):
        raise ValueError('ABSA taxonomy or polarity order mismatch')
    if config.get('sensory_domain_policy') != SENSORY_POLICY:
        raise ValueError('ABSA sensory policy mismatch')
    if config.get('sentiment_target_policy') != SENTIMENT_TARGET_POLICY:
        raise ValueError('ABSA sentiment target policy mismatch')


def load_absa_model(model_dir):
    config = json.loads((Path(model_dir)/'absa_config.json').read_text(encoding='utf-8'))
    validate_absa_config(config)
    model_class = RobertaBiGRUABSA if config['model_version'] == BIGRU_VERSION else ABSAHeadModel
    return model_class.from_pretrained(model_dir)
