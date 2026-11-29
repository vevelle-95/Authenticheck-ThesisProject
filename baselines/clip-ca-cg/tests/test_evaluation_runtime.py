"""Baseline evaluation provenance must work independently of AuthentiCheck Stage 2."""

import hashlib
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from runtime import component_identity, file_hash


class EvaluationRuntimeTests(unittest.TestCase):
    def test_evaluator_imports_without_stage2(self):
        with patch.dict('sys.modules', {'stage2': None, 'stage2.evaluate_models': None}):
            evaluator = importlib.import_module('evaluate')
            self.assertIs(evaluator.component_identity, component_identity)
            self.assertIs(evaluator.file_hash, file_hash)

    def test_identity_hashes_files_and_excludes_training_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / 'best.pt'
            artifact.write_bytes(b'model weights')
            expected = hashlib.sha256(b'model weights').hexdigest()
            (root / 'checkpoint-1').mkdir()
            (root / 'checkpoint-1/optimizer.pt').write_bytes(b'optimizer')
            (root / '.temporary').write_bytes(b'incomplete')
            self.assertEqual(file_hash(artifact), expected)
            self.assertEqual(component_identity(artifact), {'best.pt': expected})
            self.assertEqual(component_identity(root), {'best.pt': expected})
            with self.assertRaises(ValueError):
                component_identity(root / 'missing')


if __name__ == '__main__':
    unittest.main()
