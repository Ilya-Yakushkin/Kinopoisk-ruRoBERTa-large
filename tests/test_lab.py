"""Проверки данных, стратегий и артефактов без дообучения модели."""

import unittest

import numpy as np
import pandas as pd
import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from scripts.model_info import STRATEGIES
from src.experiment import METRICS, MODELS, NAMES, Reviews, read_json, scores
from src.model import configure_training


class Strategies(unittest.TestCase):
    def test_freezing_and_switching(self):
        config = RobertaConfig(vocab_size=25, hidden_size=16, num_hidden_layers=8,
                               num_attention_heads=2, intermediate_size=32, num_labels=3)
        model = RobertaForSequenceClassification(config)
        inputs = torch.tensor([[1, 3, 5, 2]])
        for n in (None, 0, 2, 4, 8, 0):
            configure_training(model, n)
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=torch.tensor([1])).loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.classifier.parameters()))
            for p in model.roberta.embeddings.parameters():
                self.assertEqual(p.grad is not None, n is None)
            for i, block in enumerate(model.roberta.encoder.layer):
                for p in block.parameters():
                    self.assertEqual(p.grad is not None, n is None or i >= 8 - n)
        for n in (-1, 9):
            with self.assertRaises(ValueError):
                configure_training(model, n)

    def test_batch_coverage(self):
        data = Reviews("validation", torch.device("cpu"))
        sequence = []
        for indices, batch in data.batches(8, seed=42):
            sequence.extend(indices)
            self.assertEqual(batch["attention_mask"].sum(1).tolist(), [data.lengths[i] for i in indices])
            self.assertTrue(torch.equal(batch["labels"], data.labels[indices]))
            self.assertEqual(batch["input_ids"].shape[1], max(data.lengths[i] for i in indices))
        self.assertEqual(sorted(sequence), list(range(len(data.ids))))

    def test_metric_for_missing_prediction(self):
        metrics = scores([0, 1, 2], [0, 0, 0])
        self.assertAlmostEqual(metrics["accuracy"], 1 / 3)
        self.assertAlmostEqual(metrics["f1_macro"], 1 / 6)


@unittest.skipUnless((METRICS / "comparison.csv").exists(), "Сначала запустите evaluate.py")
class Artifacts(unittest.TestCase):
    def test_outputs(self):
        test = Reviews("test", torch.device("cpu"))
        summary = pd.read_csv(METRICS / "comparison.csv").set_index("strategy")
        preds = pd.read_csv(METRICS / "predictions.csv", dtype={"id": str})
        errors = pd.read_csv(METRICS / "errors.csv", dtype={"id": str})
        matrices = pd.read_csv(METRICS / "confusion.csv")
        self.assertEqual(set(summary.index), set(STRATEGIES))
        self.assertEqual(len(preds), len(NAMES) * len(test.ids))
        for name in NAMES:
            with self.subTest(name):
                self.assertTrue((MODELS / name / "model.safetensors").is_file())
                run = read_json(METRICS / f"history_{name}.json")
                self.assertTrue(run["finished"])
                self.assertLessEqual(len(run["history"]), run["max_epochs"])
                val = [e["validation"]["f1_macro"] for e in run["history"]]
                self.assertEqual(run["best_epoch"], int(np.argmax(val)) + 1)
                self.assertAlmostEqual(max(val), summary.loc[name, "validation_f1"])
                subset = preds[preds.strategy == name]
                self.assertEqual(test.ids, subset.id.tolist())
                self.assertEqual(test.labels.tolist(), subset.label.tolist())
                p = subset[["p_bad", "p_neutral", "p_good"]].to_numpy()
                np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)
                np.testing.assert_array_equal(p.argmax(1), subset.prediction)
                np.testing.assert_allclose(p.max(1), subset.confidence)
                wrong = subset[subset.label != subset.prediction]
                self.assertEqual(set(wrong.id), set(errors[errors.strategy == name].id))
                counts = pd.crosstab(subset.label, subset.prediction).reindex(
                    index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
                np.testing.assert_array_equal(counts.to_numpy().flatten(), matrices[matrices.strategy == name]["count"])
                for key, value in scores(subset.label, subset.prediction).items():
                    self.assertAlmostEqual(value, summary.loc[name, key])
