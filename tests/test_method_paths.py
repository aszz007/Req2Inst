"""CPU checks for routing and complete paired evaluation."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.evaluation import statistical_analysis as stats
from src.experiments.ensemble import route, top2_routes


class MethodPaths(unittest.TestCase):
    def test_pool_and_weights(self):
        router, decoder = Mock(), Mock()
        router.predict_proba.return_value = np.array([[.1, .2, .3, .4]])
        for name, expected in [('top1', [1]), ('top2_weighted', [4/7, 3/7]), ('top2_equal', [.5, .5])]:
            _, routes = route(['x'], router, decoder, 1, strategy=name)
            self.assertEqual([e for e, _ in routes[0]], ['general', 'flowchart'][:len(expected)])
            np.testing.assert_allclose([w for _, w in routes[0]], expected)
        _, masked = route(['x'], router, decoder, 1, include_general=False)
        self.assertEqual([e for e, _ in masked[0]], ['flowchart', 'image'])
        np.testing.assert_allclose([w for _, w in masked[0]], [.6, .4])
        decoder.features.assert_called_with(['x'], 1)
        with self.assertRaises(ValueError):
            top2_routes([[0, 0, 0]])

    def test_instruction(self):
        # Import the lightweight model and registry without optional GPU packages.
        import importlib
        import sys
        from types import ModuleType, SimpleNamespace

        package = ModuleType('test_routes')
        package.__path__ = [str(stats.REPO_ROOT / 'src/routing')]
        with patch.dict(sys.modules, {'test_routes': package}):
            model = importlib.import_module('test_routes.moe_model').MoEModel(routing_strategy='top2_weighted')
        model._build_modality_prompt = lambda item: item['content']
        model._mlp_router = Mock()
        model._mlp_router.predict_proba.return_value = np.array([[.6, .2, .1, .1]])
        decoder = model._weighted_decoder = Mock()
        decoder.generate.return_value = [SimpleNamespace(text='result')]
        result = model.generate_instruction('hello')
        self.assertEqual(result['instruction'], 'result')
        self.assertEqual(result['expert_used'], 'text+image')
        self.assertEqual(result['selected_experts'][0]['weight'], .75)
        decoder.generate.assert_called_once()
        self.assertEqual(decoder.generate.call_args.kwargs, dict(batch_size=1, mode='logit'))

    def test_table4(self):
        with (stats.REPO_ROOT / 'datasets/splits.csv').open(encoding='utf-8-sig') as f:
            ids = [r['row_id'] for r in csv.DictReader(f) if r['split'] == 'test']
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'Predictions.json').write_bytes(b'{}')
            scores = {name: [dict(id=x, rougeL=i / len(ids)) for i, x in enumerate(ids)]
                      for name in ('weighted_top2', 'specific')}
            report = dict(purpose='evaluation', selected=dict(mode='logit', temperature=1.0),
                          predictions_sha256=hashlib.sha256(b'{}').hexdigest(), per_method=scores)
            def run():
                (work / 'Scores.json').write_text(json.dumps(report))
                return stats.run_table4(work)
            with patch('src.experiments.evaluation.BOOT', 20):
                result = run()
            self.assertEqual([r['n'] for r in result['contrasts']], [247, 100, 150, 497])
            scores['specific'].pop()
            with self.assertRaises(ValueError):
                run()
            scores['specific'].append(scores['specific'][0])
            with self.assertRaises(ValueError):
                run()
            report['purpose'] = 'diagnostic'
            with self.assertRaisesRegex(ValueError, 'standard'):
                run()


if __name__ == '__main__':
    unittest.main()
