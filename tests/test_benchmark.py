import sys
import unittest
from pathlib import Path
import tempfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark import read_table, evaluate

class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__).resolve().parents[1] / 'examples' / 'synthetic_expression.csv'
        self.table = read_table(self.path)

    def test_every_sample_predicted_once_per_method(self):
        pred, folds, summary = evaluate({'demo': self.table}, 100)
        self.assertEqual(len(pred), 2 * len(self.table))
        for method in ('scaled_logistic', 'pca_logistic'):
            self.assertEqual({r['sample_id'] for r in pred if r['method']==method}, set(self.table))
        for fold in folds:
            n_held_out = sum(v[0]==fold['held_out_group'] for v in self.table.values())
            self.assertEqual(fold['n_test'], n_held_out)
            self.assertEqual(fold['n_train'] + fold['n_test'], len(self.table))
            if fold['method']=='pca_logistic':
                self.assertLessEqual(fold['pca_components'], fold['n_train']-1)
        self.assertEqual(len(summary), 2)

    def test_representation_alignment(self):
        broken = dict(self.table); broken.pop(next(iter(broken)))
        with self.assertRaisesRegex(ValueError, 'do not match'):
            evaluate({'one': self.table, 'two': broken})

    def test_absent_training_class(self):
        t = {f's{i}': ('g1' if i < 3 else 'g2', 'A' if i < 3 else 'B', np.array([i])) for i in range(6)}
        with self.assertRaisesRegex(ValueError, 'lacks a class'):
            evaluate({'bad':t})

    def test_duplicate_id(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'bad.csv'
            p.write_text('sample_id,group,label,x\ns1,g1,A,1\ns1,g2,B,2\n')
            with self.assertRaisesRegex(ValueError, 'duplicated'):
                read_table(p)

if __name__ == '__main__':
    unittest.main()
