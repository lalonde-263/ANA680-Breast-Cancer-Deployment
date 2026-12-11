import json
import unittest
from model_utils import ROOT, FEATURES, load_model, predict

class ModelTests(unittest.TestCase):
    def setUp(self):
        self.model = load_model()
        self.report = json.loads((ROOT / 'model_results.json').read_text())

    def test_reference_prediction(self):
        self.assertEqual(predict(self.model, self.report['sample_features']), self.report['sample_prediction'])

    def test_valid_labels(self):
        for value in (1, 10):
            self.assertIn(predict(self.model, dict.fromkeys(FEATURES, value)), (2,4))

    def test_bad_input(self):
        for value in ('abc', '0', '11', '1.5', 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                predict(self.model, dict.fromkeys(FEATURES, value))
        with self.assertRaises(ValueError):
            predict(self.model, {})

if __name__ == '__main__':
    unittest.main()
