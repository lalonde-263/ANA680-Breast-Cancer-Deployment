import json
import unittest
from app import app
from model_utils import ROOT, FEATURES

class AppTests(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_form(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        for name in FEATURES:
            self.assertIn(f'name="{name}"'.encode(), response.data)

    def test_reference_prediction(self):
        report = json.loads((ROOT / 'model_results.json').read_text())
        response = self.client.post('/', data=report['sample_features'])
        self.assertEqual(response.status_code, 200)
        self.assertIn(f'class {report["sample_prediction"]}'.encode(), response.data)

    def test_invalid_input(self):
        response = self.client.post('/', data=dict.fromkeys(FEATURES, '11'))
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'whole number from 1 to 10', response.data)

    def test_health(self):
        response = self.client.get('/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json['status'], 'ok')
