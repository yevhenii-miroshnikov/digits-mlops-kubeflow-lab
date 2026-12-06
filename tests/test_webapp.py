import unittest

import numpy as np

from webapp.app import app, model, model_accuracy, X_test, y_test


class WebAppTests(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_model_artifacts(self):
        self.assertEqual(X_test.shape, (360, 64))
        self.assertEqual(y_test.shape, (360,))
        self.assertEqual(type(model).__name__, "RandomForestClassifier")
        self.assertEqual(model.n_features_in_, 64)
        self.assertTrue(0 <= model_accuracy <= 1)

    def test_homepage(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Digits Recognition", response.data)

    def test_health(self):
        response = self.client.get("/healthz")
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["test_samples"], len(X_test))

    def test_valid_prediction(self):
        for index in (0, len(X_test) - 1):
            with self.subTest(index=index):
                response = self.client.get(f"/api/predict/{index}")
                data = response.get_json()

                self.assertEqual(response.status_code, 200)
                self.assertEqual(data["actual_digit"], int(y_test[index]))
                self.assertIn(data["predicted_digit"], range(10))
                self.assertTrue(0 <= data["confidence"] <= 1)

                self.assertEqual(
                    data["correct"],
                    data["predicted_digit"] == data["actual_digit"]
                )

                pixels = np.asarray(data["pixels"])

                self.assertEqual(pixels.shape, (8, 8))
                np.testing.assert_array_equal(
                    pixels.reshape(-1), X_test[index]
                )

    def test_out_of_range_index(self):
        response = self.client.get(f"/api/predict/{len(X_test)}")
        self.assertEqual(response.status_code, 400)

    def test_negative_index(self):
        response = self.client.get("/api/predict/-1")
        self.assertEqual(response.status_code, 404)

    def test_invalid_index_type(self):
        response = self.client.get("/api/predict/abc")
        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main()