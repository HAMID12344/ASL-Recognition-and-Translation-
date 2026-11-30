import unittest

import torch
from PIL import Image

from app.model_engine import _build_inference_transform


class InferenceTransformTests(unittest.TestCase):
    def test_transform_uses_metadata_input_size_and_normalization(self):
        model_metadata = {
            "input_size": 7,
            "normalization": {
                "mean": [0.1, 0.2, 0.3],
                "std": [0.5, 0.25, 1.0],
            },
        }
        image = Image.new("RGB", (2, 3), (255, 128, 0))

        transformed = _build_inference_transform(model_metadata)(image)

        self.assertEqual(tuple(transformed.shape), (3, 7, 7))
        expected = (
            torch.tensor([1.0, 128 / 255, 0.0])
            - torch.tensor(model_metadata["normalization"]["mean"])
        ) / torch.tensor(model_metadata["normalization"]["std"])
        self.assertTrue(torch.allclose(transformed[:, 0, 0], expected))

    def test_invalid_input_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "input_size"):
            _build_inference_transform(
                {"normalization": {"mean": [0, 0, 0], "std": [1, 1, 1]}}
            )

        for input_size in (None, 0, -1, 224.0, True):
            with self.subTest(input_size=input_size):
                metadata = {
                    "input_size": input_size,
                    "normalization": {"mean": [0, 0, 0], "std": [1, 1, 1]},
                }
                with self.assertRaisesRegex(ValueError, "input_size"):
                    _build_inference_transform(metadata)

    def test_missing_or_invalid_normalization_is_rejected(self):
        metadata_without_normalization = {"input_size": 16}
        with self.assertRaisesRegex(ValueError, "normalization"):
            _build_inference_transform(metadata_without_normalization)

        invalid_normalizations = (
            {"std": [1, 1, 1]},
            {"mean": [0.1, 0.2, 0.3]},
            {"mean": [0.1, 0.2], "std": [1, 1, 1]},
            {"mean": [0.1, float("nan"), 0.3], "std": [1, 1, 1]},
            {"mean": [0.1, 0.2, 0.3], "std": [1, 0, 1]},
        )
        for normalization in invalid_normalizations:
            with self.subTest(normalization=normalization):
                metadata = {"input_size": 16, "normalization": normalization}
                with self.assertRaisesRegex(ValueError, "normalization"):
                    _build_inference_transform(metadata)


if __name__ == "__main__":
    unittest.main()
