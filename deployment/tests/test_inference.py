import unittest
from io import BytesIO
from PIL import Image
import numpy as np
from inference import preprocess, read_image, make_outputs, png_bytes

class InferenceHelpers(unittest.TestCase):
    def test_preprocess(self):
        img = Image.new("RGB", (32, 40), (255, 0, 128))
        x = preprocess(img)
        self.assertEqual(x.shape, (1, 3, 256, 256))
        self.assertEqual(x.dtype, np.float32)
        expected = (np.array([1, 0, 128/255]) - [0.7053, 0.5868, 0.5418]) / [0.1495, 0.1566, 0.1713]
        np.testing.assert_allclose(x[0, :, 0, 0], expected, atol=1e-5)

    def test_strict_threshold_and_overlay(self):
        img = Image.new("RGB", (3, 1), (80, 50, 40))
        mask, overlay = make_outputs(img, np.array([[0.49, 0.5, 0.51]]))
        np.testing.assert_array_equal(np.asarray(mask), [[0, 0, 255]])
        np.testing.assert_array_equal(np.asarray(overlay)[0, :2], np.asarray(img)[0, :2])
        self.assertNotEqual(tuple(np.asarray(overlay)[0, 2]), (80,50,40))

    def test_image_and_png(self):
        img = Image.new("RGB", (80, 60), (50, 100, 150))
        data = png_bytes(img)
        self.assertEqual(read_image(data).size, img.size)
        with self.assertRaises(ValueError):
            read_image(b"not an image")

if __name__ == "__main__":
    unittest.main()
