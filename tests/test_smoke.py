import numpy as np
import torch
from PIL import Image
from src.thyrocheck.model import FibonacciNet
from src.thyrocheck.gradcam import GradCAM
from src.thyrocheck.predict import predict_with_cam
from src.thyrocheck.report import build_report


def test_forward_shape():
    assert FibonacciNet(2)(torch.randn(2, 3, 224, 224)).shape == (2, 2)


def test_gradcam_range():
    m = FibonacciNet(2)
    cam, idx, p = GradCAM(m, m.target_layer)(torch.randn(1, 3, 224, 224))
    assert cam.shape == (224, 224) and 0 <= cam.min() and cam.max() <= 1


def test_report(tmp_path):
    img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype("uint8"))
    r = predict_with_cam(FibonacciNet(2).eval(), ["benign", "malignant"], img)
    assert build_report(r, tmp_path / "r.pdf").exists()
