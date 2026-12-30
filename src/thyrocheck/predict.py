import numpy as np
import torch
from PIL import Image
from .data import eval_tf
from .gradcam import GradCAM, overlay
from .model import FibonacciNet


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    m = FibonacciNet(num_classes=len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck["classes"]


def predict_with_cam(model, classes, image, size=224, device="cpu"):
    image = image.convert("RGB")
    x = eval_tf(size)(image).unsqueeze(0).to(device)
    cam, idx, probs = GradCAM(model, model.target_layer)(x)
    rgb = np.array(image.resize((size, size)))
    return {"label": classes[idx], "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(classes, probs)},
            "original": rgb, "heatmap": overlay(rgb, cam)}
