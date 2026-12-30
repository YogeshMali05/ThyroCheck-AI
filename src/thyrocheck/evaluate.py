import argparse
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from .data import make_loaders
from .predict import load_model


def evaluate(data_dir, ckpt, size=224):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(ckpt, dev)
    _, va, _ = make_loaders(data_dir, size)
    ys, ps, pr = [], [], []
    with torch.no_grad():
        for x, y in va:
            out = torch.softmax(model(x.to(dev)), 1).cpu()
            ys += y.tolist(); ps += out.argmax(1).tolist(); pr += out[:, -1].tolist()
    print(classification_report(ys, ps, target_names=classes))
    print(confusion_matrix(ys, ps))
    if len(classes) == 2:
        print("ROC-AUC:", round(roc_auc_score(ys, pr), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True)
    p.add_argument("--ckpt", default="models/fibonaccinet.pt")
    a = p.parse_args(); evaluate(a.data, a.ckpt)
