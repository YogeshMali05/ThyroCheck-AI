import argparse
import torch
import torch.nn as nn
from .data import make_loaders
from .model import FibonacciNet


def run(data_dir, out="models/fibonaccinet.pt", epochs=20, lr=1e-3, size=224, batch=32, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, classes = make_loaders(data_dir, size, batch)
    model = FibonacciNet(num_classes=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn, best = nn.CrossEntropyLoss(), 0.0
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        sched.step()
        model.eval(); ok = n = 0
        with torch.no_grad():
            for x, y in va:
                ok += (model(x.to(device)).argmax(1).cpu() == y).sum().item(); n += len(y)
        acc = ok / max(n, 1)
        print(f"epoch {ep+1}/{epochs}  val_acc={acc:.3f}")
        if acc >= best:
            best = acc
            torch.save({"state_dict": model.state_dict(), "classes": classes}, out)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--out", default="models/fibonaccinet.pt")
    a = p.parse_args(); run(a.data, a.out, a.epochs)
