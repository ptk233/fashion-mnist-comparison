"""
MLP i MobileNet na Fashion-MNIST ze wspólnym podziałem danych (fashion_mnist_split.npz).

Zasady:
- trening: 54 000 obrazów (train_idx), walidacja: 6 000 (val_idx),
- walidacja służy do monitorowania treningu i wyboru najlepszej epoki,
- zbiór testowy (10 000) jest używany RAZ, na końcu, dla wag z najlepszej epoki.

Uruchomienie (z katalogu głównego repozytorium):
    pip install torch torchvision matplotlib
    python src/train_fmnist.py --model mlp --split data/fashion_mnist_split.npz                          # MLP 784-256-128-10
    python src/train_fmnist.py --model mlp --hidden 512 256 128 --split data/fashion_mnist_split.npz    # 3 warstwy ukryte
    python src/train_fmnist.py --model mobilenet --split data/fashion_mnist_split.npz                    # MobileNetV2 od zera
    python src/train_fmnist.py --model mobilenet --pretrained --split data/fashion_mnist_split.npz      # fine-tuning z wag ImageNet
    python src/train_fmnist.py --model mobilenet --img-size 64 --split data/fashion_mnist_split.npz     # większa rozdzielczość

Wyniki (JSON + wykresy) trafiają do folderu podanego w --out-dir (domyślnie results/).
Zbiór Fashion-MNIST jest pobierany przez torchvision do data/FashionMNIST/ (ten folder jest w .gitignore).

Zmiana względem wersji, którą uruchomiono do sprawozdania: dodano wyłącznie argument --out-dir
(wcześniej wyniki zawsze trafiały do results/). Reszta kodu jest bez zmian.
"""
import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


# ===================== DANE =====================
def load_split(npz_path):
    """Wspólny podział: npz zawiera indeksy do oryginalnego 60k zbioru treningowego."""
    split = np.load(npz_path)
    tr_idx = torch.from_numpy(split["train_idx"]).long()
    va_idx = torch.from_numpy(split["val_idx"]).long()

    assert len(set(tr_idx.tolist()) & set(va_idx.tolist())) == 0, "train i val się nakładają"
    assert len(tr_idx) + len(va_idx) == 60000, "oczekiwano 54k + 6k = 60k"

    full_train = datasets.FashionMNIST("data", train=True, download=True)
    test = datasets.FashionMNIST("data", train=False, download=True)

    X, y = full_train.data, full_train.targets          # uint8 (60000, 28, 28)
    return ((X[tr_idx], y[tr_idx]),
            (X[va_idx], y[va_idx]),
            (test.data, test.targets))


class Prep(nn.Module):
    """Wejście uint8 (B,28,28) -> float [0,1], opcjonalnie resize, 3 kanały, normalizacja ImageNet.
    Jest częścią modelu, więc czas uczenia obejmuje też przygotowanie obrazu."""

    def __init__(self, size=28, channels=1, imagenet_norm=False):
        super().__init__()
        self.size, self.channels, self.imagenet_norm = size, channels, imagenet_norm
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.float().div(255.0).unsqueeze(1)              # (B,1,28,28) w zakresie 0-1
        if self.size != 28:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        if self.channels == 3:
            x = x.repeat(1, 3, 1, 1)
        if self.imagenet_norm:
            x = (x - self.mean) / self.std
        return x


# ===================== MODELE =====================
def build_mlp(hidden, dropout):
    layers, in_dim = [Prep(), nn.Flatten()], 28 * 28
    for h in hidden:
        layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(dropout)]
        in_dim = h
    layers.append(nn.Linear(in_dim, 10))
    return nn.Sequential(*layers)


def build_mobilenet(img_size, pretrained):
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    net = models.mobilenet_v2(weights=weights)
    net.classifier[1] = nn.Linear(net.last_channel, 10)    # 10 klas zamiast 1000
    return nn.Sequential(Prep(img_size, channels=3, imagenet_norm=pretrained), net)


# ===================== TRENING / EWALUACJA =====================
def evaluate(model, loader, device, criterion):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            p = out.argmax(1)
            correct += (p == y).sum().item()
            n += len(y)
            preds.append(p.cpu())
            targets.append(y.cpu())
    return loss_sum / n, correct / n, torch.cat(preds).numpy(), torch.cat(targets).numpy()


def confusion(targets, preds, k=10):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (targets, preds), 1)
    return cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mlp", "mobilenet"], required=True)
    ap.add_argument("--split", default="fashion_mnist_split.npz")
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 128], help="tylko MLP")
    ap.add_argument("--dropout", type=float, default=0.2, help="tylko MLP")
    ap.add_argument("--img-size", type=int, default=32, help="tylko MobileNet")
    ap.add_argument("--pretrained", action="store_true", help="tylko MobileNet")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="results", help="folder na wyniki (JSON + wykresy)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    if args.model == "mlp":
        model = build_mlp(args.hidden, args.dropout)
        base = "mlp_" + "-".join(map(str, args.hidden))
    else:
        model = build_mobilenet(args.img_size, args.pretrained)
        base = f"mobilenetv2_{'pretrained' if args.pretrained else 'scratch'}_{args.img_size}px"
    name = f"{base}_s{args.seed}"
    model = model.to(device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (Xtr, ytr), (Xva, yva), (Xte, yte) = load_split(args.split)
    print(f"trening: {len(Xtr)}, walidacja: {len(Xva)}, test: {len(Xte)}")
    train_dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch, shuffle=True)
    val_dl = DataLoader(TensorDataset(Xva, yva), batch_size=500)
    test_dl = DataLoader(TensorDataset(Xte, yte), batch_size=500)

    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"{name}: {n_params:,} parametrów, urządzenie: {device}")

    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val, best_epoch, best_state = -1.0, 0, None
    train_time = 0.0

    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        run_loss, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(y)
            seen += len(y)
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        train_time += time.perf_counter() - t0          # tylko uczenie, bez walidacji

        va_loss, va_acc, _, _ = evaluate(model, val_dl, device, criterion)
        hist["train_loss"].append(run_loss / seen)
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)
        if va_acc > best_val:
            best_val, best_epoch = va_acc, ep
            best_state = copy.deepcopy(model.state_dict())
        print(f"epoka {ep:2d} | train loss {run_loss / seen:.4f} | "
              f"val loss {va_loss:.4f} | val acc {va_acc:.4f}"
              + ("  <- najlepsza" if best_epoch == ep else ""))

    # ===== końcowa ocena na teście: raz, dla najlepszej epoki wg walidacji =====
    model.load_state_dict(best_state)
    te_loss, te_acc, preds, targets = evaluate(model, test_dl, device, criterion)
    cm = confusion(targets, preds)
    per_class = cm.diagonal() / cm.sum(1)

    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(-off, axis=None)[:5], off.shape))[0]
    top_conf = [{"true": CLASSES[i], "pred": CLASSES[j], "count": int(off[i, j])}
                for i, j in top]

    results = {
        "model": name, "arch": args.model, "params": n_params,
        "config": {k: v for k, v in vars(args).items()},
        "device": device, "epochs": args.epochs,
        "best_epoch": best_epoch, "train_time_s": round(train_time, 2),
        "val_acc": round(best_val, 4), "test_acc": round(te_acc, 4),
        "test_loss": round(te_loss, 4),
        "per_class_acc": {c: round(float(a), 4) for c, a in zip(CLASSES, per_class)},
        "top_confusions": top_conf,
        "confusion_matrix": cm.tolist(),
        "history": hist,
    }
    (out_dir / f"{name}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))

    # wykres 1: krzywe uczenia (epoki 1..N)
    ep_axis = np.arange(1, args.epochs + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep_axis, hist["train_loss"], label="train")
    ax[0].plot(ep_axis, hist["val_loss"], label="walidacja")
    ax[0].set(title="Loss", xlabel="epoka")
    ax[0].legend()
    ax[1].plot(ep_axis, hist["val_acc"])
    ax[1].axvline(best_epoch, ls="--", c="gray", label=f"najlepsza epoka ({best_epoch})")
    ax[1].set(title="Dokładność (walidacja)", xlabel="epoka")
    ax[1].legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_curves.png", dpi=150)

    # wykres 2: macierz pomyłek na zbiorze testowym
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=CLASSES,
           yticklabels=CLASSES, xlabel="Przewidziana", ylabel="Prawdziwa",
           title=f"{name} – macierz pomyłek (test)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_confusion.png", dpi=150)

    print(f"\nNajlepsza epoka: {best_epoch} | val acc: {best_val:.4f}")
    print(f"TEST acc: {te_acc:.4f} | czas uczenia: {train_time:.1f}s")
    print("Najtrudniejsze klasy:", sorted(results["per_class_acc"].items(), key=lambda kv: kv[1])[:3])
    print("Najczęstsze pomyłki:", top_conf)


if __name__ == "__main__":
    main()
