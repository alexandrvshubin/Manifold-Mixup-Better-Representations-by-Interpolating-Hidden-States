import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.nn import functional as F

from shubin.model import MLP, mixed_loss

CONFIGS = {
    'erm': ((), 0.0), 'input': ((0,), 1.0),
    'manifold': ((1, 2, 3), 1.0), 'all_layers': ((0, 1, 2, 3), 1.0),
    'hidden1': ((1,), 1.0), 'hidden2': ((2,), 1.0), 'hidden3': ((3,), 1.0),
    'alpha_02': ((1, 2, 3), 0.2), 'alpha_05': ((1, 2, 3), 0.5),
    'alpha_2': ((1, 2, 3), 2.0),
    'warmup': ((1, 2, 3), 1.0),
}


def data(seed, fraction):
    digits = load_digits()
    x = digits.data.astype(np.float32) / 16
    y = digits.target.astype(np.int64)
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                  random_state=seed, stratify=y)
    if fraction < 1:
        train, _ = train_test_split(train, train_size=fraction,
                                    random_state=seed + 100, stratify=y[train])
    return tuple(torch.from_numpy(a) for a in (x[train], y[train], x[test], y[test]))


def calibration(probs, y):
    confidence, pred = probs.max(dim=1)
    correct = (pred == y).float()
    ece = 0.0
    for i in range(10):
        mask = (confidence > i / 10) & (confidence <= (i + 1) / 10)
        if mask.any():
            ece += mask.float().mean().item() * abs(correct[mask].mean().item() - confidence[mask].mean().item())
    return correct.mean().item(), ece, confidence.mean().item()


def spectral(features, y):
    tails, ranks = [], []
    for c in range(10):
        h = features[y == c].double().numpy()
        h = h - h.mean(axis=0)
        s = np.linalg.svd(h, compute_uv=False)
        energy = s ** 2
        if energy.sum() <= 1e-12:
            tails.append(0.0)
            ranks.append(0.0)
            continue
        p = energy / energy.sum()
        tails.append(float(p[5:].sum()))
        positive = p[p > 0]
        ranks.append(float(np.exp(-(positive * np.log(positive)).sum())))
    return float(np.mean(tails)), float(np.mean(ranks))


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits, features = model(x, return_features=True)
        acc, ece, conf = calibration(logits.softmax(dim=1), y)
        metrics = {'accuracy': acc, 'nll': F.cross_entropy(logits, y).item(),
                   'ece': ece, 'confidence': conf}
        for k, h in enumerate(features, 1):
            tail, rank = spectral(h, y)
            metrics[f'tail{k}'] = tail
            metrics[f'rank{k}'] = rank
        rng = torch.Generator().manual_seed(12345)
        noise = torch.randn(x.shape, generator=rng)
        for sigma in (0.15, 0.30, 0.45):
            z = (x + sigma * noise).clamp(0, 1)
            metrics[f'noise_{sigma:.2f}'] = (model(z).argmax(1) == y).float().mean().item()
    return metrics


def run(name, seed, fraction, epochs, return_model=False):
    layers, alpha = CONFIGS[name]
    x, y, xt, yt = data(seed, fraction)
    torch.manual_seed(seed)
    model = MLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    rng = np.random.default_rng(seed + 500)
    order_rng = torch.Generator().manual_seed(seed + 1000)
    pair_rng = torch.Generator().manual_seed(seed + 2000)
    start = time.perf_counter()
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), generator=order_rng).split(64):
            xb, yb = x[idx], y[idx]
            optimizer.zero_grad()
            if layers and not (name == 'warmup' and epoch < epochs // 3):
                k = int(rng.choice(layers))
                lam = float(rng.beta(alpha, alpha))
                perm = torch.randperm(len(idx), generator=pair_rng)
                logits = model(xb, k, perm, lam)
                loss = mixed_loss(logits, yb, perm, lam)
            else:
                loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append({'method': name, 'seed': seed, 'fraction': fraction, 'epoch': epoch + 1, 'train_loss': total / len(x)})
    result = {'method': name, 'seed': seed, 'fraction': fraction,
              'n_train': len(x), 'n_test': len(xt), 'epochs': epochs,
              'seconds': time.perf_counter() - start, **evaluate(model, xt, yt)}
    if return_model:
        return result, history, model
    return result, history


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33, 44, 55])
    parser.add_argument('--output', type=Path, default=Path('shubin/results'))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    results, curves = [], []
    for fraction, names in [(1.0, list(CONFIGS)), (0.25, ['erm', 'input', 'manifold', 'all_layers', 'warmup'])]:
        for seed in args.seeds:
            for name in names:
                row, history = run(name, seed, fraction, args.epochs)
                results.append(row)
                curves.extend(history)
                print(f'{fraction:.2f} {seed:2d} {name:12s} {row["accuracy"]:.4f}', flush=True)
        save_csv(args.output / 'runs.csv', results)
        save_csv(args.output / 'history.csv', curves)
    metadata = {'python': platform.python_version(), 'torch': torch.__version__,
                'numpy': np.__version__, 'sklearn': sklearn.__version__,
                'platform': platform.platform(), 'device': 'cpu', 'threads': 1,
                'seeds': args.seeds, 'epochs': args.epochs, 'configs': CONFIGS}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
