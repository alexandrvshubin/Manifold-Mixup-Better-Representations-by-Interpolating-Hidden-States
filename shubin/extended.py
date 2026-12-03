"""Дополнительные контролируемые эксперименты на Digits."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from shubin.experiment import run, data, save_csv

ROOT = Path(__file__).resolve().parent / 'results'
SEEDS = (11, 22, 33, 44, 55)
SERIES = [(1., 30, ('erm', 'input', 'manifold', 'hidden1')),
          (1., 105, ('erm', 'input', 'manifold')),
          (.25, 110, ('erm', 'input', 'manifold', 'warmup'))]

@torch.no_grad()
def diagnostics(model, x, y, seed):
    model.eval()
    _, features = model(x, return_features=True)
    row, spectrum = {}, []
    for k, h in enumerate(features, 1):
        class_s = []
        for c in range(10):
            v = h[y == c].double().numpy()
            class_s.append(np.linalg.svd(v - v.mean(0), compute_uv=False))
        a = np.stack([s[:32] for s in class_s])
        row[f'smax{k}'] = np.mean([s[0] for s in class_s])
        row[f'srest{k}'] = np.mean([s[1:].sum() for s in class_s])
        row[f'sratio{k}'] = np.mean([s[1:].sum()/max(s[0], 1e-12) for s in class_s])
        for j, value in enumerate(a.mean(0), 1):
            spectrum.append({'layer': k, 'index': j, 'singular': value})
    rng = np.random.default_rng(seed + 7000)
    i = rng.integers(len(y), size=1000)
    j = np.array([rng.choice(np.flatnonzero(y.numpy() != y[t].item())) for t in i])
    h = (features[-1][i] + features[-1][j]) / 2
    p = model.classifier(h).softmax(1)
    target = (F.one_hot(y[i], 10) + F.one_hot(y[j], 10)).float() / 2
    row['mid_confidence'] = p.max(1).values.mean().item()
    row['mid_target_mass'] = (p * (target > 0)).sum(1).mean().item()
    row['mid_tv'] = ((p-target).abs().sum(1)/2).mean().item()
    gen = torch.Generator().manual_seed(seed + 9000)
    eps = torch.randn((10, *x.shape), generator=gen)
    for sigma in (.15, .30, .45):
        z = (x + sigma * eps).clamp(0, 1)
        row[f'noise10_{sigma:.2f}'] = (model(z.flatten(0,1)).argmax(1).reshape(10, -1) == y).float().mean().item()
    return row, spectrum


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, spectra = [], []
    for fraction, epochs, names in SERIES:
        for seed in SEEDS:
            x, y, xt, yt = data(seed, fraction)
            for name in names:
                result, _, model = run(name, seed, fraction, epochs, return_model=True)
                extra, spec = diagnostics(model, xt, yt, seed)
                with torch.no_grad():
                    result['train_accuracy'] = (model(x).argmax(1) == y).float().mean().item()
                result['steps'] = epochs * ((len(x) + 63) // 64)
                rows.append({**result, **extra})
                spectra.extend({'fraction': fraction, 'epochs': epochs, 'method': name, 'seed': seed, **r} for r in spec)
                print(f'{fraction} {epochs} {seed} {name} {result["accuracy"]:.4f}', flush=True)
        save_csv(ROOT / 'extended_runs.csv', rows)
        save_csv(ROOT / 'spectra.csv', spectra)

if __name__ == '__main__':
    main()
