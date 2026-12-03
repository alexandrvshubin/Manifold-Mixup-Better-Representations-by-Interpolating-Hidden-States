from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / 'results'
MAIN = ['erm', 'input', 'manifold', 'all_layers', 'warmup']
METRICS = ['accuracy', 'nll', 'ece', 'confidence', 'noise_0.15', 'noise_0.30',
           'noise_0.45', 'rank1', 'rank2', 'rank3', 'tail1', 'tail2', 'tail3', 'seconds']


def summarize(root=ROOT):
    runs = pd.read_csv(root / 'runs.csv')
    summary = runs.groupby(['fraction', 'method'])[METRICS].agg(['mean', 'std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    summary.to_csv(root / 'summary.csv')
    delta = []
    for (fraction, method), group in runs.groupby(['fraction', 'method']):
        base = runs[(runs.fraction == fraction) & (runs.method == 'erm')].set_index('seed')
        diff = group.set_index('seed')[METRICS] - base[METRICS]
        for metric in METRICS:
            delta.append({'fraction': fraction, 'method': method, 'metric': metric,
                          'mean_delta': diff[metric].mean(), 'std_delta': diff[metric].std(),
                          'positive_count': int((diff[metric] > 0).sum())})
    pd.DataFrame(delta).to_csv(root / 'paired_deltas.csv', index=False)
    return runs, summary


def plot(root=ROOT):
    runs, summary = summarize(root)
    for fraction, name in [(1.0, 'full'), (0.25, 'small')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method in MAIN:
            subset = runs[(runs.fraction == fraction) & (runs.method == method)]
            v = subset[['accuracy', 'noise_0.15', 'noise_0.30', 'noise_0.45']] * 100
            ax.errorbar([0, .15, .30, .45], v.mean(), yerr=v.std(), marker='o', capsize=3, label=method)
        ax.set(xlabel='Стандартное отклонение шума', ylabel='Accuracy, %', xticks=[0, .15, .30, .45])
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(root / f'noise_{name}.png', dpi=160); plt.close(fig)
    for metric, label in [('rank', 'Эффективный ранг'), ('tail', 'Доля энергии за первыми 5 направлениями')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for method in MAIN:
            v = runs[(runs.fraction == 1) & (runs.method == method)][[f'{metric}{k}' for k in (1, 2, 3)]]
            ax.errorbar([1, 2, 3], v.mean(), yerr=v.std(), marker='o', capsize=3, label=method)
        ax.set(xlabel='Номер скрытого слоя', ylabel=label, xticks=[1, 2, 3]); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(root / f'{metric}.png', dpi=160); plt.close(fig)
    for names, filename, labels in [(['alpha_02', 'alpha_05', 'manifold', 'alpha_2'], 'alpha', ['0.2', '0.5', '1', '2']), (['hidden1','hidden2','hidden3','manifold','all_layers'], 'layers', ['1','2','3','1–3','0–3'])]:
        fig, ax = plt.subplots(figsize=(7, 4)); g = runs[runs.fraction == 1].groupby('method')
        for m, title in [('accuracy','Без шума'), ('noise_0.30','Шум 0,30'), ('noise_0.45','Шум 0,45')]:
            ax.errorbar(np.arange(len(names)), g[m].mean().loc[names]*100, yerr=g[m].std().loc[names]*100, marker='o', capsize=3, label=title)
        ax.set(xticks=np.arange(len(names)), xticklabels=labels, xlabel='α' if filename=='alpha' else 'Допустимые слои', ylabel='Accuracy, %'); ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(root / f'{filename}.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    plot()
