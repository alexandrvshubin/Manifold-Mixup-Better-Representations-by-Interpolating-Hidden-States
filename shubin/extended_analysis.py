"""Графики дополнительных экспериментов и парные сравнения."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / 'results'
NAMES = {'erm': 'ERM', 'input': 'Input Mixup', 'manifold': 'Manifold Mixup', 'warmup': 'Warmup', 'hidden1': 'Слой 1'}


def main():
    r = pd.read_csv(ROOT/'runs.csv')
    e = pd.read_csv(ROOT/'extended_runs.csv')
    assert len(e) == 55 and not e.duplicated(['fraction','epochs','method','seed']).any()
    cols = ['accuracy','nll','ece','confidence','train_accuracy','noise10_0.15','noise10_0.30','noise10_0.45', 'smax1','srest1','sratio1','smax3','srest3','sratio3','mid_confidence','mid_target_mass','mid_tv','rank3']
    g = e.groupby(['fraction','epochs','method'])[cols].agg(['mean','std'])
    g.columns = ['_'.join(c) for c in g.columns]; g.to_csv(ROOT/'extended_summary.csv')
    paired=[]
    for (f, ep, method), group in e.groupby(['fraction','epochs','method']):
        base=e[(e.fraction==f)&(e.epochs==ep)&(e.method=='erm')].set_index('seed')
        diff=group.set_index('seed')[cols]-base[cols]
        for c in cols:
            paired.append({'fraction':f,'epochs':ep,'method':method,'metric':c,'mean_delta':diff[c].mean(),'std_delta':diff[c].std(),'positive':int((diff[c]>0).sum()),'negative':int((diff[c]<0).sum())})
    pd.DataFrame(paired).to_csv(ROOT/'extended_paired.csv',index=False)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(ROOT/(name+'.png'),dpi=170,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.6))
    q=r[r.fraction==1].pivot(index='seed',columns='method'); x=np.arange(4)
    for method in ('input','manifold'):
        d=(q.xs(method,axis=1,level=1)-q.xs('erm',axis=1,level=1))[['accuracy','noise_0.15','noise_0.30','noise_0.45']]*100
        ax.errorbar(x,d.mean(),yerr=d.std(),marker='o',capsize=4,label=NAMES[method])
    ax.axhline(0,color='gray',linestyle='--');ax.set(xticks=x,xticklabels=['0','0,15','0,30','0,45'],xlabel='Стандартное отклонение шума σ',ylabel='Разность с ERM, п. п.');ax.legend();ax.grid(alpha=.2);save(fig,'paired_noise')
    fig,ax=plt.subplots(figsize=(8,4.6))
    for m in ['erm','input','manifold','warmup']:
        a=r[(r.fraction==.25)&(r.method==m)].accuracy*100
        b=e[(e.fraction==.25)&(e.method==m)].accuracy*100
        ax.errorbar([180,660],[a.mean(),b.mean()],yerr=[a.std(),b.std()],marker='o',capsize=4,label=NAMES[m])
    ax.set(xticks=[180,660],xlabel='Число обновлений весов (336 обучающих объектов)',ylabel='Accuracy, %');ax.legend();ax.grid(alpha=.2);save(fig,'matched_steps')
    spec=pd.read_csv(ROOT/'spectra.csv');fig,ax=plt.subplots(figsize=(8,4.6))
    for m in ['erm','input','manifold','hidden1']:
        s=spec[(spec.fraction==1)&(spec.epochs==30)&(spec.layer==1)&(spec.method==m)].groupby('index').singular.mean()
        ax.plot(s.index,s.values,label=NAMES[m],marker='.',markersize=3)
    ax.set(xlabel='Номер сингулярного числа (по убыванию)',ylabel='Среднее сингулярное число',yscale='log');ax.grid(alpha=.2);ax.legend();save(fig,'singular_spectrum')
    fig,ax=plt.subplots(figsize=(8,4.6));a=e[(e.fraction==1)&(e.epochs==30)].groupby('method');x=np.arange(3);w=.25
    for i,m in enumerate(['erm','input','manifold']):
        c=['mid_confidence','mid_target_mass','mid_tv'];ax.bar(x+(i-1)*w,a[c].mean().loc[m],w,yerr=a[c].std().loc[m],capsize=3,label=NAMES[m])
    ax.set(xticks=x,xticklabels=['Макс. вероятность','Масса двух классов','TV до цели'],ylabel='Доля / расстояние',ylim=(0,1));ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'midpoints')
    fig,ax=plt.subplots(figsize=(8,4.6)); x=np.arange(3);w=.25
    for i,m in enumerate(['erm','input','manifold']):
        a=e[(e.fraction==1)&(e.epochs==30)&(e.method==m)];c=['accuracy','confidence','ece'];ax.bar(x+(i-1)*w,a[c].mean()*100,w,yerr=a[c].std()*100,capsize=3,label=NAMES[m])
    ax.set(xticks=x,xticklabels=['Точность','Уверенность','ECE'],ylabel='%',ylim=(0,105));ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'calibration')
    fig,ax=plt.subplots(figsize=(8,4.6))
    for m in ['erm','input','manifold']:
        a=e[(e.fraction==1)&(e.method==m)].groupby('epochs').accuracy.agg(['mean','std'])*100
        ax.errorbar(a.index,a['mean'],yerr=a['std'],marker='o',capsize=4,label=NAMES[m])
    ax.set(xticks=[30,105],xlabel='Число эпох (1347 обучающих объектов)',ylabel='Accuracy, %');ax.legend();ax.grid(alpha=.2);save(fig,'long_training')

if __name__=='__main__':
    main()
