"""Paper figures from the raw iFogSim JSONL artifacts.

    python scripts/make_paper_figures.py [--out docs/paper-figures]

Every number is recomputed from artifacts/*/runs.jsonl (mean and 95 % Student-t half-width
over seeds; paired where stated). Lower objective is better. Figures follow
docs/paper-source-of-truth.md section 9.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'

T975 = {4: 2.776, 9: 2.262, 19: 2.093}  # two-sided 95 % Student-t quantiles

C = {'ours': '#0B6E4F', 'static': '#C1440E', 'static2': '#E8A33D', 'other': '#6B7280',
     'oracle': '#1F3A5F', 'noalert': '#8A8F98'}

plt.rcParams.update({
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'figure.dpi': 150, 'savefig.dpi': 300, 'axes.grid': True, 'grid.color': '#E5E7EB',
    'grid.linewidth': 0.5, 'axes.axisbelow': True,
})


def load(path):
    rows = {}
    for line in open(ART / path / 'runs.jsonl', encoding='utf-8'):
        if line.strip():
            r = json.loads(line)
            rows.setdefault(r['policy'], {})[r['seed']] = r
    return rows


def ci(values):
    v = np.asarray(values, float)
    n = len(v)
    return v.mean(), T975[n - 1] * v.std(ddof=1) / np.sqrt(n)


def col(rows, policy, key='objective'):
    return [rows[policy][s][key] for s in sorted(rows[policy])]


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


NAMES = {'ps-anneal-alerts': 'PS-anneal + alerts (ours)', 'sa-toca': 'SA-TOCA (tuned at x3, labels)',
         'value-greedy-alerts': 'Value-greedy + alerts', 'greedy-v2': 'Greedy-v2',
         'fog-qiea': 'FOG-QIEA', 'qiea-ps': 'QIEA (PS model)',
         'ps-anneal-oracle-value': 'Oracle task values (diagnostic)'}


def forest(rows, order, title, fname, out, xlabel='Objective (lower is better)', xlim=None, fmt='{:.3f}'):
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    ys = list(range(len(order)))[::-1]
    for y, p in zip(ys, order):
        m, h = ci(col(rows, p))
        color = C['ours'] if p == 'ps-anneal-alerts' else C['oracle'] if 'oracle' in p else \
            C['static'] if p == 'sa-toca' else C['other']
        hollow = 'oracle' in p
        ax.errorbar(m, y, xerr=h, fmt='D' if hollow else 'o', ms=5, color=color,
                    mfc='white' if hollow else color, capsize=2.5, lw=1.2, mew=1.2)
        ax.annotate(fmt.format(m), (m, y), xytext=(0, 6.5), textcoords='offset points',
                    ha='center', fontsize=6.5, color=color)
    ax.set_yticks(ys)
    ax.set_yticklabels([NAMES[p] for p in order])
    ax.set_xlabel(xlabel)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.grid(axis='y', visible=False)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_title(title, loc='left')
    save(fig, out, fname)


def fig_main(out):
    rows = load('ifogsim-main-20')
    order = ['ps-anneal-oracle-value', 'sa-toca', 'ps-anneal-alerts', 'value-greedy-alerts',
             'greedy-v2', 'fog-qiea', 'qiea-ps']
    forest(rows, order, 'CICIoT-calibrated smokescreen x3, 20 seeds', 'fig2_main_x3', out, xlim=(0.19, 0.49))


def fig_ablation(out):
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.6), sharey=True)
    main, drift = load('ifogsim-main-20'), load('ifogsim-drift-20')
    for ax, title, alerts, noal, key in [
            (axes[0], 'x3 (base)', main['ps-anneal-alerts'], load('ifogsim-alert-ablation-20/base')['ps-anneal'], 'a'),
            (axes[1], 'drift', drift['ps-anneal-alerts'], load('ifogsim-alert-ablation-20/drift')['ps-anneal'], 'b')]:
        seeds = sorted(alerts)
        a = np.array([alerts[s]['objective'] for s in seeds])
        n = np.array([noal[s]['objective'] for s in seeds])
        for x0, x1 in zip(n, a):
            ax.plot([0, 1], [x0, x1], color='#9CA3AF', lw=0.7, alpha=0.8, zorder=1)
        ax.scatter(np.zeros_like(n), n, s=9, color=C['noalert'], zorder=2)
        ax.scatter(np.ones_like(a), a, s=9, color=C['ours'], zorder=2)
        d = n - a
        m, h = ci(d)
        ax.plot([0, 1], [n.mean(), a.mean()], color='black', lw=1.8, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['no alerts', 'alerts'])
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(f'{title}\n{100 * m:.2f} ± {100 * h:.2f} pp\n{int((d > 0).sum())}/{len(d)} seeds improve',
                     loc='left', fontsize=7.5)
    axes[0].set_ylabel('Objective (lower is better)')
    save(fig, out, 'fig3_alert_ablation')


def fig_drift(out):
    main, drift = load('ifogsim-main-20'), load('ifogsim-drift-20')
    series = [  # label, color, marker, {condition: values}
        ('PS-anneal + alerts (ours)', C['ours'], 'o', {0: col(main, 'ps-anneal-alerts'), 1: col(drift, 'ps-anneal-alerts')}),
        ('SA-TOCA, tuned at x3', C['static'], 's', {0: col(main, 'sa-toca'), 1: col(drift, 'sa-toca')}),
        ('SA-TOCA, retuned with drift labels', C['static2'], '^', {1: col(drift, 'sa-toca-own')}),
        ('Oracle task values (diagnostic)', C['oracle'], 'D', {0: col(main, 'ps-anneal-oracle-value'),
                                                              1: col(drift, 'ps-anneal-oracle-value')}),
    ]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    offs = np.linspace(-0.3, 0.3, len(series))
    for (label, color, mk, d), o in zip(series, offs):
        xs = sorted(d)
        ms, hs = zip(*[ci(d[k]) for k in xs])
        hollow = 'Oracle' in label
        ax.errorbar([k + o for k in xs], ms, yerr=hs, fmt=mk, color=color, ms=5, capsize=2.5, lw=1.2,
                    mfc='white' if hollow else color, mew=1.2, label=label, ls='none')
        for k, m in zip(xs, ms):
            ax.annotate(f'{m:.3f}', (k + o, m), xytext=(0, 6), textcoords='offset points', ha='center',
                        fontsize=6, color=color)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['base (x3)', 'drift'])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel('Objective (lower is better)')
    ax.legend(loc='upper left', frameon=False, fontsize=6.5, borderaxespad=0.2)
    ax.set_ylim(0.2, 0.49)
    ax.grid(axis='x', visible=False)
    save(fig, out, 'fig4_drift_transfer')


def fig_fidelity(out):
    rows = [json.loads(l) for l in open(ART / 'ps-fidelity-ifogsim/runs.jsonl') if l.strip()]
    panels = [('spearman', 'Spearman ρ', 1), ('deadline_agreement', 'Deadline agreement', 1),
              ('mae_s', 'MAE (ms)', 1000), ('mean_error_s', 'Mean signed error (ms)', 1000)]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.9), gridspec_kw={'wspace': 0.6})
    for ax, (k, title, scale) in zip(axes, panels):
        v = np.array([r[k] for r in rows]) * scale
        m, h = ci(v)
        ax.scatter(np.zeros(len(v)) + np.linspace(-0.08, 0.08, len(v)), v, s=10, color='#9CA3AF', zorder=2)
        ax.errorbar([0], [m], yerr=[h], fmt='o', color=C['ours'], capsize=3, ms=5, zorder=3)
        ax.set_xlim(-0.4, 0.4)
        ax.set_xticks([])
        ax.set_title(f'{title}\n{m:.3g} ± {h:.2g}', fontsize=7.5)
        ax.grid(axis='x', visible=False)
    fig.suptitle(f'PS estimator vs iFogSim finish times, x3, {len(rows)} seeds '
                 f'(positive error = optimistic)', fontsize=7.5, y=1.17, x=0.02, ha='left')
    save(fig, out, 'fig5_ps_fidelity')


def fig_ton(out):
    rows = load('tonot-ifogsim-current-20')
    order = ['ps-anneal-oracle-value', 'ps-anneal-alerts', 'value-greedy-alerts', 'qiea-ps', 'fog-qiea',
             'sa-toca', 'greedy-v2']
    forest(rows, order, 'Alternative TON-IoT calibration (own scale), 20 seeds', 'fig6_ton_sensitivity', out,
           xlim=(-0.035, 0.38), fmt='{:.4f}')


def fig_tradeoff(out):
    rows = load('ifogsim-main-20')
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for p in ['ps-anneal-alerts', 'sa-toca', 'value-greedy-alerts', 'greedy-v2', 'fog-qiea', 'qiea-ps',
              'ps-anneal-oracle-value']:
        fm, fh = ci(col(rows, p, 'missed_flood'))
        qm, qh = ci(col(rows, p, 'missed_quiet'))
        color = C['ours'] if p == 'ps-anneal-alerts' else C['oracle'] if 'oracle' in p else \
            C['static'] if p == 'sa-toca' else C['other']
        hollow = 'oracle' in p
        ax.errorbar(fm, qm, xerr=fh, yerr=qh, fmt='D' if hollow else 'o', color=color, ms=5, capsize=2,
                    mfc='white' if hollow else color, mew=1.2, lw=1)
        short = {'ps-anneal-alerts': 'ours', 'sa-toca': 'SA-TOCA', 'value-greedy-alerts': 'value-greedy',
                 'greedy-v2': 'greedy-v2', 'fog-qiea': 'FOG-QIEA', 'qiea-ps': 'QIEA-PS',
                 'ps-anneal-oracle-value': 'oracle'}[p]
        dx, dy = {'ours': (7, -11), 'SA-TOCA': (-3, 7), 'oracle': (9, -12)}.get(short, (5, 4))
        ax.annotate(short, (fm, qm), xytext=(dx, dy), textcoords='offset points', fontsize=6.5, color=color,
                    ha='right' if dx < 0 and short != 'oracle' else 'left')
    ax.set_ylim(-0.03, 0.34)
    ax.set_xlabel('Missed flood (DDoS/DoS) fraction')
    ax.set_ylabel('Missed low-rate attack fraction')
    ax.set_title('Where each policy loses (x3, 20 seeds)', loc='left')
    save(fig, out, 'fig7_missed_tradeoff')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'docs' / 'paper-figures')
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for f in (fig_main, fig_ablation, fig_drift, fig_fidelity, fig_ton, fig_tradeoff):
        f(out)
