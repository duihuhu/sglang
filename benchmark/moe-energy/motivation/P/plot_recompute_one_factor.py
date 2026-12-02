"""Plot matched one-factor comparisons from the original, supplemental, and retest cold-NVMe records."""
import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
BASE = ('q15', 1, 1, 2048)
ORIGINAL_RATIOS = {0, .125, .25, .5, 1}
SUPPLEMENTAL_RATIOS = {.375, .625, .75, .875}
RATIOS = tuple(i / 8 for i in range(9))
COLORS = ('#196eaa', '#bc502e', '#337d57')


def curve(shape, *, retest=False, full_sweep=None):
    model, tp, batch, history = shape
    tag = f'{model}-tp{tp}-b{batch}-h{history}'
    sources = (
        (ROOT / f'overnight1126/{tag}-a1/windows.jsonl', ORIGINAL_RATIOS),
        (ROOT / f'results/recompute-one-factor-nine/{tag}/windows.jsonl', SUPPLEMENTAL_RATIOS),
    )
    if retest:
        sources = ((ROOT / f'results/recompute-panel-a-retest-1127/{tag}/windows.jsonl', set(RATIOS)),)
    if full_sweep is not None:
        sources = ((ROOT / f'results/{full_sweep}/{tag}/windows.jsonl', set(RATIOS)),)
    points = {}
    for path, expected in sources:
        seen = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['route'] != 'nvme':
                continue
            assert row['valid'] and (row['seed'], row['suffix']) == (1126, 128)
            assert tuple(row[key] for key in ('model', 'tp', 'batch', 'history')) == shape
            ks = row['ranks']
            assert len(ks) == tp and all(len(k['ttft_s']) == row['count'] for k in ks)
            ratio = row['target_ratio']
            assert ratio == row['ratio'] and ratio in expected and ratio not in points
            seen.add(ratio)
            points[ratio] = (row['J'] / row['count'],
                             1000 * mean(map(max, zip(*(k['ttft_s'] for k in ks)))),
                             all(k['reference_matches'] == batch for k in ks))
        assert seen == expected, path
    assert set(points) == set(RATIOS)
    return [points[r] for r in RATIOS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=int, choices=(2048, 8192), default=2048)
    args = parser.parse_args()
    is_8k = args.history == 8192
    base = (*BASE[:3], args.history)

    def varied(index, values):
        return [base[:index] + (v,) + base[index + 1:] for v in values]

    batches = (1, 2) if is_8k else (1, 2, 4)
    panels = [
        ('(a) Tensor parallelism', varied(1, (1, 2, 4)), ['TP1', 'TP2', 'TP4']),
        ('(b) History length per session', varied(3, (2048, 4096, 8192)), ['2K', '4K', '8K tokens']),
        ('(c) Batch size', varied(2, batches), [f'B{b}' for b in batches]),
        ('(d) Model', varied(0, ('q15', 'q3')), ['Qwen1.5-MoE-A2.7B-Chat', 'Qwen3-30B-A3B']),
    ]
    full_sweeps = {
        ('q15', 2, 1, 8192): 'long9-1756',
        ('q15', 4, 1, 8192): 'recompute-one-factor-8k',
        ('q15', 1, 2, 8192): 'recompute-one-factor-8k',
        ('q3', 1, 1, 8192): 'recompute-one-factor-8k',
    } if is_8k else {}
    cache = {s: curve(s, full_sweep=full_sweeps.get(s))
             for s in {s for _, shapes, _ in panels for s in shapes}}
    panel_a = cache if is_8k else {s: curve(s, retest=True) for s in panels[0][1]}
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15, 'axes.labelsize': 12,
                         'legend.fontsize': 10, 'pdf.fonttype': 42})
    fig = plt.figure(figsize=(13.2, 8), layout='constrained')
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 1, .34))
    panels_axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    x = [100 * ratio for ratio in RATIOS]
    tick_labels = [f'{100 * ratio:g}' for ratio in RATIOS]
    for index, (ax, (title, shapes, labels)) in enumerate(zip(panels_axes, panels)):
        data = panel_a if index == 0 else cache
        right = ax.twinx()
        handles = []
        for shape, label, color in zip(shapes, labels, COLORS):
            e, t, ref = zip(*data[shape])
            handles.append(Line2D([], [], color=color, lw=2.4, label=label))
            for axis, y, style, marker in ((ax, e, '-', 'o'), (right, t, '--', 's')):
                axis.plot(x, y, style, marker=marker, color=color, lw=2, ms=4.5)
                for xx, yy, ok in zip(x, y, ref):
                    if not is_8k and not ok:
                        axis.plot(xx, yy, marker=marker, ms=6, mfc='white', mec=color,
                                  mew=1.3, linestyle='none', zorder=5)
        ax.set(xlim=(-3, 103), ylabel='GPU energy (J/batch)',
               xlabel=f'History recomputed (%)\n{title}', xticks=x, xticklabels=tick_labels)
        right.set_ylabel('Mean TTFT (ms)')
        ax.margins(y=.10)
        right.margins(y=.10)
        ax.grid(axis='y', alpha=.2)
        ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0, 1),
                  frameon=False, ncol=len(handles), borderaxespad=0)
        ax.spines['top'].set_visible(False)
        right.spines['top'].set_visible(False)

    footer = fig.add_subplot(grid[2, :])
    footer.axis('off')
    footer.text(.5, .59, 'KV recovery: GPU energy and TTFT vs. recompute ratio\n'
                f'Default: Qwen1.5-MoE-A2.7B-Chat · TP1 · Batch 1 · {args.history // 1024}K history/session · Cold NVMe',
                ha='center', va='bottom', fontsize=14, weight='bold', linespacing=1.4)
    if not is_8k:
        footer.text(.5, .40, '(a): full nine-point retest (jobs 1996–1998). '
                    '(b–d): original + supplemental points collected on different A800s.',
                    ha='center', va='center', fontsize=10)
    handles = [Line2D([], [], color='#333333', marker='o', label='Energy · left axis'),
               Line2D([], [], color='#333333', ls='--', marker='s', label='Mean TTFT · right axis')]
    if not is_8k:
        handles.append(Line2D([], [], color='#333333', ls='none', marker='o', mfc='white',
                              label='First-token mismatch vs. chunked reference'))
    footer.legend(handles=handles, ncol=len(handles), frameon=False, loc='lower center', fontsize=10)
    stem = 'recompute-one-factor-8k' if is_8k else 'recompute-one-factor'
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT / f'{stem}.{ext}', dpi=180)
    print('Baseline (%, J/batch, TTFT ms, reference match):', list(zip(tick_labels, panel_a[base])))


if __name__ == '__main__':
    main()
