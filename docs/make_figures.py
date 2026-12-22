# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Figures of the documentation website, drawn from the data files in docs/_static
    run from the repository root:  python docs/make_figures.py      (needs matplotlib)
    performance_backends_light.svg, performance_backends_dark.svg : run time of the backends (performance_backends.csv)
"""
import csv
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_static')
SERIES = ['NumPy', 'Numba, 1 thread', 'Numba, 10 threads + fusion']
THEMES = {'light': {'text': '#191919', 'muted': '#666666', 'grid': '#e3e3e3', 'surface': '#ffffff',
                    'colors': ['#257de0', '#f47230', '#00b894']},
          'dark': {'text': '#efefef', 'muted': '#9c9c9c', 'grid': '#33363b', 'surface': '#131416',
                   'colors': ['#338ced', '#e76624', '#00a888']}}

def performance(theme):
    """run time against the number of qubits, logarithmic time axis (a straight line = exponential growth)"""
    c = THEMES[theme]
    with open(os.path.join(STATIC, 'performance_backends.csv'), newline='') as f:
        rows = list(csv.DictReader(f))
    qubits = [int(r['Qubits']) for r in rows]
    plt.rcParams.update({'font.size': 10.5, 'font.family': 'sans-serif', 'svg.fonttype': 'path', 'svg.hashsalt': 'qsun'})
    fig, ax = plt.subplots(figsize=(7.2, 3.7))
    for name, color in zip(SERIES, c['colors']):
        times = [float(r[name]) for r in rows]
        ax.plot(qubits, times, color=color, lw=2, marker='o', ms=7, mec=c['surface'], mew=1.5, solid_capstyle='round')
        ax.annotate(name, (qubits[-1], times[-1]), xytext=(10, 0), textcoords='offset points', va='center', color=c['text'])
    ax.set_yscale('log')
    ax.set_yticks([0.1, 1, 10], ['0.1 s', '1 s', '10 s'])
    ax.minorticks_off()
    ax.set_xticks(qubits)
    ax.set_xlim(19.7, 26.2)
    ax.set_xlabel('Qubits', color=c['muted'])
    ax.set_title('Run time (logarithmic scale)', loc='left', fontsize=10.5, color=c['muted'])
    ax.grid(axis='y', color=c['grid'], lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=c['muted'], length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.savefig(os.path.join(STATIC, f'performance_backends_{theme}.svg'), transparent=True, bbox_inches='tight',
                metadata={'Date': None})
    plt.close(fig)

if __name__ == '__main__':
    for theme in THEMES:
        performance(theme)
