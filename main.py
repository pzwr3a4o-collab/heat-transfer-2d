"""温度分布の時間変化をPNGに保存する。"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import initial_temperature, time_settings
from optimized import solve


def plot_heating(n, output):
    u = initial_temperature(n)
    x = np.linspace(0, 1, n+1)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), layout='constrained')
    for ax, t in zip(axes, [0, .005, .02, .1]):
        v = u
        if t > 0:
            steps, dt, r = time_settings(n, t)
            v = solve(u, r, steps)
        im = ax.contourf(x, x, v, levels=np.linspace(0, 1, 21), cmap='viridis')
        ax.set(title=f't = {t:g}', xlabel='x', ylabel='y', aspect='equal')
    fig.colorbar(im, ax=axes, label='Temperature', shrink=.8)
    fig.suptitle('2D heat diffusion | left boundary heated')
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n', type=int, default=80)
    p.add_argument('--output', type=Path, default=Path('results/temperature.png'))
    args = p.parse_args()
    plot_heating(args.n, args.output)
    print('Saved:', args.output)
