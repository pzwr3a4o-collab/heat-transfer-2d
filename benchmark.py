"""実行速度の比較と解析解による精度検証。"""
import argparse
import csv
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import initial_temperature, exact_temperature, time_settings
import original
import optimized


def measure(solver, u, r, steps, repeats):
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = solver(u, r, steps)
        times.append(perf_counter()-start)
    return statistics.median(times), result


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out, repeats):
    out.mkdir(parents=True, exist_ok=True)
    speed = []
    r, steps = .2, 100
    for n in (20, 50, 100, 200):
        u = initial_temperature(n)
        original.solve(u, r, 1)  # ウォームアップ
        optimized.solve(u, r, 1)
        t1, a = measure(original.solve, u, r, steps, repeats)
        t2, b = measure(optimized.solve, u, r, steps, repeats)
        diff = float(np.max(np.abs(a-b)))
        np.testing.assert_allclose(a, b, atol=1e-14, rtol=1e-12)
        speed.append(dict(n=n, steps=steps, dt=r/n**2, original_s=t1, optimized_s=t2, speedup=t1/t2, max_difference=diff))
        print('speed:', speed[-1], flush=True)
    accuracy = []
    previous = None
    for n in (20, 40, 80, 160):
        steps, dt, r = time_settings(n, .02)
        v = optimized.solve(initial_temperature(n, 'exact'), r, steps)
        err = v-exact_temperature(n, .02)
        rmse = float(np.sqrt(np.mean(err[1:-1, 1:-1]**2)))
        order = '' if previous is None else float(np.log2(previous/rmse))
        accuracy.append(dict(n=n, steps=steps, dt=dt, end_time=.02, rmse=rmse, max_error=float(np.max(np.abs(err))), order=order))
        previous = rmse
        print('accuracy:', accuracy[-1], flush=True)
    write_csv(out/'speed.csv', speed)
    write_csv(out/'accuracy.csv', accuracy)
    (out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, matplotlib=matplotlib.__version__, platform=platform.platform(), processor=platform.processor(), repetitions=repeats, timing='median; includes solver allocation; excludes plotting and warmup'), indent=2), encoding='utf-8')
    fig, ax = plt.subplots(figsize=(6.5, 4), layout='constrained')
    n = [s['n'] for s in speed]
    ax.loglog(n, [s['original_s'] for s in speed], 'o-', label='Python loops')
    ax.loglog(n, [s['optimized_s'] for s in speed], 's-', label='NumPy + swap')
    ax.set(xticks=n, xlabel='Subdivisions per side (N)', ylabel='Runtime [s]', title='Runtime comparison | 100 steps')
    ax.set_xticklabels([str(i) for i in n]); ax.grid(True, which='both', alpha=.25); ax.legend()
    fig.savefig(out/'speed.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 4), layout='constrained')
    n = np.array([s['n'] for s in accuracy]); err = np.array([s['rmse'] for s in accuracy])
    ax.loglog(n, err, 'o-', label='Measured RMSE')
    ax.loglog(n, err[0]*(n[0]/n)**2, '--', label='Reference: N^-2')
    ax.set(xticks=n, xlabel='Subdivisions per side (N)', ylabel='RMSE', title='Grid convergence | t = 0.02')
    ax.set_xticklabels([str(i) for i in n]); ax.grid(True, which='both', alpha=.25); ax.legend()
    fig.savefig(out/'accuracy.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results'))
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1:
        p.error('--repeats must be >= 1')
    run(args.output, args.repeats)
