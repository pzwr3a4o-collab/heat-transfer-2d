"""共通の計算条件（無次元量、熱拡散率1）。"""
import math
import numpy as np


def initial_temperature(n, case='heating'):
    if n < 2:
        raise ValueError('n must be >= 2')
    x = np.linspace(0, 1, n+1)
    if case == 'heating':
        u = np.zeros((n+1, n+1))
        u[1:-1, 0] = 1.0  # 左辺を加熱、四隅は0
    elif case == 'exact':
        u = np.outer(np.sin(np.pi*x), np.sin(np.pi*x))
        u[[0, -1], :] = 0
        u[:, [0, -1]] = 0
    else:
        raise ValueError('unknown case')
    return u


def time_settings(n, end_time):
    """安定条件を満たすように時間刻みを決定する。"""
    if n < 2 or not math.isfinite(end_time) or end_time <= 0:
        raise ValueError('invalid n or end_time')
    steps = math.ceil(end_time*n*n/0.2)
    dt = end_time/steps
    return steps, dt, dt*n*n


def exact_temperature(n, t):
    return initial_temperature(n, 'exact') * np.exp(-2*np.pi**2*t)


def validate(u, r, steps):
    if u.ndim != 2 or min(u.shape) < 3:
        raise ValueError('requires 2D grid with interior points')
    if not 0 <= r <= 0.25 or steps < 0:
        raise ValueError('requires 0 <= r <= 0.25 and steps >= 0')
