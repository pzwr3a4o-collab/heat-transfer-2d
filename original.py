"""基本版：二重for文と配列コピー。"""
from common import validate


def solve(initial, r, steps):
    validate(initial, r, steps)
    old = initial.copy()
    new = old.copy()
    ny, nx = old.shape
    for _ in range(steps):
        for j in range(1, ny-1):
            for i in range(1, nx-1):
                new[j, i] = ((1-4*r)*old[j, i]
                             + r*(old[j, i+1]+old[j, i-1]
                                  +old[j+1, i]+old[j-1, i]))
        old = new.copy()
    return old
