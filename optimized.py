"""改良版：NumPyによる配列演算と参照の交換。"""
from common import validate


def solve(initial, r, steps):
    validate(initial, r, steps)
    old = initial.copy()
    new = old.copy()  # 両配列の境界を固定
    for _ in range(steps):
        new[1:-1, 1:-1] = ((1-4*r)*old[1:-1, 1:-1]
                           + r*(old[1:-1, 2:]+old[1:-1, :-2]
                                +old[2:, 1:-1]+old[:-2, 1:-1]))
        old, new = new, old  # コピーせずに参照を交換
    return old
