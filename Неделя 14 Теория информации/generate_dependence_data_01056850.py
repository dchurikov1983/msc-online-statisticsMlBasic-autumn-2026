"""Генерация синтетических данных для двенадцати диаграмм рассеяния."""

import argparse
from pathlib import Path

import numpy as np


def polar_points(radius, angle):
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))


def tilted_disk(rng, n):
    """Диск с плотностью, пропорциональной 1 + 0.6 * (x - y)."""
    chunks = []
    remaining = n
    bound = 1 + 0.6 * np.sqrt(2)
    while remaining:
        size = 2 * remaining
        candidates = polar_points(np.sqrt(rng.random(size)), rng.uniform(0, 2 * np.pi, size))
        x, y = candidates.T
        accepted = candidates[rng.uniform(0, bound, size) < 1 + 0.6 * (x - y)]
        chunk = accepted[:remaining]
        chunks.append(chunk)
        remaining -= len(chunk)
    return np.concatenate(chunks)


def generate_panels(seed=15, n=1000):
    """Возвращает массив формы (12, n, 2) в порядке панелей исходной схемы."""
    if n < 1:
        raise ValueError("В каждой панели должна быть хотя бы одна точка.")
    rng = np.random.default_rng(seed)

    disk = polar_points(np.sqrt(rng.random(n)), rng.uniform(0, 2 * np.pi, n))
    dense_center = polar_points(rng.random(n), rng.uniform(0, 2 * np.pi, n))
    ring = polar_points(rng.normal(3, 0.43, n), rng.uniform(0, 2 * np.pi, n))

    x = rng.uniform(0, 6.25, n)
    line = np.column_stack((x, 2.5 + 1.05 * x + rng.normal(0, 0.52, n)))
    x = rng.uniform(0, 2 * np.pi, n)
    sine = np.column_stack((x, 2.8 + np.sin(x) + rng.normal(0, 0.50, n)))
    cloud = np.column_stack((rng.gamma(3.5, 0.31, n) - 0.25, rng.normal(2.6, 0.55, n)))

    rectangle = np.column_stack((rng.uniform(-2, -1, n), rng.random(n)))
    group = rng.integers(0, 2, n)
    shared_group = np.column_stack((-2 + 2.1 * group + 0.9 * rng.random(n), 0.8 * group + rng.random(n)))

    x = -2 + 2 * rng.integers(0, 2, n) + 0.9 * rng.random(n)
    strips = np.column_stack((x, rng.random(n)))
    four_blocks = -2 + 2 * rng.integers(0, 2, (n, 2)) + 0.9 * rng.random((n, 2))

    x = rng.uniform(0, 6.25, n)
    sign = rng.choice((-1, 1), n)
    cross = np.column_stack((x, 5.5 + 1.05 * sign * (x - 3.125) + rng.normal(0, 0.55, n)))

    return np.stack((
        disk, dense_center, ring, line,
        sine, cloud, rectangle, shared_group,
        strips, four_blocks, cross, tilted_disk(rng, n),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("dependence_panels.csv"))
    args = parser.parse_args()

    panels = generate_panels()
    panel_ids = np.repeat(np.arange(1, 13), panels.shape[1])
    rows = np.column_stack((panel_ids, panels.reshape(-1, 2)))
    np.savetxt(args.output, rows, fmt=("%d", "%.8f", "%.8f"), delimiter=",", header="panel,x,y", comments="")


if __name__ == "__main__":
    main()
