from __future__ import annotations

import math
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class ExperimentResult:
    bins: int
    d_n: float


def erlang_sample(lmbda: float, r: int, n: int) -> np.ndarray:
    rate: float = lmbda * r
    uniforms: np.ndarray = np.random.uniform(size=(n, r))
    sample: np.ndarray = -np.log(uniforms).sum(axis=1) / rate
    return sample


def erlang_pdf(x: np.ndarray, lmbda: float, r: int) -> np.ndarray:
    rate: float = lmbda * r
    numerator: np.ndarray = rate * (rate * x) ** (r - 1)
    denominator: int = math.factorial(r - 1)
    return numerator / denominator * np.exp(-rate * x)


def chi_square_distance(sample: np.ndarray, lmbda: float, r: int, bins: int) -> float:
    counts: np.ndarray
    edges: np.ndarray
    counts, edges = np.histogram(sample, bins=bins)

    probabilities: list[float] = []

    for i in range(len(edges) - 1):
        left: float = edges[i]
        right: float = edges[i + 1]
        grid: np.ndarray = np.linspace(left, right, 200)
        pdf_values: np.ndarray = erlang_pdf(grid, lmbda, r)
        probability: float = np.trapezoid(pdf_values, grid)
        probabilities.append(probability)

    probabilities_array: np.ndarray = np.array(probabilities)
    probabilities_array /= probabilities_array.sum()

    expected: np.ndarray = len(sample) * probabilities_array

    d_n: float = np.sum((counts - expected) ** 2 / expected)
    return d_n


def plot_histogram(
    sample: np.ndarray,
    lmbda: float,
    r: int,
    bins_range: tuple[int, int, int],
) -> None:
    bins_values: list[int] = list(range(*bins_range))

    cols: int = 2
    rows: int = (len(bins_values) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))

    axes_array: np.ndarray = np.atleast_1d(axes).flatten()

    x: np.ndarray = np.linspace(0, sample.max(), 1000)
    y: np.ndarray = erlang_pdf(x, lmbda, r)

    for ax, bins in zip(axes_array, bins_values):
        ax.hist(sample, bins=bins, density=True, alpha=0.7)
        ax.plot(x, y, linewidth=2)

        ax.set_title(f"m = {bins}")
        ax.set_xlabel("x")
        ax.set_ylabel("Плотность")
        ax.grid(True)

    for ax in axes_array[len(bins_values):]:
        ax.remove()

    fig.suptitle("Гистограммы распределения Эрланга", fontsize=16)

    plt.tight_layout()
    plt.show()


def plot_d_n(results: list[ExperimentResult]) -> None:
    bins_values: list[int] = [result.bins for result in results]
    d_n_values: list[float] = [result.d_n for result in results]

    plt.figure(figsize=(10, 6))
    plt.plot(bins_values, d_n_values, marker="o")
    plt.title("Зависимость d_n от числа разрядов m")
    plt.xlabel("m")
    plt.ylabel("d_n")
    plt.grid(True)
    plt.show()


def main() -> None:
    np.random.seed(1)

    lmbda: float = 0.5
    r: int = 3
    n: int = 250
    bins_range: tuple[int, int, int] = (10, 36, 5)

    sample: np.ndarray = erlang_sample(lmbda, r, n)

    results: list[ExperimentResult] = []

    for bins in range(*bins_range):
        d_n: float = chi_square_distance(sample, lmbda, r, bins)
        results.append(ExperimentResult(bins=bins, d_n=d_n))

    plot_histogram(sample, lmbda, r, bins_range=bins_range)
    plot_d_n(results)

    for result in results:
        print(f"m = {result.bins}, d_n = {result.d_n:.6f}")


if __name__ == "__main__":
    main()
