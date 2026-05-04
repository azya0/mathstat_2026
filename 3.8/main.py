import math

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import factorial
from tqdm import tqdm


# Оценка по функции Лаггера
def laguerre_poly(i: int, x: float) -> float:
    coeffs = []
    for j in range(i + 1):
        coeff = ((-1) ** j) * math.comb(i, j) / factorial(j)
        coeffs.append(coeff)
    result = 0.0
    for j, coeff in enumerate(coeffs):
        result += coeff * (x ** j)
    return result


def fi_i(i: int, x: float) -> float:
    return np.exp(-x / 2) * laguerre_poly(i, x)


def compute_coefficients(sample: np.ndarray, N: int, lambda_val: float, r: int) -> np.ndarray:
    n = len(sample)
    coeffs = np.zeros(N + 1)
    for i in range(N + 1):
        sum_val = 0.0
        for x in sample:
            sum_val += fi_i(i, x)
        coeffs[i] = (1 / n) * sum_val
    return coeffs


def estimate_density(x: float, coeffs: np.ndarray) -> float:
    result = 0.0
    for i, c in enumerate(coeffs):
        result += c * fi_i(i, x)
    return result


def isao(sample: np.ndarray, coeffs: np.ndarray, true_pdf) -> float:
    n = len(sample)

    integral: float = 0.0

    for x in sample:
        integral += (estimate_density(x, coeffs) - true_pdf(x)) ** 2
    
    return integral / n


def true_erlang_pdf(x: float, lambda_val: float, r: int) -> float:
    if x < 0:
        return 0.0
    shape = r
    rate = lambda_val * r
    return (rate ** shape) * (x ** (shape - 1)) * np.exp(-rate * x) / factorial(shape - 1)


def main():
    np.random.seed(18252004)
    lambda_val = 0.5
    r = 3
    n = 250
    
    shape = r
    scale = 1 / (lambda_val * r)
    sample = np.random.gamma(shape, scale, n)
    
    N_values = list(range(5, 21))
    isao_values = []
    
    for N in tqdm(N_values):
        coeffs = compute_coefficients(sample, N, lambda_val, r)
        current_isao = isao(sample, coeffs, lambda x: true_erlang_pdf(x, lambda_val, r))
        isao_values.append(current_isao)

    print(*[f"{index}: {value:.6f}" for index, value in zip(N_values, isao_values)], sep='\n')
    
    plt.figure(figsize=(10, 6))
    plt.plot(N_values, isao_values, 'o-', linewidth=2, markersize=8)
    plt.xlabel('N')
    plt.ylabel('ISAO')
    plt.title('ISAO dependence on N for Erlang distribution (lambda=0.5, r=3, n=250)')
    plt.grid(True)
    plt.show()
    

if __name__ == "__main__":
    main()
