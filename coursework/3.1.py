"""
Программа 1: Гистограммы вида x0 ± Δh
Для распределения Лапласса с прямоугольным ядром

Суть метода: в каждой точке x0 строится интервал [x0-Δh, x0+Δh]
и оценка плотности = (количество точек в интервале) / (2Δh·n)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson

# Параметры распределения Лапласса (из курсовой работы)
LAMBDA = np.sqrt(2)  # параметр масштаба

def laplace_pdf(x):
    """Истинная плотность Лапласса f(x) = (1/√2)·exp(-√2|x|)"""
    return (1.0 / np.sqrt(2)) * np.exp(-LAMBDA * np.abs(x))

def generate_laplace_sample(n, seed=42):
    """Генерация выборки из распределения Лапласса методом обратной функции"""
    np.random.seed(seed)
    # Для распределения Лапласса: F^{-1}(u) = (1/λ)·sign(u-0.5)·ln(1-2|u-0.5|)
    u = np.random.uniform(0, 1, n)
    x = np.zeros(n)
    for i, ui in enumerate(u):
        if ui < 0.5:
            x[i] = (1/LAMBDA) * np.log(2 * ui)
        else:
            x[i] = -(1/LAMBDA) * np.log(2 * (1 - ui))
    return x

def histogram_at_point(x0, sample, delta_h, n=None):
    """
    Гистограмма в точке x0: оценка плотности на интервале [x0-Δh, x0+Δh]
    
    Параметры:
    - x0: центр интервала
    - sample: выборка
    - delta_h: полуширина интервала
    - n: размер выборки (если None, берется len(sample))
    
    Возвращает: f̂(x0) = (число точек в интервале) / (2·Δh·n)
    """
    if n is None:
        n = len(sample)
    # Количество точек в интервале [x0-Δh, x0+Δh]
    count = np.sum((sample >= x0 - delta_h) & (sample <= x0 + delta_h))
    return count / (2 * delta_h * n)

def histogram_estimate(sample, x_grid, delta_h):
    """
    Гистограммная оценка плотности на сетке x_grid
    
    Параметры:
    - sample: выборка
    - x_grid: массив точек, где вычисляется оценка
    - delta_h: полуширина интервала
    
    Возвращает: массив оценок плотности в точках x_grid
    """
    n = len(sample)
    estimates = np.zeros_like(x_grid)
    for i, x0 in enumerate(x_grid):
        estimates[i] = histogram_at_point(x0, sample, delta_h, n)
    return estimates

def integrate_square_error(estimates, true_values, x_grid):
    """Вычисление интегральной квадратичной ошибки (ISE)"""
    return simpson((estimates - true_values)**2, x_grid)

def find_optimal_delta_h(sample, n_subsample=500, dh_range=None):
    """
    Поиск оптимального Δh методом кросс-валидации
    
    Параметры:
    - sample: полная выборка
    - n_subsample: размер подвыборки для ускорения
    - dh_range: диапазон Δh для перебора
    
    Возвращает: оптимальное Δh
    """
    if dh_range is None:
        dh_range = np.linspace(0.05, 1.5, 50)
    
    # Используем подвыборку для ускорения
    if len(sample) > n_subsample:
        sample_sub = sample[:n_subsample]
    else:
        sample_sub = sample
    
    n = len(sample_sub)
    x_grid = np.linspace(-4, 4, 200)
    true_vals = laplace_pdf(x_grid)
    
    mse_values = []
    for dh in dh_range:
        est = histogram_estimate(sample_sub, x_grid, dh)
        mse = integrate_square_error(est, true_vals, x_grid)
        mse_values.append(mse)
    
    # Находим минимум
    optimal_idx = np.argmin(mse_values)
    return dh_range[optimal_idx], mse_values

# ==================== Визуализация ====================

def plot_histogram_comparison(n_samples=500):
    """Сравнение гистограмм при разных Δh"""
    
    # Генерируем выборку
    sample = generate_laplace_sample(n_samples)
    x_grid = np.linspace(-4, 4, 300)
    true_pdf = laplace_pdf(x_grid)
    
    # Разные значения Δh
    dh_values = [0.1, 0.3, 0.6, 1.0]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    
    for idx, dh in enumerate(dh_values):
        hist_est = histogram_estimate(sample, x_grid, dh)
        mse = integrate_square_error(hist_est, true_pdf, x_grid)
        
        ax = axes[idx]
        ax.plot(x_grid, true_pdf, 'k-', lw=2.5, label='Истинная плотность $f(x)$')
        ax.fill_between(x_grid, hist_est, alpha=0.4, color='steelblue', label=f'Гистограмма')
        ax.plot(x_grid, hist_est, 'b-', lw=1.5)
        ax.set_title(f'$\\Delta h = {dh}$, ISE = {mse:.4f}')
        ax.set_xlabel('$x$')
        ax.set_ylabel('Плотность')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(f'Гистограммы вида $x_0 \\pm \\Delta h$ для распределения Лапласса, n={n_samples}', 
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig('histogram_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_optimal_delta_h(n_values=[10, 50, 100]):
    """Исследование зависимости оптимального Δh от n"""
    
    optimal_dh = []
    mse_at_optimal = []
    
    for n in n_values:
        sample = generate_laplace_sample(n)
        dh_opt, mse_vals = find_optimal_delta_h(sample, n_subsample=min(400, n))
        optimal_dh.append(dh_opt)
        
        # Вычисляем MSE при оптимальном Δh
        x_grid = np.linspace(-4, 4, 300)
        true_vals = laplace_pdf(x_grid)
        est_opt = histogram_estimate(sample[:min(400, n)], x_grid, dh_opt)
        mse_opt = integrate_square_error(est_opt, true_vals, x_grid)
        mse_at_optimal.append(mse_opt)
        
        print(f"n={n:4d}: Δh_opt = {dh_opt:.4f}, MSE_min = {mse_opt:.6f}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    
    # График 1: Δh_opt(n)
    ax1 = axes[0]
    ax1.plot(n_values, optimal_dh, 'bo-', lw=2, markersize=8)
    ax1.set_xlabel('Размер выборки $n$')
    ax1.set_ylabel('Оптимальный $\\Delta h_{\\text{opt}}$')
    ax1.set_title('Зависимость $\\Delta h_{\\text{opt}}$ от $n$')
    ax1.grid(True, alpha=0.3)
    
    # Теоретическая асимптотика: Δh ∝ n^{-1/3}
    n_theor = np.array(n_values)
    dh_theor = optimal_dh[0] * (n_values[0] / n_theor)**(1/3)
    ax1.plot(n_values, dh_theor, 'r--', lw=1.5, label='$n^{-1/3}$ асимптотика')
    ax1.legend()
    
    # График 2: MSE_min(n)
    ax2 = axes[1]
    ax2.loglog(n_values, mse_at_optimal, 'bs-', lw=2, markersize=8)
    ax2.set_xlabel('Размер выборки $n$')
    ax2.set_ylabel('Минимальное ISE')
    ax2.set_title('Зависимость $\\text{ISE}_{\\min}$ от $n$')
    ax2.grid(True, alpha=0.3)
    
    # Теоретическая скорость: MSE ∝ n^{-2/3}
    mse_theor = mse_at_optimal[0] * (n_values[0] / n_theor)**(2/3)
    ax2.loglog(n_values, mse_theor, 'r--', lw=1.5, label='$n^{-2/3}$ асимптотика')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('optimal_delta_h.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return optimal_dh, mse_at_optimal

# Запуск
if __name__ == "__main__":
    sample = generate_laplace_sample(500)

    print(f"Выборочное среднее: {np.mean(sample):.4f}")
    print(f"Выборочная дисперсия: {np.var(sample):.4f}")
    print(f"Теоретическая дисперсия Лапласса: {2/LAMBDA**2:.4f}")
    
    dh_opt, mse_vals = find_optimal_delta_h(sample)
    print(f"Оптимальное Δh = {dh_opt:.4f}")
    
    plot_histogram_comparison(500)
    plot_optimal_delta_h()
