"""
Программа 2: Метод Монте-Карло для оценки MISE и сравнения с аналитикой
Для распределения Лапласса и прямоугольного ядра (из курсовой работы)

MISE = ∫ E[f̂(x) - f(x)]² dx = Var + Bias²
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson, quad
from scipy.optimize import minimize_scalar
import time

# Параметры из курсовой работы
LAMBDA = np.sqrt(2)        # параметр Лапласса
B = np.sqrt(3)             # полуширина прямоугольного ядра
R_K = B / 6                # R(K) = ∫K² = √3/6
F2_NORM = 1.0 / (2 * LAMBDA)  # ∫f² = 1/(2√2)

def laplace_pdf(x):
    """Истинная плотность Лапласса"""
    return (1.0 / np.sqrt(2)) * np.exp(-LAMBDA * np.abs(x))

def laplace_rvs(n, seed=None):
    """Генерация выборки из распределения Лапласса"""
    if seed is not None:
        np.random.seed(seed)
    u = np.random.uniform(-0.5, 0.5, n)
    return np.sign(u) * (-1/LAMBDA) * np.log(1 - 2*np.abs(u))

def rectangular_kernel_scaled(u, xi):
    """
    Масштабированное прямоугольное ядро K_ξ(u) = K(u/ξ)/ξ
    Где K(x) = 1/(2√3) при |x| ≤ √3
    """
    threshold = B * xi
    return np.where(np.abs(u) <= threshold, 1.0/(2*B*xi), 0.0)

def kernel_density_estimate(x, sample, xi):
    """
    Ядерная оценка плотности в точке x
    f̂_ξ(x) = (1/n) ∑ K_ξ(x - X_i)
    """
    n = len(sample)
    u = x - sample
    return np.mean(rectangular_kernel_scaled(u, xi))

def kernel_density_estimate_grid(x_grid, sample, xi):
    """Ядерная оценка на сетке точек"""
    n = len(sample)
    estimates = np.zeros_like(x_grid)
    for i, x in enumerate(x_grid):
        u = x - sample
        estimates[i] = np.mean(rectangular_kernel_scaled(u, xi))
    return estimates

def integrated_square_error(sample, xi, x_range=(-5, 5), n_points=300):
    """
    Вычисление ISE = ∫(f̂_ξ(x) - f(x))² dx для одной выборки
    """
    x_grid = np.linspace(x_range[0], x_range[1], n_points)
    true_vals = laplace_pdf(x_grid)
    est_vals = kernel_density_estimate_grid(x_grid, sample, xi)
    return simpson((est_vals - true_vals)**2, x_grid)

def monte_carlo_mise(n_samples, xi, n_replications=100, x_range=(-5, 5)):
    """
    Оценка MISE методом Монте-Карло
    
    Параметры:
    - n_samples: размер каждой выборки
    - xi: параметр сглаживания
    - n_replications: количество репликаций Монте-Карло
    - x_range: диапазон интегрирования
    
    Возвращает:
    - MISE: среднее значение ISE по репликациям
    - std_MISE: стандартная ошибка
    - все значения ISE для анализа
    """
    ise_values = np.zeros(n_replications)
    
    for rep in range(n_replications):
        # Генерируем выборку
        sample = laplace_rvs(n_samples, seed=rep)
        # Вычисляем ISE
        ise_values[rep] = integrated_square_error(sample, xi, x_range)
    
    mise = np.mean(ise_values)
    mise_std = np.std(ise_values) / np.sqrt(n_replications)
    
    return mise, mise_std, ise_values

# ==================== Аналитические формулы (из курсовой работы) ====================

def analytic_bias2(xi):
    """
    Аналитическое значение квадрата смещения: ∫(K_ξ*f - f)² dx
    Приближённая формула для малых ξ (из §10 курсовой)
    """
    # Bias² ≈ (μ₂(K)²·R(f″)/4)·ξ⁴
    # μ₂(K) = 1, R(f″) = √2
    return (np.sqrt(2) / 4) * xi**4

def analytic_var_part(n, xi):
    """
    Дисперсионная часть: ∫Var f̂_ξ(x) dx ≈ R(K)/(nξ)
    """
    return R_K / (n * xi)

def analytic_mise(n, xi):
    """
    Аналитическое значение MISE (асимптотическое разложение)
    """
    return analytic_var_part(n, xi) + analytic_bias2(xi)

def analytic_optimal_xi(n):
    """
    Оптимальный ξ из асимптотики (формула из §10)
    ξ_opt ≈ (√3/(6√2 n))^{1/5}
    """
    return (np.sqrt(3) / (6 * np.sqrt(2) * n)) ** (1/5)

def analytic_minimal_mise(n):
    """
    Минимальное MISE при оптимальном ξ
    """
    xi_opt = analytic_optimal_xi(n)
    return analytic_mise(n, xi_opt)

# ==================== Эксперименты ====================

def experiment_1_convergence_with_n():
    """
    Эксперимент 1: Зависимость MISE от n при фиксированном ξ
    """
    xi_fixed = 0.3  # фиксированный параметр сглаживания
    n_values = [50, 100, 200, 400, 600, 800, 1000]
    
    mise_mc = []
    mise_mc_std = []
    mise_analytic = []
    
    print("1: MISE от n при ξ =", xi_fixed)
    print("-" * 70)
    print(f"{'n':>6} | {'MC MISE':>12} | {'Std Err':>10} | {'Analytic MISE':>14} | {'Ratio':>8}")
    print("-" * 70)
    
    for n in n_values:
        # Монте-Карло оценка
        mise, std, _ = monte_carlo_mise(n, xi_fixed, n_replications=100)
        mise_mc.append(mise)
        mise_mc_std.append(std)
        
        # Аналитическое значение
        ana = analytic_mise(n, xi_fixed)
        mise_analytic.append(ana)
        
        ratio = mise / ana if ana > 0 else 0
        print(f"{n:6d} | {mise:12.6f} | {std:10.6f} | {ana:14.6f} | {ratio:8.4f}")
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(n_values, mise_mc, yerr=mise_mc_std, fmt='bo-', capsize=5,
                label='MC оценка MISE', markersize=8, lw=2)
    ax.plot(n_values, mise_analytic, 'r--', lw=2, label='Аналитическая MISE')
    ax.set_xlabel('Размер выборки $n$', fontsize=12)
    ax.set_ylabel('MISE', fontsize=12)
    ax.set_title(f'MISE vs $n$ при фиксированном $\\xi = {xi_fixed}$', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mc_convergence.png', dpi=150)
    plt.show()
    
    return n_values, mise_mc, mise_analytic

def experiment_2_optimal_xi():
    """
    Эксперимент 2: Поиск оптимального ξ методом Монте-Карло
    """
    n_fixed = 500
    xi_values = np.linspace(0.1, 1.0, 25)
    
    mise_values = []
    mise_stds = []
    
    print("2: Поиск оптимального ξ при n =", n_fixed)
    print("-" * 60)
    print(f"{'ξ':>8} | {'MC MISE':>12} | {'Std Err':>10} | {'Analytic MISE':>14}")
    print("-" * 60)
    
    for xi in xi_values:
        mise, std, _ = monte_carlo_mise(n_fixed, xi, n_replications=80)
        mise_values.append(mise)
        mise_stds.append(std)
        print(f"{xi:8.3f} | {mise:12.6f} | {std:10.6f} | {analytic_mise(n_fixed, xi):14.6f}")
    
    # Находим оптимальный ξ
    idx_opt = np.argmin(mise_values)
    xi_opt_mc = xi_values[idx_opt]
    mise_min_mc = mise_values[idx_opt]
    xi_opt_analytic = analytic_optimal_xi(n_fixed)
    mise_min_analytic = analytic_mise(n_fixed, xi_opt_analytic)
    
    print("-" * 60)
    print(f"МС оптимальный ξ: {xi_opt_mc:.4f}, MISE_min = {mise_min_mc:.6f}")
    print(f"Аналитический ξ_opt: {xi_opt_analytic:.4f}, MISE_min = {mise_min_analytic:.6f}")
    print(f"Относительное отличие: {abs(xi_opt_mc - xi_opt_analytic)/xi_opt_analytic*100:.2f}%")
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.errorbar(xi_values, mise_values, yerr=mise_stds, fmt='bo-', capsize=3,
                label='MC оценка MISE', markersize=6)
    ax.plot(xi_values, [analytic_mise(n_fixed, xi) for xi in xi_values], 
            'r--', lw=2, label='Аналитическая MISE')
    ax.axvline(xi_opt_mc, color='b', ls=':', lw=2, label=f'MC opt: ξ={xi_opt_mc:.3f}')
    ax.axvline(xi_opt_analytic, color='r', ls=':', lw=2, label=f'Аналит. opt: ξ={xi_opt_analytic:.3f}')
    
    ax.set_xlabel('Параметр сглаживания $\\xi$', fontsize=12)
    ax.set_ylabel('MISE', fontsize=12)
    ax.set_title(f'MISE vs $\\xi$ при n = {n_fixed}', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mc_optimal_xi.png', dpi=150)
    plt.show()
    
    return xi_values, mise_values, xi_opt_mc, xi_opt_analytic

def experiment_3_distribution_of_ise():
    """
    Эксперимент 3: Исследование распределения ISE
    """
    n_samples = 500
    xi = analytic_optimal_xi(n_samples)
    n_replications = 500
    
    print(f"3: Распределение ISE при n={n_samples}, ξ={xi:.4f}")
    print("Вычисление...")
    
    ise_values = []
    for rep in range(n_replications):
        sample = laplace_rvs(n_samples, seed=rep)
        ise = integrated_square_error(sample, xi, n_points=200)
        ise_values.append(ise)
    
    ise_values = np.array(ise_values)
    
    print(f"\nСтатистика ISE:")
    print(f"  Среднее (MISE): {np.mean(ise_values):.6f}")
    print(f"  Медиана:        {np.median(ise_values):.6f}")
    print(f"  Стандартное отклонение: {np.std(ise_values):.6f}")
    print(f"  Минимум:        {np.min(ise_values):.6f}")
    print(f"  Максимум:       {np.max(ise_values):.6f}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Гистограмма распределения
    ax1 = axes[0]
    ax1.hist(ise_values, bins=30, density=True, alpha=0.7, color='steelblue', edgecolor='black')
    ax1.axvline(np.mean(ise_values), color='r', ls='--', lw=2, label=f'Среднее = {np.mean(ise_values):.4f}')
    ax1.set_xlabel('ISE')
    ax1.set_ylabel('Плотность')
    ax1.set_title(f'Распределение ISE, n={n_samples}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # QQ-plot vs нормальное распределение
    from scipy import stats
    ax2 = axes[1]
    stats.probplot(ise_values, dist="norm", plot=ax2)
    ax2.set_title('Q-Q plot vs нормальное распределение')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mc_ise_distribution.png', dpi=150)
    plt.show()
    
    return ise_values

def experiment_4_comparison_with_theory():
    """
    Эксперимент 4: Сравнение MC и аналитики при разных n и ξ
    """
    n_values = [100, 200, 500, 1000]
    xi_values = [0.2, 0.3, 0.5, 0.8]
    
    print("4: Полное сравнение MC vs Аналитика")
    print("=" * 80)
    print(f"{'n':>6} | {'ξ':>6} | {'MC MISE':>12} | {'Analytic':>12} | {'Diff %':>10}")
    print("=" * 80)
    
    results = []
    
    for n in n_values:
        for xi in xi_values:
            mise_mc, std, _ = monte_carlo_mise(n, xi, n_replications=50)
            mise_ana = analytic_mise(n, xi)
            diff_percent = 100 * abs(mise_mc - mise_ana) / mise_ana
            
            results.append({
                'n': n, 'xi': xi, 'MC': mise_mc, 'Analytic': mise_ana, 
                'Diff%': diff_percent, 'Std': std
            })
            
            print(f"{n:6d} | {xi:6.2f} | {mise_mc:12.6f} | {mise_ana:12.6f} | {diff_percent:9.2f}%")
    
    return results

# Запуск всех экспериментов
if __name__ == "__main__":
    experiment_1_convergence_with_n()
    
    experiment_2_optimal_xi()
    
    experiment_3_distribution_of_ise()
    
    experiment_4_comparison_with_theory()