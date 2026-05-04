"""
Программа 3: Проекционная оценка плотности вероятности
С использованием ортогонального базиса Эрмита

Для распределения Лапласса f(x) = (1/√2) exp(-√2|x|)
Сравнение только с ядерной оценкой (прямоугольное ядро)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import simpson
from scipy.special import factorial, hermite
import warnings
warnings.filterwarnings('ignore')

# Параметры (из курсовой работы)
LAMBDA = np.sqrt(2)
B = np.sqrt(3)

def laplace_pdf(x):
    """Истинная плотность Лапласса"""
    return (1.0 / np.sqrt(2)) * np.exp(-LAMBDA * np.abs(x))

def laplace_rvs(n, seed=42):
    """Генерация выборки из распределения Лапласса"""
    np.random.seed(seed)
    u = np.random.uniform(-0.5, 0.5, n)
    return np.sign(u) * (-1/LAMBDA) * np.log(1 - 2*np.abs(u))

def kernel_density_estimate(x_grid, sample, xi):
    """Ядерная оценка с прямоугольным ядром (для сравнения)"""
    B = np.sqrt(3)
    n = len(sample)
    estimates = np.zeros_like(x_grid)
    
    for i, x in enumerate(x_grid):
        u = (x - sample) / xi
        kernel_vals = np.where(np.abs(u) <= B, 1.0/(2*B), 0.0) / xi
        estimates[i] = np.mean(kernel_vals)
    
    return estimates


# ============================================================================
# ПРОЕКЦИОННАЯ ОЦЕНКА НА БАЗИСЕ ЭРМИТА
# ============================================================================

class HermiteProjectionEstimator:
    """
    Проекционная оценка плотности на базис Эрмита.
    ψ_j(x) = (2^j j! √π)^{-1/2} H_j(x) e^{-x^2/2}
    f̂_m(x) = ∑_{j=0}^{m} ĉ_j ψ_j(x), где ĉ_j = (1/n) ∑ ψ_j(X_i)
    """
    
    def __init__(self, max_terms=40):
        self.max_terms = max_terms
        self.coefficients = None
        self.selected_terms = None
        self.sample_size = None
        self._hermite_polys = {}
        
    def _get_hermite(self, j):
        if j not in self._hermite_polys:
            self._hermite_polys[j] = hermite(j)
        return self._hermite_polys[j]
    
    def _psi(self, j, x):
        Hj = self._get_hermite(j)
        norm = np.sqrt(np.sqrt(np.pi) * 2**j * factorial(j))
        return Hj(x) * np.exp(-x**2/2) / norm
    
    def _compute_coefficients(self, sample):
        n = len(sample)
        coeffs = np.zeros(self.max_terms)
        for j in range(self.max_terms):
            psi_vals = self._psi(j, sample)
            coeffs[j] = np.mean(psi_vals)
        return coeffs
    
    def _select_terms_by_energy(self, n):
        """Выбор m по энергии коэффициентов (99% энергии)"""
        energy = np.cumsum(self.coefficients**2)
        total_energy = energy[-1]
        threshold_energy = 0.99 * total_energy
        m_candidates = np.where(energy >= threshold_energy)[0]
        
        if len(m_candidates) > 0:
            m = m_candidates[0] + 1
        else:
            m = self.max_terms
        
        m = min(m, int(np.sqrt(n)) + 10)
        m = min(m, self.max_terms)
        return max(m, 2)
    
    def fit(self, sample, selection_method='energy'):
        self.sample_size = len(sample)
        self.coefficients = self._compute_coefficients(sample)
        
        if selection_method == 'energy':
            self.selected_terms = self._select_terms_by_energy(self.sample_size)
        elif selection_method == 'fixed_m':
            self.selected_terms = self.max_terms
        
        return self
    
    def predict(self, x):
        result = np.zeros_like(x)
        x_flat = np.asarray(x)
        
        for j in range(self.selected_terms):
            psi_vals = self._psi(j, x_flat)
            result += self.coefficients[j] * psi_vals
        
        result = np.maximum(result, 0)
        
        # Нормировка
        if len(x) > 10:
            area = simpson(result, x)
            if area > 0:
                result = result / area
        
        return result
    
    def integrated_square_error(self, true_pdf, x_range=(-5, 5), n_points=400):
        x_grid = np.linspace(x_range[0], x_range[1], n_points)
        true_vals = true_pdf(x_grid)
        est_vals = self.predict(x_grid)
        return simpson((est_vals - true_vals)**2, x_grid)


# ============================================================================
# ЭКСПЕРИМЕНТЫ
# ============================================================================

def experiment_projection_vs_kde(n_samples=500):
    """Сравнение проекционной оценки с ядерной оценкой"""
    print("\n" + "=" * 60)
    print(f"Сравнение: Проекционная оценка vs Ядерная оценка (n={n_samples})")
    print("=" * 60)
    
    sample = laplace_rvs(n_samples)
    x_grid = np.linspace(-4, 4, 400)
    true_vals = laplace_pdf(x_grid)
    
    # Ядерная оценка с оптимальным ξ из курсовой
    xi_opt = 0.756 * n_samples**(-0.2)  # ξ_opt ≈ 0.756·n^{-1/5}
    kde_vals = kernel_density_estimate(x_grid, sample, xi_opt)
    kde_ise = simpson((kde_vals - true_vals)**2, x_grid)
    
    # Проекционная оценка
    proj_est = HermiteProjectionEstimator(max_terms=30)
    proj_est.fit(sample, selection_method='energy')
    proj_vals = proj_est.predict(x_grid)
    proj_ise = proj_est.integrated_square_error(laplace_pdf)
    
    print(f"\nЯдерная оценка (ξ={xi_opt:.4f}):      ISE = {kde_ise:.6f}")
    print(f"Проекционная оценка (m={proj_est.selected_terms}): ISE = {proj_ise:.6f}")
    
    if proj_ise < kde_ise:
        print(f"\n→ Проекционная оценка лучше на {(kde_ise-proj_ise)/kde_ise*100:.1f}%")
    else:
        print(f"\n→ Ядерная оценка лучше на {(proj_ise-kde_ise)/proj_ise*100:.1f}%")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    # График 1: Обе оценки
    ax1 = axes[0]
    ax1.plot(x_grid, true_vals, 'k-', lw=2.5, label='Истинная плотность $f(x)$')
    ax1.plot(x_grid, proj_vals, 'g-', lw=2, label=f'Проекционная (m={proj_est.selected_terms})')
    ax1.plot(x_grid, kde_vals, 'r--', lw=1.8, label=f'Ядерная ($\\xi={xi_opt:.3f}$)')
    ax1.set_xlabel('$x$')
    ax1.set_ylabel('Плотность')
    ax1.set_title(f'Сравнение методов, n={n_samples}')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # График 2: Коэффициенты
    ax2 = axes[1]
    j_vals = np.arange(proj_est.selected_terms)
    c_vals = proj_est.coefficients[:proj_est.selected_terms]
    ax2.stem(j_vals, c_vals, basefmt=' ', linefmt='g-', markerfmt='go')
    ax2.axhline(0, color='gray', lw=0.8)
    ax2.set_xlabel('Номер базисной функции $j$')
    ax2.set_ylabel('Коэффициент $\\hat{c}_j$')
    ax2.set_title(f'Коэффициенты разложения (m={proj_est.selected_terms})')
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle('Проекционная оценка плотности (базис Эрмита)', fontsize=12)
    plt.tight_layout()
    plt.savefig('projection_vs_kde.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return proj_est, proj_ise, kde_ise

def experiment_convergence():
    """Сходимость проекционной оценки с ростом выборки"""
    print("\n" + "=" * 60)
    print("Сходимость проекционной оценки с ростом n")
    print("=" * 60)
    
    n_values = [50, 100, 200, 400, 600, 800, 1000]
    ise_values = []
    m_selected = []
    
    for n in n_values:
        sample = laplace_rvs(n, seed=42)
        proj_est = HermiteProjectionEstimator(max_terms=30)
        proj_est.fit(sample, selection_method='energy')
        ise = proj_est.integrated_square_error(laplace_pdf)
        ise_values.append(ise)
        m_selected.append(proj_est.selected_terms)
        print(f"n={n:4d}: m={proj_est.selected_terms:2d}, ISE={ise:.6f}")
    
    # Визуализация
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    
    ax1 = axes[0]
    ax1.plot(n_values, ise_values, 'go-', lw=2, markersize=8)
    ax1.set_xlabel('Размер выборки $n$')
    ax1.set_ylabel('ISE')
    ax1.set_title('Сходимость проекционной оценки')
    ax1.grid(True, alpha=0.3)
    
    # Теоретическая скорость n^{-4/5}
    n_theor = np.array(n_values)
    ise_theor = ise_values[0] * (n_values[0] / n_theor)**(4/5)
    ax1.plot(n_values, ise_theor, 'r--', lw=1.5, label='$n^{-4/5}$ (теория)')
    ax1.legend()
    
    ax2 = axes[1]
    ax2.plot(n_values, m_selected, 'bs-', lw=2, markersize=8)
    ax2.set_xlabel('Размер выборки $n$')
    ax2.set_ylabel('Число членов $m$')
    ax2.set_title('Оптимальное число членов разложения')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('projection_convergence.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return n_values, ise_values, m_selected

def experiment_optimal_m(n_samples=400):
    """Выбор оптимального m"""
    print("\n" + "=" * 60)
    print(f"Выбор оптимального m (n={n_samples})")
    print("=" * 60)
    
    sample = laplace_rvs(n_samples)
    x_grid = np.linspace(-4, 4, 400)
    true_vals = laplace_pdf(x_grid)
    
    m_values = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30]
    ise_values = []
    
    for m in m_values:
        proj_est = HermiteProjectionEstimator(max_terms=m+2)
        proj_est.fit(sample, selection_method='fixed_m')
        ise = proj_est.integrated_square_error(laplace_pdf)
        ise_values.append(ise)
        print(f"m={m:2d}: ISE={ise:.6f}")
    
    optimal_m = m_values[np.argmin(ise_values)]
    min_ise = min(ise_values)
    
    print(f"\nОптимальное m = {optimal_m}, минимальное ISE = {min_ise:.6f}")
    
    # Визуализация
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(m_values, ise_values, 'ro-', lw=2, markersize=7)
    ax.axvline(optimal_m, color='g', ls='--', lw=2, label=f'Оптимум: m={optimal_m}')
    ax.set_xlabel('Число членов разложения $m$')
    ax.set_ylabel('ISE')
    ax.set_title(f'Зависимость ISE от m (n={n_samples})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('projection_optimal_m.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return m_values, ise_values, optimal_m


# ============================================================================
# ЗАПУСК
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ПРОГРАММА 3: ПРОЕКЦИОННАЯ ОЦЕНКА ПЛОТНОСТИ")
    print("Базис: ортонормированные функции Эрмита")
    print("=" * 60)
    
    # Эксперимент 1: Сравнение с ядерной оценкой
    proj_est, proj_ise, kde_ise = experiment_projection_vs_kde(500)
    
    # Эксперимент 2: Сходимость
    experiment_convergence()
    
    # Эксперимент 3: Выбор оптимального m
    experiment_optimal_m(400)
    
    print("\n" + "=" * 60)
    print("ПРОГРАММА 3 ЗАВЕРШЕНА")
    print("=" * 60)