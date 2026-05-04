"""
Задание 3.1 — Гистограммная оценка вида x0 ± Δh
f(x) = (1/sqrt(2)) * exp(-sqrt(2)*|x|)

Гистограмма вида: f̂(x0, Δh) = #{X_i ∈ [x0-Δh, x0+Δh)} / (2n·Δh)

ОИСКО аналитически:
  δ̄_n(Δh) = Bias²(Δh) + Var(Δh)

  Bias(x0, Δh) = (K_Δh * f)(x0) - f(x0)
    где K_Δh(u) = 1/(2Δh) * 1_{|u|<=Δh}  — прямоугольное ядро ширины Δh

  Для x0 фиксированного:
    (K_Δh * f)(x0) = 1/(2Δh) * ∫_{x0-Δh}^{x0+Δh} f(t) dt

  Var(x0, Δh) = [f(x0)*(1 - 2Δh*f(x0))] / (2n·Δh)  (приближённо)

  ОИСКО = ∫ [Bias²(x0,Δh) + Var(x0,Δh)] dx0
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import integrate

RNG = np.random.default_rng(42)

lam = np.sqrt(2)
f2  = 1.0 / (2 * lam)   # ||f||^2 = ∫ f²dx = 1/(2√2)

def f_true(x):
    return (1.0 / np.sqrt(2)) * np.exp(-lam * np.abs(x))

def sample_laplace(n):
    u = RNG.uniform(size=n)
    return np.sign(u - 0.5) * np.log(1 - np.abs(2*u - 1)) / (-lam)

# ── Аналитическое смещение в точке x0 ────────────────────────────────────────
def conv_hist(x0, dh):
    """(K_Δh * f)(x0) = 1/(2Δh) ∫_{x0-dh}^{x0+dh} f(t) dt — аналитически."""
    lo, hi = x0 - dh, x0 + dh

    def F(x):
        """Первообразная: ∫_0^x f(t)dt = (1/√2)/√2 * (1 - e^{-√2 x}) для x>0."""
        if x >= 0:
            return 0.5 * (1 - np.exp(-lam * x))
        else:
            return -0.5 * (1 - np.exp(lam * x))

    # ∫_{lo}^{hi} f(t) dt = F(hi) - F(lo)  с учётом нуля (стыковка через ноль)
    if lo >= 0:
        integral = F(hi) - F(lo)
    elif hi <= 0:
        integral = F(hi) - F(lo)
    else:
        # ноль внутри отрезка
        integral = F(hi) + F(-lo)   # симметрия: ∫_{lo}^0 = ∫_0^{-lo}

    return integral / (2 * dh)

def bias_sq_integrand(x0, dh):
    """[bias(x0, Δh)]² в точке x0."""
    return (conv_hist(x0, dh) - f_true(x0))**2

def var_integrand(x0, dh, n):
    """Дисперсия оценки в точке x0 (точная формула для прямоугольника)."""
    # Var f̂(x0) = 1/(n*(2dh)²) * ∫_{x0-dh}^{x0+dh} f(t)dt * (1 - ∫ f dt)
    # ≈ (K_Δh*f)(x0) / (2n·Δh)  при малом Δh
    p = conv_hist(x0, dh) * 2 * dh   # вероятность попасть в окно
    return p * (1 - p) / (n * (2*dh)**2)

def oisko_analytic(dh, n, x_max=8.0):
    """Аналитическое ОИСКО = ∫ [bias² + var] dx0."""
    def integrand(x0):
        return bias_sq_integrand(x0, dh) + var_integrand(x0, dh, n)
    val, _ = integrate.quad(integrand, -x_max, x_max, limit=100)
    return val / f2   # нормируем

# ── Аналитическая оценка плотности (математическое ожидание) ─────────────────
def f_hat_mean(x0, dh):
    """E[f̂(x0, Δh)] = (K_Δh * f)(x0)."""
    return conv_hist(x0, dh)

# ── Параметры ─────────────────────────────────────────────────────────────────
dh_arr   = np.linspace(0.05, 2.5, 60)
ns_list  = [50, 100, 200, 400, 1000]
n_fix    = 400
x_grid   = np.linspace(-5, 5, 400)

# ── Вычисления ────────────────────────────────────────────────────────────────
print("Вычисляю ОИСКО(Δh) для разных n...")
oisko_curves = {}
for n in ns_list:
    oisko_curves[n] = np.array([oisko_analytic(dh, n) for dh in dh_arr])
    print(f"  n={n} ✓  min={oisko_curves[n].min():.4f} при Δh={dh_arr[np.argmin(oisko_curves[n])]:.3f}")

print("Вычисляю оптимальный Δh*(n)...")
ns_range     = np.unique(np.round(np.geomspace(20, 3000, 50)).astype(int))
dh_opt_arr   = []
mise_min_arr = []
for n in ns_range:
    m = np.array([oisko_analytic(dh, n) for dh in dh_arr])
    idx = np.argmin(m)
    dh_opt_arr.append(dh_arr[idx])
    mise_min_arr.append(m[idx])
dh_opt_arr   = np.array(dh_opt_arr)
mise_min_arr = np.array(mise_min_arr)
print("  Готово.")

# Аппроксимация степенного закона для Δh*(n)
log_n   = np.log(ns_range)
log_dh  = np.log(dh_opt_arr)
log_dm  = np.log(mise_min_arr)
c_dh    = np.polyfit(log_n, log_dh, 1)
c_dm    = np.polyfit(log_n, log_dm, 1)
slope_dh = c_dh[0]
slope_dm = c_dm[0]
print(f"  Δh* ~ n^{slope_dh:.3f},  δ̃_min ~ n^{slope_dm:.3f}")

# Одна реализация выборки для иллюстрации
X_demo = sample_laplace(n_fix)
dhs_show = [0.15, 0.35, 0.7, 1.5]

def hist_at_grid(X, dh, x_grid):
    n = len(X)
    return np.array([
        np.sum((X >= xi - dh) & (X < xi + dh)) / (2 * n * dh)
        for xi in x_grid
    ])

# ── Стиль ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Serif', 'font.size': 11,
    'axes.titlesize': 12, 'axes.labelsize': 11,
    'axes.linewidth': 1.2, 'axes.grid': True,
    'grid.linestyle': '--', 'grid.alpha': 0.4,
    'lines.linewidth': 2.0,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'legend.framealpha': 0.9, 'figure.dpi': 150,
})
C = ['#1a6faf', '#c0392b', '#27ae60', '#8e44ad', '#e67e22']

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    r'Гистограммная оценка $\hat{f}(x_0,\Delta h) = \frac{1}{2n\Delta h}'
    r'\,\#\{X_i\in[x_0-\Delta h,\,x_0+\Delta h)\}$',
    fontsize=13, y=1.01
)
ax1, ax2, ax3, ax4 = axes.flat

# ── График 1: оценки f̂ vs f при разных Δh ───────────────────────────────────
for i, dh in enumerate(dhs_show):
    fh_mc   = hist_at_grid(X_demo, dh, x_grid)
    fh_mean = np.array([f_hat_mean(x, dh) for x in x_grid])
    ax1.plot(x_grid, fh_mc,   color=C[i], alpha=0.55, lw=1.5)
    ax1.plot(x_grid, fh_mean, color=C[i], lw=2.2,
             label=f'$\\Delta h={dh}$')
ax1.plot(x_grid, f_true(x_grid), 'k--', lw=2.2, label='$f(x)$ истинная')
ax1.set_xlim(-5, 5); ax1.set_ylim(bottom=0)
ax1.set_xlabel('$x$'); ax1.set_ylabel('$\\hat{f}(x_0,\\Delta h)$')
ax1.set_title(f'Оценки: жирная = $\\mathbb{{E}}\\hat{{f}}$, тонкая = реализация ($n={n_fix}$)')
ax1.legend(fontsize=9, loc='upper right')

# ── График 2: нормир. ОИСКО vs Δh для разных n ───────────────────────────────
for i, n in enumerate(ns_list):
    y   = oisko_curves[n]
    idx = np.argmin(y)
    ax2.plot(dh_arr, y, color=C[i], label=f'$n={n}$')
    ax2.plot(dh_arr[idx], y[idx], 'o', color=C[i], ms=5.5, zorder=5)
ax2.set_xlabel('$\\Delta h$')
ax2.set_ylabel('$\\tilde{\\delta}_n(\\Delta h)$')
ax2.set_title('Нормир. ОИСКО $\\tilde{\\delta}_n(\\Delta h)$')
ax2.legend(fontsize=9)
ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))

# ── График 3: Δh*(n) vs n ────────────────────────────────────────────────────
n_smooth = np.geomspace(ns_range[0], ns_range[-1], 200)
ax3.plot(ns_range, dh_opt_arr, 'o', color=C[0], ms=4.5, label='$\\Delta h^*(n)$')
ax3.plot(n_smooth, np.exp(np.polyval(c_dh, np.log(n_smooth))),
         '-', color=C[1], lw=2,
         label=f'$\\sim n^{{{slope_dh:.2f}}}$')
ax3.set_xscale('log'); ax3.set_yscale('log')
ax3.set_xlabel('$n$'); ax3.set_ylabel('$\\Delta h^*(n)$')
ax3.set_title('Оптимальный параметр $\\Delta h^*(n)$')
ax3.legend(fontsize=10)

# ── График 4: δ̃_min(n) vs n ──────────────────────────────────────────────────
ax4.plot(ns_range, mise_min_arr, 'o', color=C[0], ms=4.5,
         label='$\\tilde{\\delta}_{n,\\min}$')
ax4.plot(n_smooth, np.exp(np.polyval(c_dm, np.log(n_smooth))),
         '-', color=C[1], lw=2,
         label=f'$\\sim n^{{{slope_dm:.2f}}}$')
ax4.set_xscale('log'); ax4.set_yscale('log')
ax4.set_xlabel('$n$'); ax4.set_ylabel('$\\tilde{\\delta}_{n,\\min}$')
ax4.set_title('Нижняя граница погрешности $\\tilde{\\delta}_{n,\\min}$')
ax4.legend(fontsize=10)

for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('./task3_1.png', dpi=180, bbox_inches='tight')
plt.close()
