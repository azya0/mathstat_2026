"""
Задание 3.2 — Метод Монте-Карло
f(x) = (1/sqrt(2)) * exp(-sqrt(2)*|x|)

Метод Монте-Карло используется для:
  1. Получения ядерных оценок плотности по выборкам (прямоугольное ядро)
  2. Оценки ОИСКО по M реализациям:
       δ̂(h) = (1/M) Σ_m ∫ [f̂_{n,m}(x) - f(x)]² dx
  3. Сравнения MC-оценки ОИСКО с аналитической формулой (из задания 2)
  4. Демонстрации сходимости и разброса MC-оценки

4 графика:
  1. Пучок реализаций f̂ vs истинная f (при фиксированном h)
  2. ОИСКО(h): MC-оценка ± σ vs аналитика
  3. Сходимость MC-оценки ОИСКО по числу реализаций M
  4. Гистограмма распределения ОИСКО по реализациям
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import integrate

RNG = np.random.default_rng(42)

lam  = np.sqrt(2)
b    = np.sqrt(3)
f2   = 1.0 / (2 * lam)
R_K  = b / 6

def f_true(x):
    return (1.0 / np.sqrt(2)) * np.exp(-lam * np.abs(x))

def sample_laplace(n):
    u = RNG.uniform(size=n)
    return np.sign(u - 0.5) * np.log(1 - np.abs(2*u - 1)) / (-lam)

# ── Прямоугольная ядерная оценка ─────────────────────────────────────────────
def kernel_estimate_vec(X, h, x_eval):
    """f̂_h(x) с прямоугольным ядром K(u) = 1/(2√3) * 1_{|u|<=√3}."""
    n = len(X)
    # X: (n,), x_eval: (m,) → broadcast
    diff = (x_eval[:, None] - X[None, :]) / h   # (m, n)
    inside = (np.abs(diff) <= b).astype(float)
    return inside.sum(axis=1) / (n * h * 2 * b)

# ── Аналитическое ОИСКО из задания 2 (исправленные формулы) ──────────────────
def norm2_Kf(xi):
    alpha = np.sqrt(6) * xi
    ea = np.exp(-alpha); e2a = np.exp(-2*alpha)
    sh = np.sinh(alpha); sh2 = np.sinh(2*alpha)
    c  = b * xi
    I_in  = (c - 2*ea*sh/lam + e2a*(c/2 + sh2/(4*lam))) / (6*xi**2)
    I_out = sh**2 * e2a / (2*lam) / (6*xi**2)
    return I_in + I_out

def inner_Kf_f(xi):
    alpha = np.sqrt(6) * xi
    ea = np.exp(-alpha); e2a = np.exp(-2*alpha)
    sh = np.sinh(alpha); c = b * xi
    pref = 1.0 / (np.sqrt(6) * xi)
    J_in  = pref * ((1-ea)/lam - ea*(c/2 + (1-e2a)/(4*lam)))
    J_out = pref * sh * e2a / (2*lam)
    return J_in + J_out

def delta_analytic_norm(xi, n):
    b2  = norm2_Kf(xi) - 2*inner_Kf_f(xi) + f2
    var = (R_K/xi - norm2_Kf(xi)) / n
    return (b2 + var) / f2

# ── MC-оценка ОИСКО ───────────────────────────────────────────────────────────
def mise_one(h, n, x_grid, dx):
    """Одна реализация квадратичной потери."""
    X  = sample_laplace(n)
    fh = kernel_estimate_vec(X, h, x_grid)
    return np.sum((fh - f_true(x_grid))**2) * dx / f2

def mise_mc_stats(h, n, M, x_grid, dx):
    """MC среднее и σ нормированного ОИСКО."""
    vals = np.array([mise_one(h, n, x_grid, dx) for _ in range(M)])
    return vals.mean(), vals.std(), vals

# ── Параметры ─────────────────────────────────────────────────────────────────
x_grid = np.linspace(-8, 8, 350)
dx     = x_grid[1] - x_grid[0]
h_arr  = np.linspace(0.05, 2.0, 30)
n_fix  = 400
M_main = 300

# ── График 1: пучок реализаций при h* ────────────────────────────────────────
# Находим h* приближённо из аналитики
h_analytic = np.array([delta_analytic_norm(h, n_fix) for h in h_arr])
h_star_idx = np.argmin(h_analytic)
h_star     = h_arr[h_star_idx]
print(f"h* (аналитика, n={n_fix}) = {h_star:.3f}")

N_REAL = 15   # число реализаций для пучка
print(f"Генерирую {N_REAL} реализаций оценки (h*={h_star:.2f})...")
x_grid_plot = np.linspace(-5, 5, 300)
realizations = []
for _ in range(N_REAL):
    X  = sample_laplace(n_fix)
    fh = kernel_estimate_vec(X, h_star, x_grid_plot)
    realizations.append(fh)
realizations = np.array(realizations)

# ── График 2: ОИСКО(h) MC vs аналитика ───────────────────────────────────────
print(f"MC ОИСКО vs h (n={n_fix}, M={M_main})...")
mc_mean, mc_std = [], []
for h in h_arr:
    mu, sd, _ = mise_mc_stats(h, n_fix, M_main, x_grid, dx)
    mc_mean.append(mu); mc_std.append(sd)
    print(f"  h={h:.2f}: δ̃={mu:.4f} ± {sd:.4f}")
mc_mean = np.array(mc_mean); mc_std = np.array(mc_std)

# ── График 3: сходимость по M ─────────────────────────────────────────────────
print(f"Сходимость по M (h={h_star:.2f})...")
M_arr   = np.array([5, 10, 20, 40, 80, 150, 300, 500, 800, 1200])
running_mu, running_se = [], []
# генерируем 1200 реализаций один раз
vals_all = np.array([mise_one(h_star, n_fix, x_grid, dx) for _ in range(1200)])
for M in M_arr:
    v = vals_all[:M]
    running_mu.append(v.mean())
    running_se.append(v.std() / np.sqrt(M))
running_mu = np.array(running_mu)
running_se = np.array(running_se)
analytic_at_hstar = delta_analytic_norm(h_star, n_fix)
print(f"  Аналитика: {analytic_at_hstar:.5f}")
print(f"  MC (M=1200): {running_mu[-1]:.5f}")

# ── График 4: распределение ОИСКО по реализациям ─────────────────────────────
print("Готово.")
dist_vals = vals_all   # 1200 значений

# ── Стиль ─────────────────────────────────────────────────────────────────────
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
    r'Метод Монте-Карло: оценка ОИСКО  '
    r'$\hat{\tilde{\delta}}_n(h) = \frac{1}{M}\sum_{m=1}^{M}'
    r'\frac{\int(\hat{f}_{n,m}-f)^2\,dx}{\int f^2\,dx}$',
    fontsize=13, y=1.01
)
ax1, ax2, ax3, ax4 = axes.flat

# ── График 1: пучок реализаций ────────────────────────────────────────────────
for i, fh in enumerate(realizations):
    ax1.plot(x_grid_plot, fh, color=C[0], alpha=0.25, lw=1.0)
ax1.plot(x_grid_plot, realizations.mean(axis=0),
         color=C[0], lw=2.5, label=f'Среднее по {N_REAL} реализациям')
ax1.plot(x_grid_plot, f_true(x_grid_plot), 'k--', lw=2.2, label='$f(x)$ истинная')
ax1.set_xlim(-5, 5); ax1.set_ylim(bottom=0)
ax1.set_xlabel('$x$'); ax1.set_ylabel('$\\hat{f}_h(x)$')
ax1.set_title(f'Пучок реализаций ($n={n_fix}$, $h^*={h_star:.2f}$, $M={N_REAL}$)')
ax1.legend(fontsize=9)

# ── График 2: ОИСКО(h): MC ± σ vs аналитика ──────────────────────────────────
ax2.fill_between(h_arr, mc_mean - mc_std, mc_mean + mc_std,
                 alpha=0.2, color=C[0], label='$\\pm\\sigma_{\\rm MC}$')
ax2.plot(h_arr, mc_mean,      color=C[0], lw=2.2, label=f'MC ($M={M_main}$)')
ax2.plot(h_arr, h_analytic,   color=C[1], lw=2.0, ls='--', label='Аналитика')
ax2.axvline(h_star, color='gray', ls=':', lw=1.5,
            label=f'$h^*={h_star:.2f}$')
ax2.set_xlabel('$h$'); ax2.set_ylabel('$\\tilde{\\delta}_n(h)$')
ax2.set_title(f'ОИСКО: MC vs аналитика ($n={n_fix}$)')
ax2.legend(fontsize=9)

# ── График 3: сходимость по M ─────────────────────────────────────────────────
ax3.fill_between(M_arr,
                 running_mu - 2*running_se,
                 running_mu + 2*running_se,
                 alpha=0.2, color=C[2], label='$\\pm 2\\sigma/\\sqrt{M}$')
ax3.plot(M_arr, running_mu, 'o-', color=C[2], ms=5, lw=2,
         label=f'$\\hat{{\\tilde{{\\delta}}}}_{{n,M}}(h^*)$')
ax3.axhline(analytic_at_hstar, color=C[1], ls='--', lw=2,
            label=f'Аналитика = {analytic_at_hstar:.4f}')
ax3.set_xscale('log')
ax3.set_xlabel('Число реализаций $M$')
ax3.set_ylabel('$\\hat{\\tilde{\\delta}}_n(h^*)$')
ax3.set_title('Сходимость MC-оценки ОИСКО по $M$')
ax3.legend(fontsize=9)

# ── График 4: распределение ОИСКО ─────────────────────────────────────────────
ax4.hist(dist_vals, bins=45, density=True,
         color=C[3], alpha=0.7, edgecolor='white', lw=0.5)
ax4.axvline(dist_vals.mean(), color=C[1], lw=2.2,
            label=f'MC среднее = {dist_vals.mean():.4f}')
ax4.axvline(analytic_at_hstar, color='k', ls='--', lw=2,
            label=f'Аналитика = {analytic_at_hstar:.4f}')
ax4.axvline(dist_vals.mean() + dist_vals.std(), color=C[1],
            lw=1.2, ls=':')
ax4.axvline(dist_vals.mean() - dist_vals.std(), color=C[1],
            lw=1.2, ls=':', label=f'$\\pm\\sigma={dist_vals.std():.4f}$')
ax4.set_xlabel('$\\tilde{\\delta}_n(h^*)$')
ax4.set_ylabel('Плотность')
ax4.set_title(f'Распределение ОИСКО по $M=1200$ реализациям')
ax4.legend(fontsize=9)

for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('./task3_2.png', dpi=180, bbox_inches='tight')
plt.close()
