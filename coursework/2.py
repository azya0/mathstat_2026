"""
Ядерные оценки плотности: распределение Лапласса + прямоугольное ядро
Аналитическое вычисление нормированного ОИСКО (точные формулы, без асимптотики)

f(x) = (1/sqrt(2)) * exp(-sqrt(2)|x|)  — плотность Лапласса
K(x) = 1/(2*sqrt(3)), |x| <= sqrt(3),  0 иначе  — прямоугольное ядро
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.optimize import minimize_scalar

# ── Константы ────────────────────────────────────────────────────────────────
b   = np.sqrt(3)          # полуширина ядра
lam = np.sqrt(2)          # параметр показателя в Лапласс
f2  = 1.0 / (2 * lam)    # ||f||^2 = 1/(2*sqrt(2))
R_K = b / 6              # ||K||^2 = sqrt(3)/6


# ── Аналитические формулы ────────────────────────────────────────────────────

def norm2_Kf(xi):
    """||K_xi * f||^2 — аналитически."""
    alpha = np.sqrt(6) * xi
    ea    = np.exp(-alpha)
    e2a   = np.exp(-2 * alpha)
    sh    = np.sinh(alpha)
    sh2   = np.sinh(2 * alpha)
    c     = b * xi

    I_in  = (c - 2*ea*sh/lam + e2a*(c/2 + sh2/(4*lam))) / (6*xi**2)
    I_out = sh**2 * e2a / (2*lam) / (6*xi**2)
    return I_in + I_out


def inner_Kf_f(xi):
    """<K_xi * f, f> — аналитически."""
    alpha = np.sqrt(6) * xi
    ea    = np.exp(-alpha)
    e2a   = np.exp(-2 * alpha)
    sh    = np.sinh(alpha)
    c     = b * xi
    pref  = 1.0 / (np.sqrt(6) * xi)

    J_in  = pref * ((1 - ea) / lam - ea * (c/2 + (1 - e2a) / (4*lam)))
    J_out = pref * sh * e2a / (2 * lam)
    return J_in + J_out


def bias2(xi):
    """Квадрат смещения ||K_xi*f - f||^2."""
    return norm2_Kf(xi) - 2*inner_Kf_f(xi) + f2


def delta(xi, n):
    """Абсолютное ОИСКО."""
    var_part = (R_K / xi - norm2_Kf(xi)) / n
    return bias2(xi) + var_part


def delta_norm(xi, n):
    """Нормированное ОИСКО = delta / ||f||^2."""
    return delta(xi, n) / f2


# ── Оптимальный xi и минимальное ОИСКО ──────────────────────────────────────

def xi_opt(n):
    res = minimize_scalar(lambda xi: delta(xi, n), bounds=(1e-3, 8.0), method='bounded')
    return res.x

def delta_min_norm(n):
    return delta_norm(xi_opt(n), n)


# ── Вычисление данных ────────────────────────────────────────────────────────

ns_curves = [10, 50, 100]
xi_arr    = np.linspace(0.02, 3.5, 600)

dnorm = {}
for n in ns_curves:
    dnorm[n] = np.array([delta_norm(xi, n) for xi in xi_arr])
    print(f"{n=}")

ns_range = np.unique(np.round(np.geomspace(20, 5000, 70)).astype(int))
xio_arr  = np.array([xi_opt(n) for n in ns_range])
dmin_arr = np.array([delta_min_norm(n) for n in ns_range])


# ── Стиль ────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.subplot.bottom" : 0.086,
    "figure.subplot.top"    : 0.92,
    "figure.subplot.hspace" : 0.285,
    
    'font.family'        : 'DejaVu Serif',
    'font.size'          : 8,
    'axes.titlesize'     : 8,
    'axes.labelsize'     : 8,
    'axes.linewidth'     : 1.2,
    'axes.grid'          : True,
    'grid.linestyle'     : '--',
    'grid.alpha'         : 0.4,
    'lines.linewidth'    : 2.0,
    'xtick.direction'    : 'in',
    'ytick.direction'    : 'in',
    'xtick.minor.visible': True,
    'ytick.minor.visible': True,
    'legend.framealpha'  : 0.9,
    'figure.dpi'         : 150,
})

COLORS = ['#1a6faf', '#c0392b', '#27ae60', '#8e44ad', '#e67e22']

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
ax1, ax2, ax3, ax4 = axes.flat


# ── График 1: δ̃_n(ξ) vs ξ ───────────────────────────────────────────────────
for i, n in enumerate(ns_curves):
    y   = dnorm[n]
    idx = np.argmin(y)
    ax1.plot(xi_arr, y, color=COLORS[i], label=f'$n={n}$')
    ax1.plot(xi_arr[idx], y[idx], 'o', color=COLORS[i], ms=5.5, zorder=5)

ax1.axhline(1.0, color='gray', lw=1.2, ls=':', label='предел $\\xi\\to\\infty$')
ax1.set_xlim(0, 3.5)
ax1.set_ylim(0, 1.65)
ax1.set_xlabel('Параметр сглаживания $\\xi$')
ax1.set_ylabel('$\\tilde{\\delta}_n(\\xi)$')
ax1.set_title('Нормированное ОИСКО $\\tilde{\\delta}_n(\\xi)$')
ax1.legend(fontsize=10, loc='upper right')
ax1.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))


# ── График 2: ξ_opt(n) vs n ─────────────────────────────────────────────────
xi_theor = (np.sqrt(3) / (6*np.sqrt(2)*ns_range))**(1/5)

ax2.plot(ns_range, xio_arr,  color=COLORS[0], lw=2.2, label='Точное $\\xi_{\\rm opt}$')
ax2.plot(ns_range, xi_theor, color=COLORS[1], lw=1.8, ls='--',
         label='Асимптотика $C\\,n^{-1/5}$')

ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('Объём выборки $n$')
ax2.set_ylabel('$\\xi_{\\rm opt}(n)$')
ax2.set_title('Оптимальный параметр сглаживания $\\xi_{\\rm opt}(n)$')
ax2.legend(fontsize=10)
ax2.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f'{int(x):,}'.replace(',', ' ')))


# ── График 3: δ̃_min(n) vs n ─────────────────────────────────────────────────
d_theor = 0.4515 * ns_range**(-4/5)

ax3.plot(ns_range, dmin_arr, color=COLORS[0], lw=2.2, label='Точное $\\tilde{\\delta}_{n,\\min}$')
ax3.plot(ns_range, d_theor,  color=COLORS[1], lw=1.8, ls='--',
         label='Асимптотика $C\\,n^{-4/5}$')

ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_xlabel('Объём выборки $n$')
ax3.set_ylabel('$\\tilde{\\delta}_{n,\\min}$')
ax3.set_title('Нижняя граница погрешности $\\tilde{\\delta}_{n,\\min}$')
ax3.legend(fontsize=10)
ax3.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f'{int(x):,}'.replace(',', ' ')))


# ── График 4: e_n(ξ) vs ξ ───────────────────────────────────────────────────
for i, n in enumerate(ns_curves):
    y   = dnorm[n]
    d_m = np.min(y)
    eff = d_m / y
    idx = np.argmax(eff)
    ax4.plot(xi_arr, eff, color=COLORS[i], label=f'$n={n}$')
    ax4.plot(xi_arr[idx], eff[idx], 'o', color=COLORS[i], ms=5.5, zorder=5)

ax4.axhline(1.0, color='gray', lw=1.2, ls=':')
ax4.set_xlim(0, 3.5)
ax4.set_ylim(0, 1.05)
ax4.set_xlabel('Параметр сглаживания $\\xi$')
ax4.set_ylabel('$e_n(\\xi)$')
ax4.set_title('Эффективность оценки $e_n(\\xi) = \\tilde{\\delta}_{n,\\min}/\\tilde{\\delta}_n(\\xi)$')
ax4.legend(fontsize=10, loc='upper right')
ax4.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))


# ── Финальный вид ────────────────────────────────────────────────────────────
for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
# plt.savefig(out, dpi=180, bbox_inches='tight')
plt.show()
plt.close()