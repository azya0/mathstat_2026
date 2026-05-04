"""
Задание 3.3 — Проекционная оценка плотности (тригонометрический базис)
f(x) = (1/sqrt(2)) * exp(-sqrt(2)*|x|)

Тригонометрический базис на [-T, T]:
  φ_0(x)  = 1/sqrt(2T)
  φ_k(x)  = cos(π k x / T) / sqrt(T),   k = 1, 2, ...
  φ_{-k}(x) = sin(π k x / T) / sqrt(T), k = 1, 2, ...

Оценка: f̂_N(x) = Σ_{k=-N}^{N} ĉ_k φ_k(x),
         ĉ_k = (1/n) Σ_i φ_k(X_i)

ОИСКО аналитически:
  Var часть  = (1/n) Σ_{|k|<=N} [E φ_k(X)² - c_k²]
  Bias² часть = Σ_{|k|>N} c_k²       (усечение ряда)

4 графика:
  1. Оценки f̂_N vs f (при разных N), + сравнение с ядерной при n фиксированном
  2. ОИСКО vs N для разных n (проекционная и ядерная)
  3. Оптимальный N*(n) vs n
  4. Нижняя граница погрешности: сравнение проекционной и ядерной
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
T    = 7.0    # полуинтервал; Лапласс ≈ 0 при |x|>7

def f_true(x):
    return (1.0 / np.sqrt(2)) * np.exp(-lam * np.abs(x))

def sample_laplace(n):
    u = RNG.uniform(size=n)
    return np.sign(u - 0.5) * np.log(1 - np.abs(2*u - 1)) / (-lam)

# ── Тригонометрический базис ──────────────────────────────────────────────────
def phi(x, k, T=T):
    if k == 0:
        return np.ones_like(x) / np.sqrt(2*T)
    elif k > 0:
        return np.cos(np.pi * k * x / T) / np.sqrt(T)
    else:
        return np.sin(np.pi * np.abs(k) * x / T) / np.sqrt(T)

# ── Аналитические коэффициенты Фурье c_k = ∫ f(x) φ_k(x) dx ─────────────────
# f чётная → sin-компоненты (k<0) обнуляются
# c_0 = ∫_{-T}^{T} f(x) / sqrt(2T) dx = (2/sqrt(2T)) * (1-e^{-lam T})/lam
# c_k = ∫_{-T}^{T} f(x) cos(πkx/T)/sqrt(T) dx
#      = (2/sqrt(T*2)) * ∫_0^T e^{-lam x} cos(w x) dx,  w = π k/T
#      = (sqrt(2)/sqrt(T)) * [a(1-e^{-aT}cos(wT)) + w e^{-aT}sin(wT)] / (a²+w²)
def c_k(k, T=T):
    if k < 0:
        return 0.0
    a = lam
    if k == 0:
        return (2 / np.sqrt(2*T)) * (1 - np.exp(-a*T)) / a
    w   = np.pi * k / T
    num = a*(1 - np.exp(-a*T)*np.cos(w*T)) + w*np.exp(-a*T)*np.sin(w*T)
    return (np.sqrt(2) / np.sqrt(T)) * num / (a**2 + w**2)

# ── Проекционная оценка ───────────────────────────────────────────────────────
def proj_estimate(X, N, x_eval, T=T):
    """f̂_N(x) по выборке X."""
    n   = len(X)
    est = np.zeros(len(x_eval))
    for k in range(-N, N+1):
        phi_X = phi(X, k, T)
        c_hat = phi_X.mean()
        est  += c_hat * phi(x_eval, k, T)
    return est

# ── ОИСКО проекционной оценки (аналитически) ─────────────────────────────────
# Предвычислим E[φ_k(X)²] = ∫_{-T}^{T} φ_k²(x) f(x) dx  через квадратуру
x_int = np.linspace(-T, T, 1000)
dx_int = x_int[1] - x_int[0]
ft_int = f_true(x_int)

def E_phi2(k, T=T):
    """E[φ_k(X)²] = ∫ φ_k²(x) f(x) dx."""
    ph2 = phi(x_int, k, T)**2
    return (ph2 * ft_int).sum() * dx_int

# Кэш до N_max
N_MAX = 35
print("Предвычисляю E[φ_k²] и c_k для k=0..N_MAX...")
E_phi2_cache = {k: E_phi2(k) for k in range(-N_MAX, N_MAX+1)}
ck_cache     = {k: c_k(k)    for k in range(-N_MAX, N_MAX+1)}
print("  Готово.")

def oisko_proj(N, n, T=T, N_tail=80):
    """Нормированное ОИСКО проекционной оценки."""
    # Дисперсионная часть
    var_sum = sum(
        (E_phi2_cache.get(k, E_phi2(k)) - ck_cache.get(k, c_k(k))**2)
        for k in range(-N, N+1)
    )
    # Смещение² — хвост ряда: Σ_{|k|>N} c_k²
    bias_sq = sum(
        2 * ck_cache.get(k, c_k(k))**2
        for k in range(N+1, N_tail+1)
    )
    return (var_sum / n + bias_sq) / f2

# ── ОИСКО ядерной оценки из задания 2 ────────────────────────────────────────
def norm2_Kf(xi):
    alpha = np.sqrt(6)*xi; ea=np.exp(-alpha); e2a=np.exp(-2*alpha)
    sh=np.sinh(alpha); sh2=np.sinh(2*alpha); c=b*xi
    return (c-2*ea*sh/lam+e2a*(c/2+sh2/(4*lam)))/(6*xi**2) + sh**2*e2a/(2*lam)/(6*xi**2)

def inner_Kf_f(xi):
    alpha=np.sqrt(6)*xi; ea=np.exp(-alpha); e2a=np.exp(-2*alpha)
    sh=np.sinh(alpha); c=b*xi; p=1/(np.sqrt(6)*xi)
    return p*((1-ea)/lam - ea*(c/2+(1-e2a)/(4*lam))) + p*sh*e2a/(2*lam)

def oisko_kern(xi, n):
    b2=(norm2_Kf(xi)-2*inner_Kf_f(xi)+f2)
    return (b2+(R_K/xi-norm2_Kf(xi))/n)/f2

def oisko_kern_opt(n):
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda xi: oisko_kern(xi, n), bounds=(0.01, 5), method='bounded')
    return res.x, oisko_kern(res.x, n)

# ── Вычисления ────────────────────────────────────────────────────────────────
N_arr   = np.arange(1, N_MAX+1)
n_fix   = 400
ns_list = [100, 200, 400, 1000]

print("ОИСКО_proj vs N для разных n...")
oisko_proj_curves = {}
for n in ns_list:
    oisko_proj_curves[n] = np.array([oisko_proj(N, n) for N in N_arr])
    idx = np.argmin(oisko_proj_curves[n])
    print(f"  n={n}: N*={N_arr[idx]}, δ̃_min={oisko_proj_curves[n][idx]:.4f}")

# ОИСКО ядерной для сравнения (при тех же n)
h_arr_kern = np.linspace(0.05, 2.0, 60)
print("ОИСКО ядерная для сравнения...")
oisko_kern_curves = {}
for n in ns_list:
    oisko_kern_curves[n] = np.array([oisko_kern(h, n) for h in h_arr_kern])

print("N*(n) и δ̃_min(n)...")
ns_range = np.unique(np.round(np.geomspace(20, 3000, 40)).astype(int))
N_opt_arr  = []
dm_proj_arr= []
dm_kern_arr= []
for n in ns_range:
    m = np.array([oisko_proj(N, n) for N in N_arr])
    idx = np.argmin(m)
    N_opt_arr.append(N_arr[idx])
    dm_proj_arr.append(m[idx])
    _, dk = oisko_kern_opt(n)
    dm_kern_arr.append(dk)
    print(f"  n={n}: N*={N_arr[idx]}, δ̃_proj={m[idx]:.4f}, δ̃_kern={dk:.4f}")
N_opt_arr   = np.array(N_opt_arr)
dm_proj_arr = np.array(dm_proj_arr)
dm_kern_arr = np.array(dm_kern_arr)

# Степенные законы
log_n   = np.log(ns_range)
c_N  = np.polyfit(log_n, np.log(N_opt_arr), 1)
c_dp = np.polyfit(log_n, np.log(dm_proj_arr), 1)
c_dk = np.polyfit(log_n, np.log(dm_kern_arr), 1)
print(f"  N* ~ n^{c_N[0]:.3f}")
print(f"  δ̃_proj_min ~ n^{c_dp[0]:.3f}")
print(f"  δ̃_kern_min ~ n^{c_dk[0]:.3f}")

# Реализации для графика 1
X_demo = sample_laplace(n_fix)
Ns_show = [2, 5, 12, 25]
x_plot  = np.linspace(-5, 5, 400)

# Ядерная при оптимальном h для сравнения на графике 1
h_kern_opt, _ = oisko_kern_opt(n_fix)
def kernel_vec(X, h, xg):
    diff = (xg[:,None] - X[None,:]) / h
    return (np.abs(diff) <= b).sum(axis=1) / (len(X)*h*2*b)
fh_kern_demo = kernel_vec(X_demo, h_kern_opt, x_plot)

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
    r'Проекционная оценка (базис Фурье на $[-T,T]$, $T=7$)  '
    r'vs  ядерная оценка (прямоугольное ядро)',
    fontsize=13, y=1.01
)
ax1, ax2, ax3, ax4 = axes.flat

# ── График 1: проекционные оценки + ядерная ──────────────────────────────────
for i, N in enumerate(Ns_show):
    fh = proj_estimate(X_demo, N, x_plot)
    ax1.plot(x_plot, fh, color=C[i], lw=1.8, label=f'Проекц. $N={N}$')
ax1.plot(x_plot, fh_kern_demo, color='gray', lw=1.8, ls='-.',
         label=f'Ядерная $h^*={h_kern_opt:.2f}$')
ax1.plot(x_plot, f_true(x_plot), 'k--', lw=2.2, label='$f(x)$')
ax1.set_xlim(-5, 5); ax1.set_ylim(-0.04, 0.82)
ax1.set_xlabel('$x$'); ax1.set_ylabel('$\\hat{f}(x)$')
ax1.set_title(f'Оценки плотности ($n={n_fix}$, одна реализация)')
ax1.legend(fontsize=8.5, loc='upper right')

# ── График 2: ОИСКО vs N (проекционная) + min ядерной ────────────────────────
for i, n in enumerate(ns_list):
    y   = oisko_proj_curves[n]
    idx = np.argmin(y)
    ax2.plot(N_arr, y, color=C[i], label=f'Проекц. $n={n}$')
    ax2.plot(N_arr[idx], y[idx], 'o', color=C[i], ms=5.5, zorder=5)
    # горизонтальная линия — минимум ядерной при том же n
    dm_k = oisko_kern_curves[n].min()
    ax2.axhline(dm_k, color=C[i], lw=1.2, ls='--', alpha=0.6)
# Подпись для пунктира
ax2.plot([], [], 'k--', lw=1.2, alpha=0.6, label='Мин. ядерной (пунктир)')
ax2.set_xlabel('Число членов $N$')
ax2.set_ylabel('$\\tilde{\\delta}_n(N)$')
ax2.set_title('ОИСКО проекционной vs $N$')
ax2.legend(fontsize=8.5)
ax2.yaxis.set_minor_locator(ticker.AutoMinorLocator(4))

# ── График 3: N*(n) vs n ──────────────────────────────────────────────────────
n_smooth = np.geomspace(ns_range[0], ns_range[-1], 200)
ax3.plot(ns_range, N_opt_arr, 'o', color=C[0], ms=4.5, label='$N^*(n)$')
ax3.plot(n_smooth, np.exp(np.polyval(c_N, np.log(n_smooth))),
         '-', color=C[1], lw=2, label=f'$\\sim n^{{{c_N[0]:.2f}}}$')
ax3.set_xscale('log'); ax3.set_yscale('log')
ax3.set_xlabel('$n$'); ax3.set_ylabel('$N^*(n)$')
ax3.set_title('Оптимальное число членов $N^*(n)$')
ax3.legend(fontsize=10)

# ── График 4: δ̃_min(n): проекционная vs ядерная ───────────────────────────────
ax4.plot(ns_range, dm_proj_arr, 'o-', color=C[0], ms=4.5, lw=1.8,
         label=f'Проекционная ($\\sim n^{{{c_dp[0]:.2f}}}$)')
ax4.plot(ns_range, dm_kern_arr, 's-', color=C[1], ms=4.5, lw=1.8,
         label=f'Ядерная ($\\sim n^{{{c_dk[0]:.2f}}}$)')
ax4.plot(n_smooth, np.exp(np.polyval(c_dp, np.log(n_smooth))),
         '--', color=C[0], lw=1.5, alpha=0.6)
ax4.plot(n_smooth, np.exp(np.polyval(c_dk, np.log(n_smooth))),
         '--', color=C[1], lw=1.5, alpha=0.6)
ax4.set_xscale('log'); ax4.set_yscale('log')
ax4.set_xlabel('$n$'); ax4.set_ylabel('$\\tilde{\\delta}_{n,\\min}$')
ax4.set_title('Нижняя граница: проекционная vs ядерная')
ax4.legend(fontsize=9)

for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('./task3_3.png', dpi=180, bbox_inches='tight')
plt.close()
print("Сохранено: task3_3_projection.png")
