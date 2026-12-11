import numpy as np
import time
import matplotlib.pyplot as plt
from scipy.optimize import newton_krylov
from skfem import MeshLine, ElementLineP1, Basis, LinearForm, asm

# ── 1. Parámetros y Solución Analítica ──
c = 1.0
L = 10.0
n_elems = 2000  # 2000 elementos como pediste
x_fem = np.linspace(-L, L, n_elems + 1)

A = (4 + c**2 - 2*np.sqrt(2*(c**2 + 2))) / (c**2)
def R2_ana(x): return (A + np.tanh(x)**2) / (1 + A * np.tanh(x)**2)
def phi_ana(x): return -np.arctan(np.sqrt(2) * np.tanh(x) / c)
def a_ana(x): return np.sqrt(R2_ana(x)) * np.cos(phi_ana(x))
def b_ana(x): return np.sqrt(R2_ana(x)) * np.sin(phi_ana(x))

# ── 2. Mallado (Mesh) y Espacio de Elementos Finitos ──
malla = MeshLine(x_fem)
basis = Basis(malla, ElementLineP1())
n_dofs = basis.N

# ── 3. Condiciones de Contorno (Dirichlet) ──
left_dofs = np.array([0])
right_dofs = np.array([n_dofs - 1])

a_left, a_right = float(a_ana(-L)), float(a_ana(L))
b_left, b_right = float(b_ana(-L)), float(b_ana(L))

# ── 4. Formulación Débil (Weak Form) ──
@LinearForm
def res_a(v, w):
    a, b = w['a'], w['b']
    da_x = w['a'].grad[0]
    db_x = w['b'].grad[0]
    dv_x = v.grad[0]
    return da_x * dv_x - 2*(1 - a**2 - b**2)*a*v - np.sqrt(2)*c*(1 - a**2 - b**2)*db_x*v

@LinearForm
def res_b(v, w):
    a, b = w['a'], w['b']
    da_x = w['a'].grad[0]
    db_x = w['b'].grad[0]
    dv_x = v.grad[0]
    return db_x * dv_x - 2*(1 - a**2 - b**2)*b*v + np.sqrt(2)*c*(1 - a**2 - b**2)*da_x*v

# ── 5. Función de Residuo Global ──
def residual(U):
    a, b = U[:n_dofs], U[n_dofs:]
    w_dict = {'a': basis.interpolate(a), 'b': basis.interpolate(b)}
    
    R_a = asm(res_a, basis, **w_dict)
    R_b = asm(res_b, basis, **w_dict)
    
    R_a[left_dofs] = a[left_dofs] - a_left
    R_a[right_dofs] = a[right_dofs] - a_right
    R_b[left_dofs] = b[left_dofs] - b_left
    R_b[right_dofs] = b[right_dofs] - b_right
    
    return np.concatenate([R_a, R_b])

# ── 6. Resolución con newton_krylov ──
print("Iniciando resolución FEM (2000 elementos)...")

# Suposición inicial basada en el comportamiento asintótico de la solución
a_guess = 0.577 - 0.259 * (1 / np.cosh(x_fem))**2
b_guess = -0.816 * np.tanh(x_fem)
U0 = np.concatenate([a_guess, b_guess])

start_time = time.time()
# newton_krylov evita calcular el Jacobiano completo, usa iteraciones de Krylov
sol = newton_krylov(residual, U0, f_tol=1e-10, verbose=1)
end_time = time.time()

# ── 7. Resultados ──
U_fem = sol
a_fem = U_fem[:n_dofs]
b_fem = U_fem[n_dofs:]
R2_fem = a_fem**2 + b_fem**2

mse_fem = np.mean((R2_fem - R2_ana(x_fem))**2)

print("\n" + "="*50)
print(f"⏱️ TIEMPO DE CÓMPUTO FEM: {end_time - start_time:.4f} segundos")
print(f"📉 MSE de |u|^2 vs Analítica: {mse_fem:.3e}")
print("="*50)

# Gráfica
plt.figure(figsize=(8, 5))
plt.plot(x_fem, R2_fem, label='FEM (P1)', linewidth=2, color='green')
plt.plot(x_fem, R2_ana(x_fem), '--', label='Analítica', linewidth=2, color='black')
plt.xlabel('x')
plt.ylabel('|u|²')
plt.title('Densidad del Dark Soliton (c=1.0) - FEM (2000 elem)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('comparacion_fem.png', dpi=200)
print("Gráfica guardada como comparacion_fem.png")