import torch
import numpy as np
import matplotlib.pyplot as plt
import glob
import time
import os
from architectures import RealPINN, CartesianPINN, PolarPINN, init_soliton
from pde_residuals import pde_residual_real, pde_residual_cartesian, pde_residual_polar
from losses import RealLoss, CartesianLoss, PolarLoss

# ============================================================
# PARÁMETROS GLOBALES
# ============================================================
L = 10.0
N_POINTS = 1200
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS = {
    'real': RealPINN,
    'cartesiano': CartesianPINN,
    'polar': PolarPINN
}
PDES = {
    'real': pde_residual_real,
    'cartesiano': pde_residual_cartesian,
    'polar': pde_residual_polar
}
LOSSES = {
    'real': RealLoss,
    'cartesiano': CartesianLoss,
    'polar': PolarLoss
}


# ==================================================================================================================
# GRÁFICAS DE DIAGNÓSTICO: RESIDUO PDE, SOLUCIÓN PREDICHA, PUNTOS DE TRAINING Y VALIDACIÓN SUPERPUESTOS AL RESIDUO
# ==================================================================================================================
def diagnostic_plot(model, c, mode, save_dir='diagnostic', L=10.0, device=device):
    """
    Genera gráficas de diagnóstico para un modelo entrenado:
      - Residuo de la PDE (log y lineal) con puntos de training/validación evaluados.
      - Solución predicha (Re, Im o R, phi según modo).
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n_train = 1200
    n_val = 300
    np.random.seed(42)
    x_train = np.random.uniform(-L, L, n_train)
    x_val = np.linspace(-L, L, n_val)

    # Obtener dtype del modelo

    model_dtype = next(model.parameters()).dtype
    
    # Tensores para evaluar residuo en puntos específicos (con requires_grad=True)
    x_train_t = torch.tensor(x_train, device=device, dtype=model_dtype, requires_grad=True).view(-1, 1)
    x_val_t = torch.tensor(x_val, device=device, dtype=model_dtype, requires_grad=True).view(-1, 1)
    
    n_plot = 2000
    x_plot = torch.linspace(-L, L, n_plot, device=device, dtype=model_dtype, requires_grad=True).view(-1, 1)
    
    # Función para evaluar residuo sin duplicar código
    def compute_residue(model, x, c, mode):
        if mode == 'cartesiano':
            res = pde_residual_cartesian(model, x, c)
            R_re, R_im = res['re'], res['im']
            return R_re**2 + R_im**2
        else:
            res = pde_residual_polar(model, x, c)
            R_re, R_im = res['re'], res['im']
            return R_re**2 + R_im**2
    
    # Evaluar residuo en malla fina
    residuo_plot = compute_residue(model, x_plot, c, mode).detach().cpu().numpy().flatten()
    x_np = x_plot.detach().cpu().numpy().flatten()
    
    # Evaluar residuo en puntos de training y validación (SIN no_grad)
    residuo_train = compute_residue(model, x_train_t, c, mode).detach().cpu().numpy().flatten()
    residuo_val = compute_residue(model, x_val_t, c, mode).detach().cpu().numpy().flatten()
    
    # Solución predicha (para gráfica)
    with torch.no_grad():
        out = model(x_plot).cpu().numpy()
    if mode == 'cartesiano':
        u_re_np = out[:, 0]
        u_im_np = out[:, 1]
    else:
        R_np = out[:, 0]
        phi_np = out[:, 1]
    
    # ============================================================
    # Gráfica 1: Residuo PDE (log y lineal) con puntos de training/validación
    # ============================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Log
    ax1.semilogy(x_np, residuo_plot, label='Residuo PDE (malla fina)', linewidth=1.5, color='black')
    ax1.scatter(x_train, residuo_train, color='blue', s=10, alpha=0.5, label='Residuo en training')
    ax1.scatter(x_val, residuo_val, color='red', s=15, alpha=0.7, label='Residuo en validación')
    ax1.set_xlabel('x')
    ax1.set_ylabel('Residuo (log scale)')
    ax1.set_title(f'Residuo PDE (log) - c={c:.2f} ({mode})')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Lineal
    ax2.plot(x_np, residuo_plot, label='Residuo PDE (malla fina)', linewidth=1.5, color='black')
    ax2.scatter(x_train, residuo_train, color='blue', s=10, alpha=0.5, label='Residuo en training')
    ax2.scatter(x_val, residuo_val, color='red', s=15, alpha=0.7, label='Residuo en validación')
    ax2.set_xlabel('x')
    ax2.set_ylabel('Residuo (linear scale)')
    ax2.set_title(f'Residuo PDE (lineal) - c={c:.2f} ({mode})')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/residuo_pde_{mode}_c_{c:.2f}.png', dpi=200)
    plt.close()
    
    # ============================================================
    # Gráfica 2: Solución predicha (Re, Im o R, phi)
    # ============================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 4))
    ax1, ax2, ax3 = axes

    if mode == 'cartesiano':
       ax1.plot(x_np, u_re_np, label='Re(u)', linewidth=1.5, color='blue')
       ax1.set_ylabel('Re(u)')
       ax1.set_title('Parte real')

       ax2.plot(x_np, u_im_np, label='Im(u)', linewidth=1.5, color='red')
       ax2.set_ylabel('Im(u)')
       ax2.set_title('Parte imaginaria')

       mod2_np = u_re_np**2 + u_im_np**2
       ax3.plot(x_np, mod2_np, label='|u|²', linewidth=1.5, color='green')
       ax3.set_ylabel('|u|²')
       ax3.set_title('Densidad |u|²')
    else:
       ax1.plot(x_np, R_np, label='R(x)', linewidth=1.5, color='blue')
       ax1.set_ylabel('R')
       ax1.set_title('Amplitud')

       ax2.plot(x_np, phi_np, label='φ(x)', linewidth=1.5, color='red')
       ax2.set_ylabel('φ')
       ax2.set_title('Fase')

       mod2_np = R_np**2
       ax3.plot(x_np, mod2_np, label='|u|² = R²', linewidth=1.5, color='green')
       ax3.set_ylabel('|u|²')
       ax3.set_title('Densidad |u|²')

    for ax in (ax1, ax2, ax3):
       ax.set_xlabel('x')
       ax.grid(True, alpha=0.3)
       ax.legend()

    plt.suptitle(f'Solución predicha - c={c:.2f} ({mode})')
    plt.tight_layout()
    plt.savefig(f'{save_dir}/solucion_{mode}_c_{c:.2f}.png', dpi=200)
    plt.close()
    
    # ============================================================
    # Estadísticas del residuo
    # ============================================================
    print(f"\n===== DIAGNÓSTICO DE RESIDUO PARA c={c:.2f} ({mode}) =====")
    print(f"  Media (malla fina):    {np.mean(residuo_plot):.3e}")
    print(f"  Mediana (malla fina):  {np.median(residuo_plot):.3e}")
    print(f"  Máximo (malla fina):   {np.max(residuo_plot):.3e}")
    print(f"  Mínimo (malla fina):   {np.min(residuo_plot):.3e}")
    print(f"  Desv. est. (malla fina): {np.std(residuo_plot):.3e}")
    idx_max = np.argmax(residuo_plot)
    print(f"  Punto de máximo residuo: x = {x_np[idx_max]:.2f}")
    print(f"  Media en training: {np.mean(residuo_train):.3e}")
    print(f"  Media en validación: {np.mean(residuo_val):.3e}")
    print(f"  Gráficas guardadas en: {save_dir}/")

# ==================================================================================================================
# RESIDUO CRUZADO: COMPARACIÓN ENTRE FORMULACIONES CARTESIANA Y POLAR
# ==================================================================================================================

def plot_cross_residuals(model, c, mode, L=10.0, device=device, save_dir='diagnostic'):
    """
    Calcula y grafica el residuo de la PDE en ambas formulaciones (cartesiana y polar)
    para un modelo entrenado en un modo dado, sin usar la solución analítica.
    - mode: 'cartesiano' o 'polar' (modo de entrenamiento)
    - Genera gráficas de residuo en cartesianas (Re, Im) y en polares (R, phi).
    - Muestra estadísticas de los residuos totales para comparar formulaciones.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n_plot = 2000
    x_plot = torch.linspace(-L, L, n_plot, device=device, requires_grad=True).view(-1, 1)
    x_np = x_plot.detach().cpu().numpy().flatten()
    
    # Evaluar la red SIN no_grad para obtener gradientes
    out = model(x_plot)
    
    # Obtener u_re, u_im y R, phi a partir de la salida de la red
    if mode == 'cartesiano':
        u_re = out[:, 0:1]
        u_im = out[:, 1:2]
        R = torch.sqrt(u_re**2 + u_im**2)
        phi = torch.atan2(u_im, u_re)
    else:  # polar
        R = out[:, 0:1]
        phi = out[:, 1:2]
        u_re = R * torch.cos(phi)
        u_im = R * torch.sin(phi)
    
    # ---- Residuo cartesiano (a partir de u_re, u_im) ----
    du_re = torch.autograd.grad(u_re, x_plot, torch.ones_like(u_re), create_graph=True, retain_graph=True)[0]
    du_im = torch.autograd.grad(u_im, x_plot, torch.ones_like(u_im), create_graph=True, retain_graph=True)[0]
    d2u_re = torch.autograd.grad(du_re, x_plot, torch.ones_like(du_re), create_graph=False, retain_graph=True)[0]
    d2u_im = torch.autograd.grad(du_im, x_plot, torch.ones_like(du_im), create_graph=False, retain_graph=True)[0]
    
    mod2 = u_re**2 + u_im**2
    factor = np.sqrt(2) * c
    R_re_cart = d2u_re + 2*(1 - mod2)*u_re + factor * (1 - mod2) * du_im
    R_im_cart = d2u_im + 2*(1 - mod2)*u_im - factor * (1 - mod2) * du_re
    
    R_re_cart = R_re_cart.detach().cpu().numpy().flatten()
    R_im_cart = R_im_cart.detach().cpu().numpy().flatten()
    residuo_cart_total = R_re_cart**2 + R_im_cart**2
    
    # ---- Residuo polar (a partir de R, phi) ----
    dR = torch.autograd.grad(R, x_plot, torch.ones_like(R), create_graph=True, retain_graph=True)[0]
    dphi = torch.autograd.grad(phi, x_plot, torch.ones_like(phi), create_graph=True, retain_graph=True)[0]
    d2R = torch.autograd.grad(dR, x_plot, torch.ones_like(dR), create_graph=False, retain_graph=True)[0]
    d2phi = torch.autograd.grad(dphi, x_plot, torch.ones_like(dphi), create_graph=False, retain_graph=True)[0]
    
    R2 = R**2
    factor = np.sqrt(2) * c
    R_re_pol = d2R - R * dphi**2 + factor * (1 - R2) * R * dphi + 2 * (1 - R2) * R
    R_im_pol = 2 * dR * dphi + R * d2phi - factor * (1 - R2) * dR
    
    R_re_pol = R_re_pol.detach().cpu().numpy().flatten()
    R_im_pol = R_im_pol.detach().cpu().numpy().flatten()
    residuo_pol_total = R_re_pol**2 + R_im_pol**2
    
    # ---- Residuo de |u|^2 (se puede calcular a partir de la PDE o directamente) ----
    # Aquí usamos la diferencia entre el total de la PDE y el residuo de |u|^2 (que no es exacto)
    # Pero podemos calcular el error en |u|^2 respecto a la analítica si existe, o usar el residuo de la PDE como proxy.
    # Para simplificar, usamos el residuo total de la PDE como proxy.
    # Si se quiere el residuo de |u|^2 exacto, habría que derivar la ecuación para |u|^2.
    # De momento, lo dejamos como opción.
    residuo_mod2 = residuo_cart_total  # placeholder (se puede mejorar)
    
    # ============================================================
    # GRÁFICA: 2x2 subplots (log y lineal)
    # ============================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax1_log, ax2_log, ax1_lin, ax2_lin = axes.flatten()
    
    # ---- Subplot 1: Residuo cartesiano (log) ----
    ax1_log.semilogy(x_np, R_re_cart**2, label='Residuo Re²', linewidth=1.5)
    ax1_log.semilogy(x_np, R_im_cart**2, label='Residuo Im²', linewidth=1.5)
    ax1_log.semilogy(x_np, residuo_cart_total, '--', label='Total', linewidth=2)
    # Añadir medias en la leyenda (usando formato)
    mean_re = np.mean(R_re_cart**2)
    mean_im = np.mean(R_im_cart**2)
    mean_total_cart = np.mean(residuo_cart_total)
    ax1_log.legend(title=f'Medias: Re²={mean_re:.2e}, Im²={mean_im:.2e}, Total={mean_total_cart:.2e}')
    ax1_log.set_xlabel('x')
    ax1_log.set_ylabel('Residuo (log)')
    ax1_log.set_title(f'Residuo cartesiano (entrenamiento: {mode})')
    ax1_log.grid(True, alpha=0.3)
    
    # ---- Subplot 2: Residuo polar (log) ----
    ax2_log.semilogy(x_np, R_re_pol**2, label='Residuo Amplitud (R)', linewidth=1.5)
    ax2_log.semilogy(x_np, R_im_pol**2, label='Residuo Fase (φ)', linewidth=1.5)
    ax2_log.semilogy(x_np, residuo_pol_total, '--', label='Total polar', linewidth=2)
    mean_R = np.mean(R_re_pol**2)
    mean_phi = np.mean(R_im_pol**2)
    mean_total_pol = np.mean(residuo_pol_total)
    ax2_log.legend(title=f'Medias: R={mean_R:.2e}, φ={mean_phi:.2e}, Total={mean_total_pol:.2e}')
    ax2_log.set_xlabel('x')
    ax2_log.set_ylabel('Residuo (log)')
    ax2_log.set_title(f'Residuo polar (entrenamiento: {mode})')
    ax2_log.grid(True, alpha=0.3)
    
    # ---- Subplot 3: Residuo cartesiano (lineal) ----
    ax1_lin.plot(x_np, R_re_cart**2, label='Residuo Re²', linewidth=1.5)
    ax1_lin.plot(x_np, R_im_cart**2, label='Residuo Im²', linewidth=1.5)
    ax1_lin.plot(x_np, residuo_cart_total, '--', label='Total', linewidth=2)
    ax1_lin.legend(title=f'Medias: Re²={mean_re:.2e}, Im²={mean_im:.2e}, Total={mean_total_cart:.2e}')
    ax1_lin.set_xlabel('x')
    ax1_lin.set_ylabel('Residuo (lineal)')
    ax1_lin.set_title(f'Residuo cartesiano (lineal)')
    ax1_lin.grid(True, alpha=0.3)
    
    # ---- Subplot 4: Residuo polar (lineal) ----
    ax2_lin.plot(x_np, R_re_pol**2, label='Residuo Amplitud (R)', linewidth=1.5)
    ax2_lin.plot(x_np, R_im_pol**2, label='Residuo Fase (φ)', linewidth=1.5)
    ax2_lin.plot(x_np, residuo_pol_total, '--', label='Total polar', linewidth=2)
    ax2_lin.legend(title=f'Medias: R={mean_R:.2e}, φ={mean_phi:.2e}, Total={mean_total_pol:.2e}')
    ax2_lin.set_xlabel('x')
    ax2_lin.set_ylabel('Residuo (lineal)')
    ax2_lin.set_title(f'Residuo polar (lineal)')
    ax2_lin.grid(True, alpha=0.3)
    
    plt.suptitle(f'Residuos cruzados - c={c:.2f} (entrenamiento: {mode})', fontsize=16)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f'{save_dir}/cross_residuals_{mode}_c_{c:.2f}.png', dpi=200)
    plt.close()
    
    # ============================================================
    # Estadísticas comparativas (se mantienen igual)
    # ============================================================
    print(f"\n===== RESIDUOS CRUZADOS PARA c={c:.2f} ({mode}) =====")
    print(f"  Media Re²:           {mean_re:.3e}")
    print(f"  Media Im²:           {mean_im:.3e}")
    print(f"  Media total cart:    {mean_total_cart:.3e}")
    print(f"  Media R² (amp):      {mean_R:.3e}")
    print(f"  Media φ² (fase):     {mean_phi:.3e}")
    print(f"  Media total polar:   {mean_total_pol:.3e}")
    if mean_total_cart > 0 and mean_total_pol > 0:
        ratio = mean_total_pol / mean_total_cart
        print(f"  Ratio polar/cartesiano: {ratio:.3f}")
    else:
        print("  No se puede calcular ratio (una media es cero).")
    
    # Guardar estadísticas en archivo de texto (ampliado)
    with open(f'{save_dir}/cross_residuals_stats_{mode}_c_{c:.2f}.txt', 'w', encoding='utf-8') as f:
        f.write(f"Residuos cruzados para c={c:.2f}, modo={mode}\n")
        f.write(f"Media Re²: {mean_re:.3e}\n")
        f.write(f"Media Im²: {mean_im:.3e}\n")
        f.write(f"Media total cartesiano: {mean_total_cart:.3e}\n")
        f.write(f"Media R² (amplitud): {mean_R:.3e}\n")
        f.write(f"Media φ² (fase): {mean_phi:.3e}\n")
        f.write(f"Media total polar: {mean_total_pol:.3e}\n")
        if mean_total_cart > 0 and mean_total_pol > 0:
            f.write(f"Ratio polar/cartesiano: {ratio:.3f}\n")
    
    print(f"  Gráfica de residuos cruzados guardada en {save_dir}/cross_residuals_{mode}_c_{c:.2f}.png")

# ==================================================================================================================
# RESIDUO DE |u|^2 (A PARTIR DE LA EDP)
# ==================================================================================================================

def plot_residue_mod2(model, c, mode, L=10.0, device=device, save_dir='diagnostic'):
    """
    Calcula y grafica el residuo de |u|^2 a partir de la PDE.
    El residuo se define como: R_{|u|^2} = u_re * R_re + u_im * R_im
    (donde R_re, R_im son las partes real e imaginaria del residuo de la PDE).
    Se muestra su promedio en la gráfica y se guardan estadísticas.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n_plot = 2000
    x_plot = torch.linspace(-L, L, n_plot, device=device, requires_grad=True).view(-1, 1)
    x_np = x_plot.detach().cpu().numpy().flatten()
    
    # Evaluar la red SIN no_grad para obtener gradientes
    out = model(x_plot)
    
    # Obtener u_re, u_im y R, phi a partir de la salida de la red
    if mode == 'cartesiano':
        u_re = out[:, 0:1]
        u_im = out[:, 1:2]
        R = torch.sqrt(u_re**2 + u_im**2)
        phi = torch.atan2(u_im, u_re)
    else:  # polar
        R = out[:, 0:1]
        phi = out[:, 1:2]
        u_re = R * torch.cos(phi)
        u_im = R * torch.sin(phi)
    
    # ---- Residuo cartesiano (necesario para R_{|u|^2}) ----
    du_re = torch.autograd.grad(u_re, x_plot, torch.ones_like(u_re), create_graph=True, retain_graph=True)[0]
    du_im = torch.autograd.grad(u_im, x_plot, torch.ones_like(u_im), create_graph=True, retain_graph=True)[0]
    d2u_re = torch.autograd.grad(du_re, x_plot, torch.ones_like(du_re), create_graph=False, retain_graph=True)[0]
    d2u_im = torch.autograd.grad(du_im, x_plot, torch.ones_like(du_im), create_graph=False, retain_graph=True)[0]
    
    mod2 = u_re**2 + u_im**2
    factor = np.sqrt(2) * c
    R_re = d2u_re + 2*(1 - mod2)*u_re + factor * (1 - mod2) * du_im
    R_im = d2u_im + 2*(1 - mod2)*u_im - factor * (1 - mod2) * du_re
    
    # ---- Residuo de |u|^2 (a partir de la PDE) ----
    # R_{|u|^2} = u_re * R_re + u_im * R_im
    residuo_mod2 = (u_re * R_re + u_im * R_im).detach().cpu().numpy().flatten()
    mean_mod2 = np.mean(np.abs(residuo_mod2))
    max_mod2 = np.max(np.abs(residuo_mod2))
    
    # ---- Gráfica ----
    plt.figure(figsize=(8, 5))
    plt.semilogy(x_np, np.abs(residuo_mod2), label=f'Residuo |u|² (media = {mean_mod2:.3e})', linewidth=1.5)
    plt.xlabel('x')
    plt.ylabel('Residuo |u|² (log scale)')
    plt.title(f'Residuo de |u|² - c={c:.2f} (entrenamiento: {mode})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{save_dir}/residuo_mod2_{mode}_c_{c:.2f}.png', dpi=200)
    plt.close()
    
    # ---- También en escala lineal (opcional) ----
    plt.figure(figsize=(8, 5))
    plt.plot(x_np, residuo_mod2, label=f'Residuo |u|² (media = {mean_mod2:.3e})', linewidth=1.5)
    plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel('x')
    plt.ylabel('Residuo |u|² (linear scale)')
    plt.title(f'Residuo de |u|² (lineal) - c={c:.2f} (entrenamiento: {mode})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{save_dir}/residuo_mod2_linear_{mode}_c_{c:.2f}.png', dpi=200)
    plt.close()
    
    # ---- Estadísticas ----
    print(f"\n===== RESIDUO DE |u|² PARA c={c:.2f} ({mode}) =====")
    print(f"  Media: {mean_mod2:.3e}")
    print(f"  Máximo (|·|): {max_mod2:.3e}")
    
    # Guardar en archivo de texto (añadir a cross_residuals_stats o crear uno nuevo)
    with open(f'{save_dir}/residuo_mod2_stats_{mode}_c_{c:.2f}.txt', 'w') as f:
        f.write(f"Residuo de |u|² para c={c:.2f}, modo={mode}\n")
        f.write(f"Media: {mean_mod2:.3e}\n")
        f.write(f"Máximo (|·|): {max_mod2:.3e}\n")
    
    print(f"  Gráfica guardada en {save_dir}/residuo_mod2_{mode}_c_{c:.2f}.png")


# ============================================================
# FUNCIÓN PARA GRAFICAR LA EVOLUCIÓN DE LAS COMPONENTES (FINAL)
# ============================================================
def plot_loss_evolution(history, title, weights=None, save_path=None, show=True):
    """
    Grafica la evolución de las componentes de la pérdida (escala logarítmica).
    Si se proporciona 'weights', grafica weight * component (contribución real).
    """
    epochs = history.get('epoch', [])
    if not epochs:
        print("  Advertencia: No hay datos de épocas para graficar.")
        return

    plt.figure(figsize=(14, 8))
    
    train_keys = [k for k in history.keys() if k != 'epoch' and not k.startswith('val_')]
    val_keys = [k for k in history.keys() if k.startswith('val_')]
    sorted_train = sorted(train_keys)
    sorted_val = sorted(val_keys)
    
    cmap = plt.cm.tab20
    train_colors = [cmap(i % 20) for i in range(len(sorted_train))]
    val_colors = [plt.cm.tab20((i + 10) % 20) for i in range(len(sorted_val))]
    
    for i, key in enumerate(sorted_train):
        values = history[key]
        if len(values) != len(epochs):
            print(f"  Advertencia: Longitud de {key} ({len(values)}) no coincide con epochs ({len(epochs)}). Truncando.")
            values = values[:len(epochs)]
        if weights is not None and key in weights:
            values = [v * weights[key] for v in values]
            label = f"{key} (weighted)"
        else:
            label = key
        plt.semilogy(epochs, values, label=label, linewidth=1.5,
                     color=train_colors[i % len(train_colors)], linestyle='-')
    
    for i, key in enumerate(sorted_val):
        values = history[key]
        if len(values) != len(epochs):
            print(f"  Advertencia: Longitud de {key} ({len(values)}) no coincide con epochs ({len(epochs)}). Truncando.")
            values = values[:len(epochs)]
        base_key = key[4:]
        if weights is not None and base_key in weights:
            values = [v * weights[base_key] for v in values]
            label = f"{key} (weighted)"
        else:
            label = key
        if base_key in sorted_train:
            idx = sorted_train.index(base_key)
            color = train_colors[idx % len(train_colors)]
        else:
            color = val_colors[i % len(val_colors)]
        plt.semilogy(epochs, values, label=label, linewidth=1.5,
                     color=color, linestyle='--', alpha=0.8)
    
    plt.xlabel('Época')
    plt.ylabel('Loss (log scale)')
    plt.title(title)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    if show:
        plt.show()
    plt.close()

# ============================================================
# NUEVA FUNCIÓN PARA GRÁFICAS INTERMEDIAS CADA 1000 ÉPOCAS
# ============================================================
def plot_intermediate(epoch, model, evaluator, history, L, device, mode,
                      save_dir='plots', weights=None, output_dir='.'):
    """Genera y guarda gráficas intermedias cada log_every épocas."""
    save_dir = os.path.join(output_dir, save_dir)
    os.makedirs(save_dir, exist_ok=True)
    
    # Asegurar misma longitud
    min_len = len(history.get('epoch', []))
    for key in list(history.keys()):
        if key != 'epoch' and len(history.get(key, [])) > min_len:
            history[key] = history[key][:min_len]

    # Diccionario de colores fijos para evitar que se intercambien
    fixed_colors = {
        'pde': 'red', 'asy': 'blue', 'bord': 'green', 'sym': 'orange',
        'center': 'purple', 'phase': 'brown', 'phi_deriv': 'pink',
        'inf': 'blue', 'extra': 'orange', 'neumann': 'green',
        'total': 'black', 'total_aux': 'black'
    }
    default_colors = ['tab:cyan', 'tab:olive', 'tab:gray', 'tab:brown']
    color_idx = 0

    def get_color(key):
        nonlocal color_idx
        if key in fixed_colors:
            return fixed_colors[key]
        c = default_colors[color_idx % len(default_colors)]
        color_idx += 1
        return c

    # Identificar las componentes individuales (excluyendo total, epoch, val_*)
    comp_keys = [k for k in history.keys() if k != 'epoch' and not k.startswith('val_') and k != 'total']

    # ============================================================
    # 1. Componentes L_i (SIN ponderar) + L_total_aux + Validación
    # ============================================================
    plt.figure(figsize=(12, 4))
    
    # Calcular L_total_aux (suma de componentes crudas de train)
    L_total_aux = np.zeros_like(history['epoch'], dtype=float)
    for k in comp_keys:
        L_total_aux += np.array(history[k])
        
    if len(history['epoch']) > 1:
        plt.semilogy(history['epoch'], L_total_aux, label='L_total_aux (train)', 
                     color='black', linewidth=2.5, linestyle='-')
    
    # Dibujar componentes individuales de train (continuas)
    for key in comp_keys:
        if len(history.get(key, [])) > 1:
            plt.semilogy(history['epoch'], history[key], label=f'{key} (train)', 
                         color=get_color(key), linewidth=1.5, linestyle='-')
            
    # --- NUEVO: Añadir validación a la primera gráfica ---
    # Calcular val_total_aux (suma de componentes crudas de validación)
    val_L_total_aux = np.zeros_like(history['epoch'], dtype=float)
    for k in comp_keys:
        val_k = f'val_{k}'
        if val_k in history:
            val_L_total_aux += np.array(history[val_k])
            
    if len(history['epoch']) > 1:
        plt.semilogy(history['epoch'], val_L_total_aux, '--', label='val_total_aux', 
                     color='black', linewidth=1.5)
                     
    # Dibujar val_pde (sin ponderar, discontinuo)
    if 'val_pde' in history and len(history['val_pde']) > 1:
        plt.semilogy(history['epoch'], history['val_pde'], '--', label='val_pde', 
                     color=get_color('pde'), linewidth=1.5)
    # -----------------------------------------------------
    
    plt.xlabel('Época')
    plt.ylabel('Loss cruda (log scale)')
    plt.title(f'Componentes L_i (sin ponderar) - epoch {epoch}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/L_i_epoch_{epoch:06d}.png', dpi=150)
    plt.close()
    
    # ============================================================
    # 2. Componentes ponderadas w_i * L_i + Total Real + Validación
    # ============================================================
    plt.figure(figsize=(12, 4))
    
    # Dibujar el total real de entrenamiento (negro, grueso, continuo)
    if 'total' in history and len(history['total']) > 1:
        plt.semilogy(history['epoch'], history['total'], label='total (train)', 
                     linewidth=2.5, color='black', linestyle='-')
        
    # Dibujar val_total (negro, discontinuo)
    if 'val_total' in history and len(history['val_total']) > 1:
        plt.semilogy(history['epoch'], history['val_total'], '--', label='val_total', 
                     linewidth=1.5, color='black')
    
    # Dibujar las componentes ponderadas de entrenamiento (continuas)
    for key in comp_keys:
        if key in weights and len(history.get(key, [])) > 1:
            weighted = [v * weights[key] for v in history[key]]
            plt.semilogy(history['epoch'], weighted, label=f'{key} (w={weights[key]:.1e})', 
                         color=get_color(key), linewidth=1.5, linestyle='-')
                         
    # Dibujar val_pde ponderada (rojo, discontinuo)
    if 'val_pde' in history and 'pde' in weights and len(history['val_pde']) > 1:
        val_pde_weighted = [v * weights['pde'] for v in history['val_pde']]
        plt.semilogy(history['epoch'], val_pde_weighted, '--', label=f'val_pde (w={weights["pde"]:.1e})', 
                     linewidth=1.5, color=get_color('pde'))
    
    plt.xlabel('Época')
    plt.ylabel('Loss ponderada (log scale)')
    plt.title(f'Componentes ponderadas w_i*L_i vs Total - epoch {epoch}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/wL_i_epoch_{epoch:06d}.png', dpi=150)
    plt.close()
    
    # ============================================================
    # 3. Solución evaluada en el dominio
    # ============================================================
    with torch.no_grad():
        x_domain = torch.linspace(-L, L, 500, device=device).view(-1,1)
        out = model(x_domain).cpu().numpy()
        
        plt.figure(figsize=(8,4))
        if mode == 'real':
            plt.plot(x_domain.cpu().numpy(), out[:, 0], label='u', linewidth=2)
        elif mode == 'cartesiano':
            plt.plot(x_domain.cpu().numpy(), out[:, 0], label='Re(u)', linewidth=2)
            plt.plot(x_domain.cpu().numpy(), out[:, 1], label='Im(u)', linewidth=2)
        else:  # polar
            plt.plot(x_domain.cpu().numpy(), out[:, 0], label='R (amplitud)', linewidth=2)
            plt.plot(x_domain.cpu().numpy(), out[:, 1], label='φ (fase)', linewidth=2)
            
        plt.xlabel('x')
        plt.ylabel('u(x) / R, φ')
        plt.title(f'Solución {mode} (epoch {epoch})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/solution_epoch_{epoch:06d}.png', dpi=150)
        plt.close()

# ============================================================
# PRECONDICIONAMIENTO (solo polar)
# ============================================================
def pretrain_dip(model, device, epochs=500):
    """Pre-entrena la red polar con un perfil de pozo para evitar solución trivial."""
    print("  Aplicando pre-entrenamiento de pozo...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.linspace(-L, L, 500, device=device).unsqueeze(1)
    R_target = 1.0 - 0.3 * torch.exp(-x**2)
    phi_target = torch.zeros_like(x)

    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(x)
        R_pred, phi_pred = out[:, 0:1], out[:, 1:2]
        loss = torch.mean((R_pred - R_target)**2 + (phi_pred - phi_target)**2)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 100 == 0:
            print(f"    Pretrain epoch {epoch+1}/{epochs}, loss {loss.item():.3e}")
    print("  Pre-entrenamiento completado.")

# ============================================================
# FUNCIÓN PARA GENERAR PUNTOS DE VALIDACIÓN
# ============================================================
def get_validation_points(L, n_val=300):
    """Genera un conjunto fijo de puntos de validación."""
    x_val = torch.linspace(-L, L, n_val, device=device).view(-1, 1)
    return x_val

# ============================================================
# ENTRENAMIENTO CON UNA SOLA FASE (Adam) Y PESOS FIJOS
# ============================================================
def train_eslabon_one_phase(model, evaluator, c, mode,
                            output_dir='.',
                            max_epochs=20000, lr_adam=1e-3,
                            lr_min=1e-5, patience=1000,
                            log_every=1000,
                            load_from=None,
                            **kwargs):
    """
    Entrena un modelo para un valor c dado usando Adam con early stopping.
    Los pesos de la pérdida son fijos (no se ajustan automáticamente).
    Devuelve el historial de pérdidas (entrenamiento y validación) y el mejor modelo.
    """
    # Generar puntos de validación fijos
    x_val = get_validation_points(L, n_val=300)
    
    # Obtener claves de componentes de la pérdida
    x_dummy = torch.rand(N_POINTS, 1, device=device) * 2 * L - L
    _, _, components_dummy = evaluator.compute_loss(model, x_dummy, c)
    component_keys = list(components_dummy.keys())
    
    # Inicializar historial
    history = {
        'epoch': [],
        'total': [],
        'pde': [],
        'val_total': [],
        'val_pde': []
    }
    for key in component_keys:
        history[key] = []
        history[f'val_{key}'] = []
    
    # Cargar modelo desde semilla si se especifica
    if load_from is not None and os.path.exists(load_from):
        model.load_state_dict(torch.load(load_from, map_location=device))
        print(f"  Modelo cargado desde {load_from}")
    
    # Optimizador Adam
    print(f"  Entrenando con Adam (max {max_epochs} epochs, lr={lr_adam})")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_adam)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                           factor=0.5, patience=patience//2,
                                                           min_lr=lr_min)
    
    best_val_loss = np.inf
    wait = 0
    best_epoch = 0
    best_model_state = None
    start_time = time.time()
    
    # Obtener pesos actuales (fijos) para las gráficas ponderadas
    weights = evaluator.weights
    
    for epoch in range(max_epochs):
        # Entrenamiento
        x_train = torch.rand(N_POINTS, 1, device=device) * 2 * L - L
        optimizer.zero_grad()
        loss, loss_pde, components = evaluator.compute_loss(model, x_train, c)
        loss.backward()
        optimizer.step()
        
        # Evaluación en validación y guardado de historial (cada log_every épocas)
        if epoch % log_every == 0:
            val_loss, val_pde, val_components = evaluator.compute_loss(model, x_val, c)
            
            history['epoch'].append(epoch)
            history['total'].append(loss.item())
            history['pde'].append(loss_pde.item())
            history['val_total'].append(val_loss.item())
            history['val_pde'].append(val_pde.item())
            
            for key in component_keys:
                history[key].append(components.get(key, 0.0))
                history[f'val_{key}'].append(val_components.get(key, 0.0))
            
            # Verificar que la suma de componentes ponderadas coincide con la pérdida total
            sum_components = sum(weights.get(k, 1.0) * components.get(k, 0.0) for k in component_keys)
            if abs(loss.item() - sum_components) > 1e-8:
                print(f"    ¡ADVERTENCIA! Suma de componentes ({sum_components:.3e}) != Loss total ({loss.item():.3e})")
            
            # Imprimir pérdidas
            print(f"    c={c:.2f} | Epoch {epoch} | Loss total: {loss.item():.3e} | PDE: {loss_pde.item():.3e} | Val Loss: {val_loss.item():.3e}")
            print(f"      Componentes: {', '.join([f'{k}: {components.get(k,0.0):.3e}' for k in component_keys])}")
            print(f"      Pesos: {', '.join([f'{k}: {weights.get(k,1.0):.3e}' for k in component_keys])}")
            
            # Early stopping
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                best_epoch = epoch
                wait = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += log_every
                if wait >= patience:
                    print(f"    Early stopping en epoch {epoch} (val_loss no mejora en {patience} épocas)")
                    break
            
            # Reducir LR según val_loss
            scheduler.step(val_loss)
            
            # Gráficas intermedias cada log_every épocas
            plot_intermediate(epoch, model, evaluator, history, L, device, mode,
                  save_dir=f'plots_{mode}_c_{c:.2f}',
                  weights=weights,
                  output_dir=output_dir)   # <--- NUEVO
    
    # Guardar mejor modelo
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        best_model_path = os.path.join(output_dir, f"best_model_{mode}_c_{c:.2f}_epoch{best_epoch}.pth")
        torch.save(model.state_dict(), best_model_path)
        print(f"  Mejor modelo guardado como {best_model_path} (epoch {best_epoch}, val_loss={best_val_loss:.3e})")

        eval_dir = os.path.join(output_dir, f'evaluation_{mode}_c_{c:.2f}')
        diagnostic_plot(model, c, mode, save_dir=eval_dir, L=L, device=device)
        plot_cross_residuals(model, c, mode, save_dir=eval_dir, L=L, device=device)
        plot_residue_mod2(model, c, mode, save_dir=eval_dir, L=L, device=device)
    
    
    
    return history, best_val_loss

# ============================================================
# ENTRENAMIENTO INDIVIDUAL
# ============================================================
def train_single(c, **kwargs):
    mode = 'real' if c == 0.0 else 'polar'
    print(f"\n=== ENTRENAMIENTO INDIVIDUAL: c={c:.2f}, modo={mode} ===")
    
    hidden_layers = kwargs.get('hidden_layers', 4)
    hidden_units = kwargs.get('hidden_units', 50)
    model = MODELS[mode](hidden_layers=hidden_layers, hidden_units=hidden_units).to(device)
    init_soliton(model)
    
    if mode == 'polar':
        pretrain_dip(model, device, epochs=500)
    # ----- NUEVO: Construir pesos según el modo -----
    weights = kwargs.get('weights')
    if mode == 'polar':
        if weights is None:
            weights = {
            'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
            'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
        }
    else:
        # Asegurar que tiene todas las claves necesarias
        default_polar = {
            'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
            'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
        }
        for key in default_polar:
            if key not in weights:
                weights[key] = default_polar[key]
    # Actualizar kwargs para que el evaluador use los pesos corregidos
    kwargs['weights'] = weights
# ----- Fin de la corrección -----
    
    evaluator = LOSSES[mode](PDES[mode], L, device, weights=kwargs.get('weights'))
    history, best_val_loss = train_eslabon_one_phase(model, evaluator, c, mode, **kwargs)
    
    print(f"Entrenamiento completado. Mejor val_loss: {best_val_loss:.3e}")
    return best_val_loss

# ============================================================
# ENTRENAMIENTO EN CADENA (automático, con carga de best_model)
# ============================================================
def train_chain(c_values, force_mode=None, **kwargs):
    print(f"\n=== CADENA DE CONTINUACIÓN: c={c_values}, force_mode={force_mode} ===")
    
    for idx, c in enumerate(c_values):
        if force_mode is not None:
            mode = force_mode
            if mode == 'real' and c != 0.0:
                print(f"  ADVERTENCIA: modo 'real' forzado para c={c:.2f} (no es físico)")
        else:
            mode = 'real' if c == 0.0 else 'polar'
        
        print(f"\n--- Entrenando eslabón c={c:.2f} (modo {mode}) ---")
        
        # <--- NUEVO: pasar arquitectura
        hidden_layers = kwargs.get('hidden_layers', 4)
        hidden_units = kwargs.get('hidden_units', 50)
        model = MODELS[mode](hidden_layers=hidden_layers, hidden_units=hidden_units).to(device)
        init_soliton(model)
        
        # Intentar cargar modelo anterior
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            prev_mode = force_mode if force_mode is not None else ('real' if prev_c == 0.0 else 'polar')
            if prev_mode == mode:
                # <--- NUEVO: patrón glob con _epoch*
                prev_files = glob.glob(f"best_model_{mode}_c_{prev_c:.2f}_epoch*.pth")
                if prev_files:
                    model.load_state_dict(torch.load(prev_files[0], map_location=device))
                    print(f"  Cargado modelo previo de c={prev_c:.2f} ({prev_files[0]})")
                    loaded = True
                else:
                    print(f"  No se encontró modelo previo. Comenzando desde cero.")
            else:
                print(f"  Cambio de representación ({prev_mode} -> {mode}). Comenzando desde cero.")
        
        if not loaded and mode == 'polar':
            pretrain_dip(model, device, epochs=500)
        
        evaluator = LOSSES[mode](PDES[mode], L, device, weights=kwargs.get('weights'))
        history, best_val_loss = train_eslabon_one_phase(model, evaluator, c, mode, **kwargs)
        print(f"Eslabón c={c:.2f} completado. Mejor val_loss: {best_val_loss:.3e}")

# ============================================================
# ENTRENAMIENTO DESDE input.txt (sin interacción manual)
# ============================================================
def train_chain_from_file(c_values, mode, output_dir='.', **kwargs):
    print("\n" + "="*60)
    print(f" ENTRENAMIENTO DESDE input.txt: mode={mode}, c={c_values}")
    print(f" Directorio de salida: {output_dir}")
    print("="*60)

    for idx, c in enumerate(c_values):
        print(f"\n--- Entrenando eslabón {idx+1}/{len(c_values)}: c = {c:.2f} (modo {mode}) ---")
        
        hidden_layers = kwargs.get('hidden_layers', 4)
        hidden_units = kwargs.get('hidden_units', 50)
        model = MODELS[mode](hidden_layers=hidden_layers, hidden_units=hidden_units).to(device)
        init_soliton(model)
        
        # Cargar modelo anterior si existe
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            possible_prev = glob.glob(f"best_model_{mode}_c_{prev_c:.2f}_epoch*.pth")
            possible_prev += glob.glob(os.path.join(output_dir, f"best_model_{mode}_c_{prev_c:.2f}_epoch*.pth"))
            if possible_prev:
                print(f"  Encontrado modelo previo: {possible_prev[0]}")
                model.load_state_dict(torch.load(possible_prev[0], map_location=device))
                print(f"  Modelo cargado desde {possible_prev[0]}.")
                loaded = True
            else:
                print(f"  No se encontró modelo previo para c={prev_c:.2f}. Comenzando desde cero.")
        
        if not loaded and mode == 'polar':
            pretrain_dip(model, device, epochs=500)

            # ----- NUEVO: Construir pesos según el modo (SIEMPRE) -----
        weights = kwargs.get('weights')
        if mode == 'polar':
            if weights is None:
                weights = {
                'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
                'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
            }
            else:
                default_polar = {
                'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
                'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
            }
            for key in default_polar:
                if key not in weights:
                    weights[key] = default_polar[key]
        kwargs['weights'] = weights  # <-- ACTUALIZAR KARGS
    # ----- Fin de la corrección -----
    
        evaluator = LOSSES[mode](PDES[mode], L, device, weights=kwargs.get('weights'))
        print(f"\n  Iniciando entrenamiento para c={c:.2f} (modo {mode})...")
        history, best_val_loss = train_eslabon_one_phase(model, evaluator, c, mode, output_dir=output_dir, **kwargs)
        
        print(f"  Eslabón c={c:.2f} completado. Mejor val_loss: {best_val_loss:.3e}")
    
    print("\n" + "="*60)
    print(" Entrenamiento desde input.txt completado.")
    print("="*60)

# ============================================================
# ENTRENAMIENTO INTERACTIVO (con input() para compatibilidad)
# ============================================================
def train_chain_interactive(c_values, **kwargs):
    print("\n" + "="*60)
    print(" MODO INTERACTIVO: Elige el modo para cada valor de c")
    print(" Opciones: 'real' (solo c=0), 'cartesiano' (c>=0), 'polar' (c>0)")
    print("="*60)

    for idx, c in enumerate(c_values):
        print(f"\n--- Preparando eslabón {idx+1}/{len(c_values)}: c = {c:.2f} ---")
        
        while True:
            if c == 0.0:
                prompt = "  Modo [real/cartesiano] (polar no válido): "
            else:
                prompt = "  Modo [cartesiano/polar] (real no válido): "
            mode = input(prompt).strip().lower()
            
            if mode in ['real', 'cartesiano', 'polar']:
                if c == 0.0 and mode == 'polar':
                    print("  ¡ADVERTENCIA! 'polar' no recomendado para c=0. Elige 'real' o 'cartesiano'.")
                    continue
                if c != 0.0 and mode == 'real':
                    print("  ¡ADVERTENCIA! 'real' solo para c=0. Elige 'cartesiano' o 'polar'.")
                    continue
                break
            else:
                print("  Opción no válida. Introduce 'real', 'cartesiano' o 'polar'.")
        
        print(f"  Usando modo: {mode}")
        
        hidden_layers = kwargs.get('hidden_layers', 4)
        hidden_units = kwargs.get('hidden_units', 50)
        model = MODELS[mode](hidden_layers=hidden_layers, hidden_units=hidden_units).to(device)
        init_soliton(model)
        
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            possible_prev = glob.glob(f"best_model_*_c_{prev_c:.2f}_epoch*.pth")
            if possible_prev:
                print(f"  Encontrado modelo previo: {possible_prev[0]}")
                load_choice = input("  ¿Cargar este modelo para continuar? (s/n): ").strip().lower()
                if load_choice in ['s', 'si', 'yes']:
                    prev_mode = None
                    if 'real' in possible_prev[0]:
                        prev_mode = 'real'
                    elif 'cartesiano' in possible_prev[0]:
                        prev_mode = 'cartesiano'
                    elif 'polar' in possible_prev[0]:
                        prev_mode = 'polar'
                    
                    if prev_mode == mode:
                        model.load_state_dict(torch.load(possible_prev[0], map_location=device))
                        print(f"  Modelo cargado desde {prev_mode}.")
                        loaded = True
                    else:
                        print(f"  Cambio de modo ({prev_mode} -> {mode}). No se puede cargar.")
                else:
                    print("  Comenzando desde cero.")
            else:
                print(f"  No se encontró modelo previo para c={prev_c:.2f}.")
        
        if not loaded and mode == 'polar':
            pretrain_dip(model, device, epochs=500)
        # ----- NUEVO: Construir pesos según el modo (SIEMPRE) -----
            weights = kwargs.get('weights')
            if mode == 'polar':
                if weights is None:
                        weights = {
                        'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
                        'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
                    }
                else:
                        default_polar = {
                        'pde': 1.0, 'asy': 1.0, 'bord': 1.0, 'sym': 1.0,
                        'center': 1.0, 'phase': 1.0, 'phi_deriv': 1.0
                    }
                for key in default_polar:
                        if key not in weights:
                            weights[key] = default_polar[key]
                kwargs['weights'] = weights  # <-- ACTUALIZAR KARGS
            # ----- Fin de la corrección -----
            
                
        evaluator = LOSSES[mode](PDES[mode], L, device, weights=kwargs.get('weights'))
        print(f"\n  Iniciando entrenamiento para c={c:.2f} (modo {mode})...")
        history, best_val_loss = train_eslabon_one_phase(model, evaluator, c, mode, **kwargs)
        
        print(f"  Eslabón c={c:.2f} completado. Mejor val_loss: {best_val_loss:.3e}")
    
    print("\n" + "="*60)
    print(" Cadena interactiva completada.")
    print("="*60)

# ============================================================
# FUNCIÓN PARA LEER PARÁMETROS DE input.txt
# ============================================================
def read_input_file(filename):
    """Lee parámetros del archivo de configuración.
    Ahora es obligatorio especificar la ruta (no hay default).
    """
    if os.path.isabs(filename):
        filepath = filename
    else:
        if os.path.exists(filename):
            filepath = filename
        else:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            filepath = os.path.join(script_dir, filename)

    params = {}

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' not in line:
                continue
            key, val = line.split('=', 1)
            key = key.strip()
            val = val.strip()
            if key == 'c':
                params['c_values'] = [float(val)]
            elif key == 'mode':
                params['mode'] = val.lower()
            elif key == 'max_epochs':
                params['max_epochs'] = int(val)
            elif key == 'log_every':
                params['log_every'] = int(val)
            elif key == 'load_from':
                params['load_from'] = val
            elif key == 'weights':
                 weights_list = list(map(float, val.split()))
                 if len(weights_list) == 6:
                    # Formato cartesiano
                    keys = ['pde', 'inf', 'phase', 'center', 'extra', 'neumann']
                    params['weights'] = {k: w for k, w in zip(keys, weights_list)}
                 elif len(weights_list) == 7:
                      # Formato polar
                      keys = ['pde', 'asy', 'bord', 'sym', 'center', 'phase', 'phi_deriv']
                      params['weights'] = {k: w for k, w in zip(keys, weights_list)}
                 else:
                      raise ValueError(
                          f"La línea 'weights' debe tener 6 valores (cart) o 7 (polar). "
                          f"Recibidos: {len(weights_list)} -> {weights_list}"
                      )
            elif key == 'patience':
                params['patience'] = int(val)
            elif key == 'lr_adam':
                params['lr_adam'] = float(val)
            elif key == 'hidden_layers':
                params['hidden_layers'] = int(val)
            elif key == 'hidden_units':
                params['hidden_units'] = int(val)
            elif key == 'xmin':
                params['xmin'] = float(val)
            elif key == 'xmax':
                params['xmax'] = float(val)
            elif key == 'N_POINTS':
                params['N_POINTS'] = int(val)
            else:
                params[key] = val

    # Validar parámetros obligatorios
    required = ['c_values', 'mode', 'max_epochs', 'log_every', 'patience', 'lr_adam',
                'hidden_layers', 'hidden_units', 'xmin', 'xmax', 'N_POINTS']
    missing = [k for k in required if k not in params]
    if missing:
        raise ValueError(f"Faltan parámetros obligatorios en {filepath}: {missing}")

    # Validar simetría del dominio
    if abs(params['xmin'] + params['xmax']) > 1e-9:
        raise ValueError(f"Se requiere dominio simétrico: xmin = -xmax. "
                         f"Recibido: xmin={params['xmin']}, xmax={params['xmax']}")

    return params

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Entrenamiento de solitones PINN")
    parser.add_argument("input_file", type=str,
                        help="Ruta al archivo de configuración (obligatorio)")
    parser.add_argument("output_dir", type=str,
                        help="Directorio donde se guardarán los resultados (obligatorio)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    params = read_input_file(args.input_file)

    # Actualizar globales L y N_POINTS desde el input
    globals()['L'] = (params['xmax'] - params['xmin']) / 2.0
    globals()['N_POINTS'] = params['N_POINTS']

    c_values = params.pop('c_values', [0.1])
    if isinstance(c_values, (float, int)):
        c_values = [c_values]

    mode = params.pop('mode', None)

    # Quitar xmin/xmax/N_POINTS (ya están aplicados a las globales)
    params.pop('xmin', None)
    params.pop('xmax', None)
    params.pop('N_POINTS', None)

    params['output_dir'] = args.output_dir

    if mode is not None:
        train_chain_from_file(c_values, mode, **params)
    else:
        train_chain_interactive(c_values, **params)