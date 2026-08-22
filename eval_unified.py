import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from architectures import RealPINN, CartesianPINN, PolarPINN

L = 10.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# SOLUCIONES ANALÍTICAS
# ============================================================
def analytical_real(x):
    """Solución real para c=0: u = tanh(x)"""
    return np.tanh(x), np.tanh(x)**2

def analytical_cartesian(x, c):
    """Solución cartesiana: u = R e^{-i phi}, devuelve (Re, Im, |u|^2)"""
    if c == 0:
        u = np.tanh(x)
        return u, np.zeros_like(u), u**2
    else:
        A = (4 + c**2 - 2*np.sqrt(2*(c**2 + 2))) / (c**2)
        if A < 0:
            A = 0.0
        tanh2 = np.tanh(x)**2
        R = np.sqrt((A + tanh2) / (1 + A * tanh2))
        phi = -np.arctan2(np.sqrt(2) * np.tanh(x), c)
        u = R * (np.cos(phi) + 1j * np.sin(phi))
        return np.real(u), np.imag(u), R**2

def analytical_polar(x, c):
    """Solución polar: (R, phi) para c>0 (c=0 también funciona con cuidado)"""
    if c == 0:
        R = np.abs(np.tanh(x))
        phi = np.angle(np.tanh(x))   # 0 o pi según el signo
        return R, phi
    else:
        A = (4 + c**2 - 2*np.sqrt(2*(c**2 + 2))) / (c**2)
        if A < 0:
            A = 0.0
        tanh2 = np.tanh(x)**2
        R = np.sqrt((A + tanh2) / (1 + A * tanh2))
        phi = -np.arctan2(np.sqrt(2) * np.tanh(x), c)
        return R, phi

# ============================================================
# FUNCIÓN PRINCIPAL DE EVALUACIÓN
# ============================================================
def evaluate_model(model_path, modo=None, c=None, show_plots=True, save_plots=True):
    """
    Evalúa un modelo guardado y genera gráficas comparativas.
    
    Parámetros:
        model_path: ruta al archivo .pth
        modo: 'real', 'cartesiano' o 'polar'. Si es None, se infiere del nombre.
        c: valor de c. Si es None, se infiere del nombre.
        show_plots: si True, muestra las figuras en pantalla.
        save_plots: si True, guarda las figuras como PNG.
    """
    # Inferir modo y c si no se proporcionan
    if modo is None:
        if 'real' in model_path:
            modo = 'real'
        elif 'cartesiano' in model_path:
            modo = 'cartesiano'
        elif 'polar' in model_path:
            modo = 'polar'
        else:
            raise ValueError("No se pudo inferir el modo del nombre del archivo. "
                             "Especifica 'modo' manualmente.")
    
    if c is None:
        # Buscar 'c_XX' en el nombre
        import re
        match = re.search(r'c_([\d.]+)', model_path)
        if match:
            c = float(match.group(1))
        else:
            raise ValueError("No se pudo inferir 'c' del nombre del archivo. "
                             "Especifica 'c' manualmente.")

    print(f"\n===== EVALUANDO: modo={modo}, c={c:.2f} =====")
    print(f"  Archivo: {model_path}")

    # Cargar modelo
    if modo == 'real':
        model = RealPINN().to(device)
    elif modo == 'cartesiano':
        model = CartesianPINN().to(device)
    elif modo == 'polar':
        model = PolarPINN().to(device)
    else:
        raise ValueError(f"Modo '{modo}' no soportado.")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Malla de evaluación
    x_eval = torch.linspace(-L, L, 1000, device=device).view(-1, 1)
    x_np = x_eval.cpu().numpy().flatten()

    # Predicción
    with torch.no_grad():
        out = model(x_eval).cpu().numpy()
    if modo == 'real':
        u_pred = out[:, 0]
        prob_pred = u_pred**2
    elif modo == 'cartesiano':
        u_real_pred = out[:, 0]
        u_imag_pred = out[:, 1]
        prob_pred = u_real_pred**2 + u_imag_pred**2
    else:  # polar
        R_pred = out[:, 0]
        phi_pred = out[:, 1]
        prob_pred = R_pred**2

    # Solución analítica
    if modo == 'real':
        u_ana, prob_ana = analytical_real(x_np)
        mse_u = np.mean((u_pred - u_ana)**2)
        mse_prob = np.mean((prob_pred - prob_ana)**2)
        print(f"  MSE u:   {mse_u:.3e}")
        print(f"  MSE |u|²:{mse_prob:.3e}")
    elif modo == 'cartesiano':
        u_real_ana, u_imag_ana, prob_ana = analytical_cartesian(x_np, c)
        mse_real = np.mean((u_real_pred - u_real_ana)**2)
        mse_imag = np.mean((u_imag_pred - u_imag_ana)**2)
        mse_prob = np.mean((prob_pred - prob_ana)**2)
        print(f"  MSE Re(u):   {mse_real:.3e}")
        print(f"  MSE Im(u):   {mse_imag:.3e}")
        print(f"  MSE |u|²:    {mse_prob:.3e}")
    else:  # polar
        R_ana, phi_ana = analytical_polar(x_np, c)
        mse_R = np.mean((R_pred - R_ana)**2)
        mse_phi = np.mean((phi_pred - phi_ana)**2)
        print(f"  MSE R:   {mse_R:.3e}")
        print(f"  MSE phi: {mse_phi:.3e}")

    # ============================================================
    # GRÁFICAS
    # ============================================================
    base_name = os.path.splitext(os.path.basename(model_path))[0]

    if modo == 'real':
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(x_np, u_pred, label='Pred', linewidth=2)
        ax1.plot(x_np, u_ana, '--', label='Analítica', linewidth=1.5)
        ax1.set_xlabel('x')
        ax1.set_ylabel('u(x)')
        ax1.set_title(f'Solución u(x) (c={c:.2f})')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(x_np, prob_pred, label='Pred |u|²', linewidth=2)
        ax2.plot(x_np, prob_ana, '--', label='Analítica |u|²', linewidth=1.5)
        ax2.set_xlabel('x')
        ax2.set_ylabel('|u(x)|²')
        ax2.set_title('Densidad de probabilidad')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        if save_plots:
            plt.savefig(f"{base_name}_eval.png", dpi=200)
        if show_plots:
            plt.show()
        else:
            plt.close()

    elif modo == 'cartesiano':
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Parte real: azul
        ax1.plot(x_np, u_real_pred, color='blue', linestyle='-', label='Pred Re', linewidth=2)
        ax1.plot(x_np, u_real_ana, color='blue', linestyle='--', label='Analítica Re', linewidth=1.5)
        
        # Parte imaginaria: rojo
        ax1.plot(x_np, u_imag_pred, color='red', linestyle='-', label='Pred Im', linewidth=2, alpha=0.7)
        ax1.plot(x_np, u_imag_ana, color='red', linestyle='--', label='Analítica Im', linewidth=1.5, alpha=0.7)
        
        ax1.set_xlabel('x')
        ax1.set_ylabel('u(x)')
        ax1.set_title(f'Solución u(x) (c={c:.2f})')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(x_np, prob_pred, label='Pred |u|²', linewidth=2)
        ax2.plot(x_np, prob_ana, '--', label='Analítica |u|²', linewidth=1.5)
        ax2.set_xlabel('x')
        ax2.set_ylabel('|u(x)|²')
        ax2.set_title('Densidad de probabilidad')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        if save_plots:
            plt.savefig(f"{base_name}_eval.png", dpi=200)
        if show_plots:
            plt.show()
        else:
            plt.close()

    else:  # polar
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(x_np, R_pred, label='Pred R', linewidth=2)
        ax1.plot(x_np, R_ana, '--', label='Analítica R', linewidth=1.5)
        ax1.set_xlabel('x')
        ax1.set_ylabel('R(x)')
        ax1.set_title(f'Amplitud (c={c:.2f})')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(x_np, phi_pred, label='Pred φ', linewidth=2)
        ax2.plot(x_np, phi_ana, '--', label='Analítica φ', linewidth=1.5)
        ax2.set_xlabel('x')
        ax2.set_ylabel('φ(x)')
        ax2.set_title('Fase')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        if save_plots:
            plt.savefig(f"{base_name}_eval.png", dpi=200)
        if show_plots:
            plt.show()
        else:
            plt.close()

    print(f"  Gráfica guardada como: {base_name}_eval.png")
    return

# ============================================================
# EVALUACIÓN EN BUCLE PARA VARIOS MODELOS
# ============================================================
def evaluate_all_models(pattern='modelo_*_c_*.pth', show_plots=False, save_plots=True):
    """
    Evalúa todos los modelos que coincidan con el patrón.
    """
    import glob
    files = glob.glob(pattern)
    if not files:
        print(f"No se encontraron archivos con el patrón '{pattern}'")
        return
    for f in files:
        evaluate_model(f, show_plots=show_plots, save_plots=save_plots)

# ============================================================
# MAIN (ejecución directa)
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluación unificada de solitones PINN')
    parser.add_argument('--model', type=str, help='Ruta al modelo .pth')
    parser.add_argument('--modo', type=str, choices=['real', 'cartesiano', 'polar'],
                        help='Modo de la red (se infiere si no se da)')
    parser.add_argument('--c', type=float, help='Valor de c (se infiere si no se da)')
    parser.add_argument('--pattern', type=str, default='modelo_*_c_*.pth',
                        help='Patrón para evaluar múltiples modelos')
    parser.add_argument('--show', action='store_true', help='Mostrar gráficas en pantalla')
    parser.add_argument('--no-save', action='store_true', help='No guardar gráficas')
    args = parser.parse_args()

    if args.model:
        evaluate_model(args.model, modo=args.modo, c=args.c,
                       show_plots=args.show, save_plots=not args.no_save)
    else:
        evaluate_all_models(pattern=args.pattern,
                            show_plots=args.show, save_plots=not args.no_save)