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
def plot_intermediate(epoch, model, evaluator, history, L, device, save_dir='plots', weights=None):
    """Genera y guarda gráficas intermedias cada 1000 épocas."""
    # --- CORRECCIÓN: Asegurar que todas las listas tengan la misma longitud ---
    # Obtener la longitud mínima común entre 'epoch' y las demás listas
    min_len = len(history.get('epoch', []))
    for key in list(history.keys()):
        if key != 'epoch' and len(history.get(key, [])) > min_len:
            print(f"  [Advertencia] Truncando {key} de {len(history[key])} a {min_len} elementos")
            history[key] = history[key][:min_len]
    # --- Fin de la corrección ---

    os.makedirs(save_dir, exist_ok=True)
    
    # 1. Componentes L_i (sin ponderar) + total y pde
    plt.figure(figsize=(12,4))
    
    # Añadir total y pde (entrenamiento)
    if 'total' in history and len(history['total']) > 1:
        plt.semilogy(history['epoch'], history['total'], label='total (train)', linewidth=2, color='black')
    if 'pde' in history and len(history['pde']) > 1:
        plt.semilogy(history['epoch'], history['pde'], label='pde (train)', linewidth=2, color='red')
    
    # Añadir val_total y val_pde (validación) con estilo discontinuo
    if 'val_total' in history and len(history['val_total']) > 1:
        plt.semilogy(history['epoch'], history['val_total'], '--', label='val_total', linewidth=1.5, color='black')
    if 'val_pde' in history and len(history['val_pde']) > 1:
        plt.semilogy(history['epoch'], history['val_pde'], '--', label='val_pde', linewidth=1.5, color='red')
    
    # Resto de componentes (excluyendo total, pde, val_*)
    for key in history.keys():
        if key not in ['epoch', 'total', 'pde', 'val_total', 'val_pde'] and not key.startswith('val_'):
            if len(history.get(key, [])) > 1:
                plt.semilogy(history['epoch'], history[key], label=key)
    
    plt.xlabel('Época')
    plt.ylabel('Loss (log scale)')
    plt.title(f'Componentes L_i (sin ponderar) - epoch {epoch}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/L_i_epoch_{epoch:06d}.png', dpi=150)
    plt.close()
    
    # 2. Componentes ponderadas w_i * L_i + total y pde ponderada
    plt.figure(figsize=(12,4))
    
    # Añadir total (entrenamiento)
    if 'total' in history and len(history['total']) > 1:
        plt.semilogy(history['epoch'], history['total'], label='total (train)', linewidth=2, color='black')
    
    # Añadir pde ponderada si existe peso
    if 'pde' in history and weights is not None and 'pde' in weights:
        pde_weighted = [v * weights['pde'] for v in history['pde']]
        plt.semilogy(history['epoch'], pde_weighted, label=f'pde (w={weights["pde"]:.2e})', linewidth=2, color='red')
    
    # Añadir val_total (validación) - discontinuo
    if 'val_total' in history and len(history['val_total']) > 1:
        plt.semilogy(history['epoch'], history['val_total'], '--', label='val_total', linewidth=1.5, color='black')
    
    # Añadir val_pde ponderada si existe peso
    if 'val_pde' in history and weights is not None and 'pde' in weights:
        val_pde_weighted = [v * weights['pde'] for v in history['val_pde']]
        plt.semilogy(history['epoch'], val_pde_weighted, '--', label=f'val_pde (w={weights["pde"]:.2e})', linewidth=1.5, color='red')
    
    # Resto de componentes ponderadas (excluyendo total, pde, val_*)
    for key in history.keys():
        if key not in ['epoch', 'total', 'pde', 'val_total', 'val_pde'] and not key.startswith('val_'):
            if key in weights and len(history.get(key, [])) > 1:
                weighted = [v * weights[key] for v in history[key]]
                plt.semilogy(history['epoch'], weighted, label=f'{key} (w={weights[key]:.2e})')
    
    plt.xlabel('Época')
    plt.ylabel('Loss (log scale)')
    plt.title(f'Componentes ponderadas w_i*L_i - epoch {epoch}')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/wL_i_epoch_{epoch:06d}.png', dpi=150)
    plt.close()
    
    # 3. Solución evaluada en el dominio (sin cambios)
    with torch.no_grad():
        x_domain = torch.linspace(-L, L, 500, device=device).view(-1,1)
        out = model(x_domain).cpu().numpy()
        if out.shape[1] == 2:
            u_re, u_im = out[:,0], out[:,1]
            plt.figure(figsize=(8,4))
            plt.plot(x_domain.cpu().numpy(), u_re, label='Re')
            plt.plot(x_domain.cpu().numpy(), u_im, label='Im')
            plt.xlabel('x')
            plt.ylabel('u(x)')
            plt.title(f'Solución u(x) (epoch {epoch})')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f'{save_dir}/solution_epoch_{epoch:06d}.png', dpi=150)
            plt.close()
        else:
            u = out[:,0]
            plt.figure(figsize=(8,4))
            plt.plot(x_domain.cpu().numpy(), u, label='u')
            plt.xlabel('x')
            plt.ylabel('u(x)')
            plt.title(f'Solución u(x) (epoch {epoch})')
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
            plot_intermediate(epoch, model, evaluator, history, L, device,
                              save_dir=f'plots_{mode}_c_{c:.2f}', weights=weights)
    
    # Cargar el mejor modelo de la fase
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"  Mejor modelo restaurado (val_loss={best_val_loss:.3e})")
        # Guardar el mejor modelo
        torch.save(model.state_dict(), f"best_model_{mode}_c_{c:.2f}.pth")
        print(f"  Mejor modelo guardado como best_model_{mode}_c_{c:.2f}.pth")
    
    # Gráfica final de evolución de pérdidas (usando la función existente)
    plot_loss_evolution(history, f'Evolución de pérdidas (modo {mode}, c={c:.2f})',
                        weights=weights,
                        save_path=f"loss_evolution_{mode}_c_{c:.2f}.png")
    
    return history, best_val_loss

# ============================================================
# ENTRENAMIENTO INDIVIDUAL
# ============================================================
def train_single(c, **kwargs):
    mode = 'real' if c == 0.0 else 'polar'
    print(f"\n=== ENTRENAMIENTO INDIVIDUAL: c={c:.2f}, modo={mode} ===")
    
    model = MODELS[mode]().to(device)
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
        
        model = MODELS[mode]().to(device)
        init_soliton(model)
        
        # Intentar cargar modelo anterior
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            prev_mode = force_mode if force_mode is not None else ('real' if prev_c == 0.0 else 'polar')
            if prev_mode == mode:
                try:
                    checkpoint = torch.load(f"best_model_{mode}_c_{prev_c:.2f}.pth", map_location=device)
                    model.load_state_dict(checkpoint)
                    print(f"  Cargado modelo previo de c={prev_c:.2f} (best_model)")
                    loaded = True
                except FileNotFoundError:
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
def train_chain_from_file(c_values, mode, **kwargs):
    """
    Entrena una cadena de valores de c sin interacción manual.
    Usa los parámetros leídos de input.txt.
    """
    print("\n" + "="*60)
    print(f" ENTRENAMIENTO DESDE input.txt: mode={mode}, c={c_values}")
    print("="*60)

    for idx, c in enumerate(c_values):
        print(f"\n--- Entrenando eslabón {idx+1}/{len(c_values)}: c = {c:.2f} (modo {mode}) ---")
        
        model = MODELS[mode]().to(device)
        init_soliton(model)
        
        # Cargar modelo anterior si existe
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            possible_prev = glob.glob(f"best_model_{mode}_c_{prev_c:.2f}.pth")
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
        history, best_val_loss = train_eslabon_one_phase(model, evaluator, c, mode, **kwargs)
        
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
        
        model = MODELS[mode]().to(device)
        init_soliton(model)
        
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            possible_prev = glob.glob(f"best_model_*_c_{prev_c:.2f}.pth")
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
def read_input_file(filename='input.txt'):
    # Obtener la carpeta donde está este script (train.py)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(script_dir, filename)
    
    params = {}  # <-- Inicializar el diccionario antes de usarlo
    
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
                keys = ['pde', 'inf', 'phase', 'center', 'extra', 'neumann']
                params['weights'] = {k: w for k, w in zip(keys, weights_list)}
            elif key == 'patience':
                params['patience'] = int(val)
            elif key == 'lr_adam':
                params['lr_adam'] = float(val)
            else:
                params[key] = val
    return params

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    # Leer parámetros de input.txt
    params = read_input_file('input.txt')
    
    # Extraer c_values y otros parámetros
    c_values = params.pop('c_values', [0.1])
    if isinstance(c_values, (float, int)):
        c_values = [c_values]
    
    # Extraer modo (si existe)
    mode = params.pop('mode', None)
    
    if mode is not None:
        # Modo automático: leer de input.txt y no preguntar
        train_chain_from_file(c_values, mode, **params)
    else:
        # Modo interactivo: preguntar al usuario (comportamiento original)
        train_chain_interactive(c_values, **params)