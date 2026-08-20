import torch
import numpy as np
import matplotlib.pyplot as plt
import glob
import time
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
# FUNCIÓN PARA GRAFICAR LA EVOLUCIÓN DE LAS COMPONENTES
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
    
    # Separar claves en entrenamiento y validación
    train_keys = [k for k in history.keys() if k != 'epoch' and not k.startswith('val_')]
    val_keys = [k for k in history.keys() if k.startswith('val_')]
    sorted_train = sorted(train_keys)
    sorted_val = sorted(val_keys)
    
    cmap = plt.cm.tab20
    train_colors = [cmap(i % 20) for i in range(len(sorted_train))]
    val_colors = [plt.cm.tab20((i + 10) % 20) for i in range(len(sorted_val))]
    
    # Dibujar entrenamiento (sólido)
    for i, key in enumerate(sorted_train):
        values = history[key]
        if len(values) != len(epochs):
            print(f"  Advertencia: Longitud de {key} ({len(values)}) no coincide con epochs ({len(epochs)}). Truncando.")
            values = values[:len(epochs)]
        # Aplicar peso si existe
        if weights is not None and key in weights:
            values = [v * weights[key] for v in values]
            label = f"{key} (weighted)"
        else:
            label = key
        plt.semilogy(epochs, values, label=label, linewidth=1.5,
                     color=train_colors[i % len(train_colors)], linestyle='-')
    
    # Dibujar validación (discontinuo)
    for i, key in enumerate(sorted_val):
        values = history[key]
        if len(values) != len(epochs):
            print(f"  Advertencia: Longitud de {key} ({len(values)}) no coincide con epochs ({len(epochs)}). Truncando.")
            values = values[:len(epochs)]
        base_key = key[4:]  # quitar 'val_'
        # Aplicar peso si existe
        if weights is not None and base_key in weights:
            values = [v * weights[base_key] for v in values]
            label = f"{key} (weighted)"
        else:
            label = key
        # Color: usar el mismo que su correspondiente de entrenamiento si existe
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
# FUNCIÓN PARA AJUSTE AUTOMÁTICO DE PESOS (Hemos añadido 
# parámetros en losses con el fin de permitir el ajuste)
# ============================================================

def adjust_weights(evaluator, history, target_key='pde', lookback=1, max_scale=2.0):  # <-- max_scale=2.0
    """
    Ajusta los pesos del evaluador para que todas las componentes ponderadas estén
    en el mismo orden de magnitud que la componente objetivo.
    - evaluator: instancia de la clase de pérdida (con atributo weights)
    - history: dict con listas de componentes (valores sin ponderar)
    - target_key: nombre de la componente que se usará como referencia
    - lookback: número de épocas a promediar para el valor actual
    - max_scale: factor máximo de cambio permitido para evitar inestabilidad
    """
    # Obtener valores recientes de las componentes
    comp_values = {}
    for key in evaluator.weights.keys():
        if key in history and history[key]:
            vals = history[key][-lookback:] if lookback > 0 else history[key]
            comp_values[key] = np.mean(vals)
        else:
            comp_values[key] = 1.0  # valor por defecto si no existe
    
    if target_key not in comp_values:
        print(f"  Advertencia: componente objetivo '{target_key}' no encontrada. No se ajustan pesos.")
        return
    
    target_val = comp_values[target_key]
    if target_val < 1e-12:
        target_val = 1.0  # evitar división por cero
    
    new_weights = {}
    changes = []
    for key, val in comp_values.items():
        old_w = evaluator.weights.get(key, 1.0)
        # Escala deseada: target_val / val
        scale = target_val / (val + 1e-12)
        # Limitar el factor de cambio para evitar oscilaciones
        scale = np.clip(scale, 1.0/max_scale, max_scale)
        new_w = old_w * scale
        new_weights[key] = new_w
        changes.append(f"{key}: {old_w:.2e} -> {new_w:.2e}")
    
    # Actualizar pesos
    evaluator.weights = new_weights
    print(f"  Pesos actualizados: {', '.join(changes)}")

# ============================================================
# ENTRENAMIENTO CON DOS FASES (Adam + L-BFGS)
# ============================================================
def train_eslabon_two_phase(model, evaluator, c, mode,
                            max_epochs_adam=40000, lr_adam=1e-3,
                            lr_min=1e-5, patience=1000,
                            max_epochs_lbfgs=5000,
                            val_fraction=0.1, n_val_points=300,
                            log_every=1000,
                            auto_adjust=True, warmup_epochs=2000,
                            adjust_interval=1000, target_key='pde'):
    """
    Entrena un modelo para un valor c dado usando dos fases:
      - Fase 1: Adam con reducción de LR y early stopping (usando validación).
      - Fase 2: L-BFGS para refinar.
    Devuelve el historial de pérdidas (entrenamiento y validación).
    """
    # Generar puntos de validación fijos
    x_val = get_validation_points(L, n_val=n_val_points)
    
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
    
    # ==========================================================
    # FASE 1: Adam
    # ==========================================================
    print(f"  Fase 1: Adam (max {max_epochs_adam} epochs, lr={lr_adam})")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_adam)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                           factor=0.5, patience=patience//2,
                                                           min_lr=lr_min)  # <-- verbose eliminado
    
    best_val_loss = np.inf
    wait = 0
    best_model_state = None
    start_time = time.time()
    
    for epoch in range(max_epochs_adam): 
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
            
            print(f"    c={c:.2f} | Epoch {epoch} | Loss {loss.item():.3e} | PDE {loss_pde.item():.3e} | Val Loss {val_loss.item():.3e}")
            
            # Early stopping basado en val_loss
            if val_loss.item() < best_val_loss:
                best_val_loss = val_loss.item()
                wait = 0
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += log_every
                if wait >= patience:
                    print(f"    Early stopping en epoch {epoch} (val_loss no mejora en {patience} épocas)")
                    break

            # ===== NUEVO: Ajuste automático de pesos =====
            if auto_adjust and epoch >= warmup_epochs and epoch % adjust_interval == 0:
                # Usar los últimos log_every valores para el ajuste
                adjust_weights(evaluator, history, target_key=target_key, lookback=log_every)
            # =============================================
            
            # Reducir LR según val_loss
            scheduler.step(val_loss)
    
    # Cargar el mejor modelo de la fase 1
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"  Modelo restaurado al mejor estado de la fase 1 (val_loss={best_val_loss:.3e})")
    # Imprimir los pesos finales
    if best_model_state is not None:
        print(f"  Pesos finales fase 1: { {k: f'{v:.2e}' for k, v in evaluator.weights.items()} }")
    
    # ==========================================================
    # FASE 2: L-BFGS
    # ==========================================================
    print(f"  Fase 2: L-BFGS (max {max_epochs_lbfgs} epochs)")
    optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1e-1, max_iter=max_epochs_lbfgs,
                                        tolerance_grad=1e-9, tolerance_change=1e-12,
                                        line_search_fn='strong_wolfe')
    
    def closure():
        optimizer_lbfgs.zero_grad()
        x_train = torch.rand(N_POINTS, 1, device=device) * 2 * L - L
        loss, _, _ = evaluator.compute_loss(model, x_train, c)
        loss.backward()
        return loss
    
    optimizer_lbfgs.step(closure)
    
    # Evaluación final en validación (SIN no_grad)
    final_val_loss, final_val_pde, _ = evaluator.compute_loss(model, x_val, c)
    print(f"  Fase 2 completada. Val Loss final: {final_val_loss.item():.3e} | Val PDE: {final_val_pde.item():.3e}")
    
    return history, best_val_loss

# ============================================================
# ENTRENAMIENTO INDIVIDUAL
# ============================================================
def train_single(c, **kwargs):
    """Entrena un único valor de c (modo auto-seleccionado) con dos fases."""
    mode = 'real' if c == 0.0 else 'polar'
    print(f"\n=== ENTRENAMIENTO INDIVIDUAL: c={c:.2f}, modo={mode} ===")
    
    model = MODELS[mode]().to(device)
    init_soliton(model)
    
    if mode == 'polar':
        pretrain_dip(model, device, epochs=500)
    
    evaluator = LOSSES[mode](PDES[mode], L, device)
    history, best_val_loss = train_eslabon_two_phase(model, evaluator, c, mode, **kwargs)
    
    # Guardar modelo
    torch.save(model.state_dict(), f"modelo_{mode}_c_{c:.2f}.pth")
    print(f"Modelo guardado: modelo_{mode}_c_{c:.2f}.pth")
    
    # Guardar historial y graficar
    np.savez(f"history_{mode}_c_{c:.2f}.npz", **history)
    plot_loss_evolution(history, f'Evolución de pérdidas (modo {mode}, c={c:.2f})',
                    weights=evaluator.weights,
                    save_path=f"loss_evolution_{mode}_c_{c:.2f}.png")
    print(f"Historial guardado en history_{mode}_c_{c:.2f}.npz")
    return best_val_loss

    

# ============================================================
# ENTRENAMIENTO EN CADENA (automático)
# ============================================================
def train_chain(c_values, force_mode=None, **kwargs):
    """Entrena una cadena de valores de c con continuación paramétrica."""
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
                    checkpoint = torch.load(f"modelo_{mode}_c_{prev_c:.2f}.pth", map_location=device)
                    model.load_state_dict(checkpoint)
                    print(f"  Cargado modelo previo de c={prev_c:.2f}")
                    loaded = True
                except FileNotFoundError:
                    print(f"  No se encontró modelo previo. Comenzando desde cero.")
            else:
                print(f"  Cambio de representación ({prev_mode} -> {mode}). Comenzando desde cero.")
        
        if not loaded and mode == 'polar':
            pretrain_dip(model, device, epochs=500)
        
        evaluator = LOSSES[mode](PDES[mode], L, device)
        history, best_val_loss = train_eslabon_two_phase(model, evaluator, c, mode, **kwargs)
        
        # Guardar modelo
        torch.save(model.state_dict(), f"modelo_{mode}_c_{c:.2f}.pth")
        print(f"Modelo guardado: modelo_{mode}_c_{c:.2f}.pth")
        
        # Guardar historial y graficar
        np.savez(f"history_{mode}_c_{c:.2f}.npz", **history)
        plot_loss_evolution(history, f'Evolución de pérdidas (modo {mode}, c={c:.2f})',
                    weights=evaluator.weights,
                    save_path=f"loss_evolution_{mode}_c_{c:.2f}.png")
        print(f"Historial guardado en history_{mode}_c_{c:.2f}.npz")

# ============================================================
# ENTRENAMIENTO INTERACTIVO
# ============================================================
def train_chain_interactive(c_values, **kwargs):
    """Entrena una cadena preguntando al usuario el modo para cada eslabón."""
    print("\n" + "="*60)
    print(" MODO INTERACTIVO: Elige el modo para cada valor de c")
    print(" Opciones: 'real' (solo c=0), 'cartesiano' (c>=0), 'polar' (c>0)")
    print("="*60)

    for idx, c in enumerate(c_values):
        print(f"\n--- Preparando eslabón {idx+1}/{len(c_values)}: c = {c:.2f} ---")
        
        # Selección interactiva del modo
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
        
        # Instanciar modelo
        model = MODELS[mode]().to(device)
        init_soliton(model)
        
        # Cargar modelo anterior si es posible
        loaded = False
        if idx > 0:
            prev_c = c_values[idx-1]
            possible_prev = glob.glob(f"modelo_*_c_{prev_c:.2f}.pth")
            if possible_prev:
                print(f"  Encontrado modelo previo: {possible_prev[0]}")
                load_choice = input("  ¿Cargar este modelo para continuar? (s/n): ").strip().lower()
                if load_choice in ['s', 'si', 'yes']:
                    # Inferir modo del nombre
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
        
        # Entrenamiento
        evaluator = LOSSES[mode](PDES[mode], L, device)
        print(f"\n  Iniciando entrenamiento para c={c:.2f} (modo {mode})...")
        history, best_val_loss = train_eslabon_two_phase(model, evaluator, c, mode, **kwargs)
        
        # Guardar modelo
        torch.save(model.state_dict(), f"modelo_{mode}_c_{c:.2f}.pth")
        print(f"  Modelo guardado: modelo_{mode}_c_{c:.2f}.pth")
        
        # Guardar historial y graficar
        np.savez(f"history_{mode}_c_{c:.2f}.npz", **history)
        plot_loss_evolution(history, f'Evolución de pérdidas (modo {mode}, c={c:.2f})',
                    weights=evaluator.weights,
                    save_path=f"loss_evolution_{mode}_c_{c:.2f}.png")
        print(f"Historial guardado en history_{mode}_c_{c:.2f}.npz")
    
    print("\n" + "="*60)
    print(" Cadena interactiva completada.")
    print("="*60)

# ============================================================
# ESTUDIO DE CONVERGENCIA
# ============================================================
def convergence_study(c, mode='auto', L_values=[6,8,10,12,15], N_values=[400,800,1200,2000,3000],
                      max_epochs_adam=5000, patience=1000):
    """
    Realiza un estudio de convergencia para un valor fijo de c,
    variando L y N_POINTS.
    """
    print(f"\n=== ESTUDIO DE CONVERGENCIA: c={c:.2f} ===")
    if mode == 'auto':
        mode = 'real' if c == 0.0 else 'polar'
    
    results = []
    for L_curr in L_values:
        for N_curr in N_values:
            print(f"\n--- Probando L={L_curr:.1f}, N={N_curr} ---")
            # Cambiar parámetros globales
            global L, N_POINTS
            L = L_curr
            N_POINTS = N_curr
            
            model = MODELS[mode]().to(device)
            init_soliton(model)
            if mode == 'polar':
                pretrain_dip(model, device, epochs=300)  # pre-entrenamiento más corto
            
            evaluator = LOSSES[mode](PDES[mode], L, device)
            # Usar solo fase 1 (Adam) para ahorrar tiempo
            history, best_val_loss = train_eslabon_two_phase(model, evaluator, c, mode,
                                                             max_epochs_adam=max_epochs_adam,
                                                             patience=patience,
                                                             max_epochs_lbfgs=0)
            results.append({'L': L_curr, 'N': N_curr,
                            'best_val_loss': best_val_loss,
                            'final_val_loss': history['val_total'][-1] if history['val_total'] else np.nan})
            # Guardar modelo (opcional)
            torch.save(model.state_dict(), f"modelo_convergence_{mode}_c_{c:.2f}_L{L_curr}_N{N_curr}.pth")
    
    # Mostrar resultados en tabla
    print("\n=== RESULTADOS DEL ESTUDIO DE CONVERGENCIA ===")
    print("L\tN\tBest Val Loss")
    for r in results:
        print(f"{r['L']:.1f}\t{r['N']}\t{r['best_val_loss']:.3e}")
    
    # Graficar resultados (opcional)
    try:
        import pandas as pd
        df = pd.DataFrame(results)
        df_pivot = df.pivot(index='L', columns='N', values='best_val_loss')
        plt.figure(figsize=(8,6))
        plt.imshow(df_pivot.values, cmap='viridis', aspect='auto')
        plt.colorbar(label='Best Val Loss')
        plt.xticks(range(len(df_pivot.columns)), df_pivot.columns)
        plt.yticks(range(len(df_pivot.index)), df_pivot.index)
        plt.xlabel('N_POINTS')
        plt.ylabel('L')
        plt.title(f'Convergencia para c={c:.2f} (modo {mode})')
        plt.savefig(f'convergence_study_c_{c:.2f}.png', dpi=200, bbox_inches='tight')
        plt.show()
    except ImportError:
        print("  pandas no instalado. No se generó mapa de calor.")
    
    return results

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    c_values = [1.0]
    
    # Opción 1: Entrenamiento interactivo (recomendado)
    train_chain_interactive(c_values, 
                            auto_adjust=True, # Ajuste automático de pesos activado 
                            warmup_epochs=2000,  # 2000 épocas de calentamiento antes del primer ajuste
                            adjust_interval=1000,  # Ajuste cada 1000 épocas 
                            log_every=100,    # Gráfica cada 100 épocas
                            patience = 1000)   # Early stopping activado, se comprueba cada 1000 épocas si no cambia el orden de los errores.
    
    # Opción 2: Entrenamiento automático con modo forzado (descomentar)
    # train_chain(c_values, force_mode='cartesiano')
    
    # Opción 3: Entrenamiento individual (descomentar)
    # train_single(0.5)
    
    # Opción 4: Estudio de convergencia (descomentar)
    # convergence_study(c=0.5, mode='polar')