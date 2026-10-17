# plot_weights_analysis.py
"""
Extrae Media_total_cartesiano y mod2_media de cada simulación dentro de varios
experimentos, y genera UNA figura por (experimento, métrica).

Uso:
    python plot_weights_analysis.py \
        --experiments cart_arriba=./experimentos/exp_cart_arriba/runs \
                      cart_abajo=./experimentos/exp_cart_abajo/runs \
                      polar_arriba=./experimentos/exp_polar_arriba/runs \
                      polar_abajo=./experimentos/exp_polar_abajo/runs \
        --output_dir ./experimentos/analysis
"""
import argparse
import os
import re
import glob
import unicodedata
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# EXTRACCIÓN DE ETIQUETA DE PESOS DESDE EL NOMBRE DE CARPETA
# ============================================================
def extract_weight_label(folder_name):
    """
    De 'sim_0003_c1.00_cartesiano_L4_U50_w1p0-1p0-10p0-1p0-1p0-1p0'
    devuelve '(1, 1, 10, 1, 1, 1)'.
    Si no encuentra el patrón, devuelve el nombre tal cual.
    """
    m = re.search(r"_w([^/]+)$", folder_name)
    if not m:
        return folder_name
    w = m.group(1).replace("p", ".").split("-")
    cleaned = []
    for v in w:
        try:
            fv = float(v)
            cleaned.append(f"{fv:g}")
        except ValueError:
            cleaned.append(v)
    return "(" + ", ".join(cleaned) + ")"


# ============================================================
# PARSERS DE LOS .txt
# ============================================================
def parse_cross_stats(path):
    """cross_residuals_stats_*.txt -> dict"""
    metrics = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = k.strip().replace(" ", "_").replace("²", "2").replace("φ", "phi")
            try:
                metrics[k] = float(v)
            except ValueError:
                pass
    return metrics


def parse_mod2_stats(path):
    """residuo_mod2_stats_*.txt -> dict con clave 'mod2_media'"""
    metrics = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            k = unicodedata.normalize("NFKD", k).encode("ascii", "ignore").decode("ascii")
            k = (k.strip().lower()
                 .replace(" ", "_")
                 .replace("|·|", "abs")
                 .replace("|.|", "abs")
                 .replace("(", "").replace(")", ""))
            k = f"mod2_{k}"
            try:
                metrics[k] = float(v)
            except ValueError:
                pass
    return metrics


# ============================================================
# RECOLECCIÓN POR EXPERIMENTO
# ============================================================
def collect_experiment(runs_dir):
    """
    Devuelve un dict {weight_label: (media_total_cart, mod2_media)} recorriendo
    todas las subcarpetas sim_* de runs_dir.
    """
    results = {}
    for run_dir in sorted(glob.glob(os.path.join(runs_dir, "sim_*"))):
        name = os.path.basename(run_dir)
        label = extract_weight_label(name)

        eval_dirs = glob.glob(os.path.join(run_dir, "evaluation_*"))
        if not eval_dirs:
            continue
        eval_dir = eval_dirs[0]

        cross_files = glob.glob(os.path.join(eval_dir, "cross_residuals_stats_*.txt"))
        mod2_files = glob.glob(os.path.join(eval_dir, "residuo_mod2_stats_*.txt"))
        if not cross_files or not mod2_files:
            continue

        cross = parse_cross_stats(cross_files[0])
        mod2 = parse_mod2_stats(mod2_files[0])

        mt = cross.get("Media_total_cartesiano", cross.get("Media_total_cart"))
        mm = mod2.get("mod2_media")

        if mt is None or mm is None:
            continue

        results[label] = (mt, mm)
    return results


# ============================================================
# GRÁFICA (una por experimento y métrica)
# ============================================================
def plot_metric(experiment_label, data, metric_idx, ylabel, title, save_path):
    """
    Genera UNA figura para UN experimento y UNA métrica.

    experiment_label: str
    data: dict {weight_label: (mt, mm)}
    metric_idx: 0 -> media_total_cartesiano, 1 -> mod2_media
    """
    if not data:
        print(f"[aviso] sin datos para '{experiment_label}', se omite.")
        return

    weight_labels = list(data.keys())
    y = [data[wl][metric_idx] for wl in weight_labels]
    x = np.arange(len(weight_labels))

    fig, ax = plt.subplots(figsize=(max(9, 1.1 * len(weight_labels)), 5))
    ax.semilogy(x, y, marker="o", color="tab:blue", linewidth=2)

    ax.set_xticks(x)
    ax.set_xticklabels(weight_labels, rotation=45, ha="right", fontsize=9)
    ax.set_xlabel("Configuración de pesos")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} — {experiment_label}")
    ax.grid(True, alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Guardado: {save_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Análisis de pesos por experimento")
    parser.add_argument("--experiments", nargs="+", required=True,
                        help="Pares etiqueta=ruta/runs, ej: "
                             "cart_arriba=./exp_cart_arriba/runs")
    parser.add_argument("--output_dir", required=True,
                        help="Carpeta donde guardar las figuras")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    experiments = {}
    for spec in args.experiments:
        if "=" not in spec:
            raise ValueError(f"Formato esperado etiqueta=ruta, recibido: {spec}")
        label, path = spec.split("=", 1)
        print(f"Cargando '{label}' desde {path}...")
        data = collect_experiment(path)
        if not data:
            print(f"  [aviso] no se encontraron simulaciones válidas en {path}")
        else:
            print(f"  {len(data)} configuraciones de pesos encontradas")
        experiments[label] = data

    if not experiments or all(not d for d in experiments.values()):
        raise RuntimeError("No hay datos para graficar.")

    # Una figura por (experimento, métrica) -> 4 experimentos x 2 métricas = 8
    for exp_label, data in experiments.items():
        if not data:
            continue

        plot_metric(
            experiment_label=exp_label,
            data=data,
            metric_idx=0,
            ylabel="Media total cartesiano",
            title="Residuo total cartesiano vs pesos",
            save_path=os.path.join(
                args.output_dir,
                f"media_total_cart__{exp_label}.png",
            ),
        )

        plot_metric(
            experiment_label=exp_label,
            data=data,
            metric_idx=1,
            ylabel="Media |·| del residuo de |u|²",
            title="Residuo |u|² (media) vs pesos",
            save_path=os.path.join(
                args.output_dir,
                f"mod2_media__{exp_label}.png",
            ),
        )


if __name__ == "__main__":
    main()