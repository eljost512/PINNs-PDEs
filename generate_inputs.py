import argparse
import itertools
import os
import pandas as pd

# ============================================================
# DEFINICIÓN DE CLAVES DE PESOS
# ============================================================
CART_KEYS = ["pde", "inf", "phase", "center", "extra", "neumann"]
POLAR_KEYS = ["pde", "asy", "bord", "sym", "center", "phase", "phi_deriv"]


DEFAULT_WEIGHTS_CART  = "1.0 1.0 1.0 1.0 1e-6 1.0"
DEFAULT_WEIGHTS_POLAR = "1.0 1.0 1.0 1.0 1.0 1.0 1.0"


# ============================================================
# PARSERS Y HELPERS
# ============================================================
def parse_cart_weights(s):
    vals = [float(v) for v in s.split()]
    if len(vals) != len(CART_KEYS):
        raise ValueError(
            f"Se esperaban {len(CART_KEYS)} pesos cartesianos {CART_KEYS}, "
            f"recibidos {len(vals)}: '{s}'"
        )
    return dict(zip(CART_KEYS, vals))


def parse_polar_weights(s):
    vals = [float(v) for v in s.split()]
    if len(vals) != len(POLAR_KEYS):
        raise ValueError(
            f"Se esperaban {len(POLAR_KEYS)} pesos polares {POLAR_KEYS}, "
            f"recibidos {len(vals)}: '{s}'"
        )
    return dict(zip(POLAR_KEYS, vals))


def polar_line_to_input(polar_dict, warn=False):
    """
    Convierte un dict polar natural al string de 7 valores que train.py espera
    ahora en modo polar, en el orden de POLAR_KEYS.
    """
    return " ".join(f"{polar_dict[k]:.6g}" for k in POLAR_KEYS)


def safe_tag(s):
    return (s.replace(" ", "-")
             .replace(".", "p")
             .replace("/", "_")
             .replace(",", "_"))


def write_input_file(path, config):
    with open(path, "w") as f:
        f.write("# Auto-generated input file\n")
        for key, val in config.items():
            f.write(f"{key} = {val}\n")


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Genera inputs.txt para barridos (cart y polar). "
                    "Compatible con train.py sin modificaciones."
    )

    # --- Grid ---
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--c_values", nargs="+", type=float, required=True)
    parser.add_argument("--modes", nargs="+",
                        choices=["cartesiano", "polar"],
                        default=["cartesiano", "polar"])
    parser.add_argument("--hidden_layers", nargs="+", type=int, default=[4])
    parser.add_argument("--hidden_units", nargs="+", type=int, default=[50])

    # --- Pesos (múltiples strings por modo = barrido) ---
    parser.add_argument("--weights_cart", nargs="+",
                        default=[DEFAULT_WEIGHTS_CART],
                        help=f"Pesos cartesianos ({len(CART_KEYS)} valores). "
                             f"Orden: {CART_KEYS}")
    parser.add_argument("--weights_polar", nargs="+",
                    default=[DEFAULT_WEIGHTS_POLAR],
                    help=f"Pesos polares ({len(POLAR_KEYS)} valores). "
                         f"Orden: {POLAR_KEYS}")

    # --- Parámetros fijos ---
    parser.add_argument("--max_epochs", type=int, default=50000)
    parser.add_argument("--log_every", type=int, default=1000)
    parser.add_argument("--lr_adam", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=100000)
    parser.add_argument("--xmin", type=float, default=-10.0)
    parser.add_argument("--xmax", type=float, default=10.0)
    parser.add_argument("--N_POINTS", type=int, default=1200)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Validación temprana
    for w in args.weights_cart:
        parse_cart_weights(w)
    for w in args.weights_polar:
        parse_polar_weights(w)

    manifest = []
    idx = 0

    for c, mode, hl, hu in itertools.product(
        args.c_values, args.modes, args.hidden_layers, args.hidden_units
    ):
        # Elegir iterador y parser según el modo
        if mode == "cartesiano":
            weights_iter = args.weights_cart
            parse_fn = parse_cart_weights
            def make_line(w_str, w_dict):
                return w_str          # el formato cartesiano es tal cual
        else:
            weights_iter = args.weights_polar
            parse_fn = parse_polar_weights
            def make_line(w_str, w_dict):
                return polar_line_to_input(w_dict)

        # Bucle interior: escribir UN input por cada vector de pesos
        for w_str in weights_iter:
            w_dict = parse_fn(w_str)
            line_for_input = make_line(w_str, w_dict)
            w_tag = safe_tag(w_str)

            tag = f"c{c:.2f}_{mode}_L{hl}_U{hu}_w{w_tag}"
            fname = f"input_{idx:04d}_{tag}.txt"
            path = os.path.join(args.output_dir, fname)

            config = {
                "c": c,
                "mode": mode,
                "max_epochs": args.max_epochs,
                "log_every": args.log_every,
                "patience": args.patience,
                "lr_adam": args.lr_adam,
                "hidden_layers": hl,
                "hidden_units": hu,
                "xmin": args.xmin,
                "xmax": args.xmax,
                "N_POINTS": args.N_POINTS,
                "weights": line_for_input,
            }
            write_input_file(path, config)

            manifest.append({
                "sim_id": idx,
                "filename": fname,
                "tag": tag,
                "c": c,
                "mode": mode,
                "hidden_layers": hl,
                "hidden_units": hu,
                "N_POINTS": args.N_POINTS,
                "max_epochs": args.max_epochs,
                "weights_str": w_str,
                **{f"w_{k}": v for k, v in w_dict.items()},
            })
            idx += 1

    df = pd.DataFrame(manifest)
    df.to_csv(os.path.join(args.output_dir, "manifest.csv"), index=False)
    print(f"Generados {len(manifest)} inputs en {args.output_dir}")
    print(f"Manifest: {os.path.join(args.output_dir, 'manifest.csv')}")


if __name__ == "__main__":
    main()