import argparse
import os
import subprocess
import sys
import time
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed


def run_one(input_path, output_dir, log_path, project_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # Skip si ya existe un best_model en el output_dir
    if any(f.startswith("best_model") and f.endswith(".pth")
           for f in os.listdir(output_dir)):
        return {"status": "skipped", "time": 0.0}

    train_script = os.path.join(project_dir, "train.py")

    t0 = time.time()
    with open(log_path, "w") as log:
        result = subprocess.run(
            [sys.executable, train_script, input_path, output_dir],
            stdout=log, stderr=subprocess.STDOUT, text=True,
            cwd=project_dir,
        )
    return {
        "status": "ok" if result.returncode == 0 else "fail",
        "time": time.time() - t0,
    }


def main():
    parser = argparse.ArgumentParser(description="Lanzador de batches de simulaciones PINN")
    parser.add_argument("--inputs_dir", required=True,
                        help="Carpeta con los input_*.txt y manifest.csv")
    parser.add_argument("--outputs_dir", required=True,
                        help="Carpeta donde se crearán las subcarpetas sim_XXX")
    parser.add_argument("--logs_dir", required=True,
                        help="Carpeta donde se guardarán los .log de cada sim")
    parser.add_argument("--project_dir", default=None,
                        help="Carpeta del proyecto (donde vive train.py). "
                             "Por defecto: la carpeta de este script.")
    parser.add_argument("--max_parallel", type=int, default=1,
                        help="Número de simulaciones concurrentes (default: 1)")
    parser.add_argument("--on_error", choices=["continue", "stop"], default="continue",
                        help="Qué hacer si una sim falla")
    args = parser.parse_args()

    # Default: la carpeta donde está este script (asumimos que ahí vive train.py)
    if args.project_dir is None:
        args.project_dir = os.path.dirname(os.path.abspath(__file__))
    args.project_dir = os.path.abspath(args.project_dir)

    if not os.path.exists(os.path.join(args.project_dir, "train.py")):
        raise FileNotFoundError(
            f"No se encontró train.py en project_dir={args.project_dir}. "
            f"Usa --project_dir para indicar la carpeta correcta."
        )

    # Cargar manifest o construir uno a partir de los input_*.txt
    manifest_path = os.path.join(args.inputs_dir, "manifest.csv")
    if os.path.exists(manifest_path):
        df = pd.read_csv(manifest_path)
    else:
        files = sorted(f for f in os.listdir(args.inputs_dir) if f.startswith("input_"))
        df = pd.DataFrame({"filename": files})
        df["sim_id"] = range(len(df))

    tasks = []
    for _, row in df.iterrows():
        inp = os.path.join(args.inputs_dir, row["filename"])
        tag = row["tag"] if "tag" in row and pd.notna(row["tag"]) else ""
        out = os.path.join(args.outputs_dir, f"sim_{row['sim_id']:03d}_{tag}")
        log = os.path.join(args.logs_dir, f"sim_{row['sim_id']:03d}.log")
        tasks.append((inp, out, log, int(row["sim_id"])))

    print(f"Proyecto: {args.project_dir}")
    print(f"Total simulaciones: {len(tasks)}")
    print(f"Paralelismo: {args.max_parallel}")
    print("-" * 60)

    results = []
    if args.max_parallel <= 1:
        for inp, out, log, sid in tasks:
            res = run_one(inp, out, log, args.project_dir)
            res["sim_id"] = sid
            results.append(res)
            print(f"[sim {sid:03d}] {res['status']} ({res['time']:.1f}s)")
            if res["status"] == "fail" and args.on_error == "stop":
                print("Parando por --on_error stop.")
                break
    else:
        with ProcessPoolExecutor(max_workers=args.max_parallel) as ex:
            futures = {
                ex.submit(run_one, inp, out, log, args.project_dir): sid
                for inp, out, log, sid in tasks
            }
            for fut in as_completed(futures):
                sid = futures[fut]
                res = fut.result()
                res["sim_id"] = sid
                results.append(res)
                print(f"[sim {sid:03d}] {res['status']} ({res['time']:.1f}s)")

    # Guardar resumen del run
    summary_path = os.path.join(args.logs_dir, "run_summary.csv")
    pd.DataFrame(results).sort_values("sim_id").to_csv(summary_path, index=False)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skip = sum(1 for r in results if r["status"] == "skipped")
    n_fail = sum(1 for r in results if r["status"] == "fail")
    print("-" * 60)
    print(f"OK: {n_ok} | Skipped: {n_skip} | Fail: {n_fail}")
    print(f"Resumen guardado en: {summary_path}")


if __name__ == "__main__":
    main()