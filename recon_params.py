"""
Version 2 de shapes-recon : reconstruire l'objet COMPLET à partir des paramètres prédits.

Pour chaque image du test :
  1. le CNN (train_params.py) prédit les paramètres (pavé + 4 formes)
  2. on reconstruit le maillage avec les mêmes fonctions que generate_data.py
     -> l'objet est complet : côtés et dessous compris, même ce que la caméra ne voit pas
  3. on compare au maillage d'origine, sur TOUTE sa surface (pas seulement le dessus)

    python recon_params.py renders_top --ckpt checkpoints_params_renders_top/best_params.pth
    python recon_params.py renders_top --ckpt ... -n 50 --compare recon_renders_top_solid
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import params as P
from evaluate_recon import nearest
from shapesgen import CLASS_COLORS, CLASS_NAMES_FR, data_path, read_ply, resolve, sample_surface, write_mesh_ply
from train_params import ParamNet, cam_vector, split_output

HERE = Path(__file__).resolve().parent


def surface_metrics(v, f, l, gv, gf, gl, rng, n=8000, tol=0.5):
    """Distances symétriques (Chamfer) entre deux surfaces complètes, + labels."""
    a, _, la, _ = sample_surface(v, f, n, rng, l)
    b, _, lb, _ = sample_surface(gv, gf, n, rng, gl)
    d_ab, j = nearest(a, b)            # précision : reconstruit -> vrai
    d_ba, _ = nearest(b, a)            # complétude : vrai -> reconstruit
    return {"accuracy": d_ab, "completeness": d_ba, "chamfer": (d_ab.mean() + d_ba.mean()) / 2,
            "within_tol": (d_ba < tol).mean(), "labels_true": lb[j], "labels_pred": la}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", help="rendus vue de dessus (nom ou chemin)")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("-n", type=int, default=None)
    ap.add_argument("--out", default=None, help="nom dans shapes-datasets/recon/ (défaut : params_<rendus>)")
    ap.add_argument("--compare", default=None,
                    help="reconstruction v1 (recon_heightfield --solid) à comparer, ex. recon_renders_top_solid")
    ap.add_argument("--tol", type=float, default=0.5)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt["config"]
    model = ParamNet(2, cfg["width"], cfg["out_dim"], cfg["image_size"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    renders = Path(resolve(args.renders, "renders"))
    with open(renders / "index.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == args.split][:args.n]
    out = Path(resolve(args.out or f"params_{renders.name}", "recon"))
    out.mkdir(parents=True, exist_ok=True)
    v1 = Path(resolve(args.compare, "recon")) if args.compare else None

    rng = np.random.default_rng(0)
    m2, m1 = [], []
    conf = np.zeros((5, 5), np.int64)
    for i, r in enumerate(rows):
        gray = np.array(Image.open(renders / r["image"]), np.float32) / 255
        depth = np.array(Image.open(renders / r["depth"]), np.float32) / 255
        x = torch.from_numpy(np.stack([gray, depth]))[None].to(device)
        cam = torch.from_numpy(cam_vector(r))[None].to(device)
        reg, logits = split_output(model(x, cam).cpu())
        faces = {s: int(logits[0, k].argmax()) for k, s in enumerate(P.SHAPES)}
        params = P.decode(reg[0].numpy(), faces, r)
        v, f, lab = P.build_mesh(params)

        name = Path(r["image"]).stem
        write_mesh_ply(out / f"{name}.ply", v, f, CLASS_COLORS[lab], lab)
        (out / f"{name}.json").write_text(json.dumps(
            {"box_center": params["box_center"].tolist(), "box_dims": params["box_dims"].tolist(),
             "shapes": {s: {k: (np.asarray(val).tolist() if not isinstance(val, str) else val)
                            for k, val in d.items()} for s, d in params["shapes"].items()}}, indent=1))

        # vérité dans le repère caméra
        gv, gf, gl = read_ply(data_path(r["mesh"]))
        center = np.array([float(r["center_x"]), float(r["center_y"]), float(r["center_z"])])
        gv = gv - center
        m = surface_metrics(v, f, lab, gv, gf, gl, rng, tol=args.tol)
        m2.append(m)
        np.add.at(conf, (m["labels_true"], m["labels_pred"]), 1)
        if v1 is not None and (v1 / f"{name}.ply").exists():
            hv, hf, hl = read_ply(v1 / f"{name}.ply")
            m1.append(surface_metrics(hv - center, hf, hl, gv, gf, gl, rng, tol=args.tol))
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"{i + 1}/{len(rows)} objets reconstruits")

    def summary(ms, title):
        acc = np.concatenate([m["accuracy"] for m in ms])
        comp = np.concatenate([m["completeness"] for m in ms])
        res = {"chamfer_mm": float(np.mean([m["chamfer"] for m in ms])),
               "accuracy_median_mm": float(np.median(acc)), "completeness_median_mm": float(np.median(comp)),
               "completeness_p95_mm": float(np.percentile(comp, 95)),
               "surface_within_tol": float(np.mean([m["within_tol"] for m in ms]))}
        print(f"\n{title}")
        print(f"  Chamfer moyen          : {res['chamfer_mm']:.3f} mm")
        print(f"  Précision (médiane)    : {res['accuracy_median_mm']:.3f} mm")
        print(f"  Complétude (médiane)   : {res['completeness_median_mm']:.3f} mm | 95 % à moins de "
              f"{res['completeness_p95_mm']:.2f} mm")
        print(f"  Surface vraie retrouvée à moins de {args.tol} mm : {100 * res['surface_within_tol']:.1f} %")
        return res

    print(f"\n{len(rows)} objets ({args.split}) — comparaison sur TOUTE la surface du vrai objet")
    results = {"v2_params": summary(m2, "v2 : paramètres prédits par le CNN")}
    if m1:
        results["v1_heightfield"] = summary(m1, "v1 : champ de hauteur (vue de dessus seule)")
    labels_ok = np.trace(conf) / conf.sum()
    print(f"\nLabels v2 : {100 * labels_ok:.2f} % des points de la bonne forme")
    print(f"{'':<10}" + "".join(f"{c[:8]:>10}" for c in CLASS_NAMES_FR) + "   <- reconstruit")
    for i, c in enumerate(CLASS_NAMES_FR):
        print(f"{c:<10}" + "".join(f"{v:10.2f}" for v in 100 * conf[i] / max(conf[i].sum(), 1)))
    results["label_accuracy"] = float(labels_ok)
    (out / "eval_params_recon.json").write_text(json.dumps(results, indent=1))
    print(f"\nMaillages complets (.ply colorés) et paramètres (.json) dans {out}")


if __name__ == "__main__":
    main()
