"""
Évaluer les reconstructions : à quelle distance du vrai objet sont-elles ?

Pour chaque reconstruction, on compare au maillage d'origine (shapes-datasets/meshes/...) :

  précision (accuracy)      : points tirés sur le DESSUS reconstruit -> distance au vrai
                              maillage le plus proche (mm). Petit = la surface est au bon endroit.
  complétude (completeness) : points du vrai maillage tournés VERS LE HAUT (visibles d'une
                              caméra au-dessus, hors zones cachées) -> distance à la
                              reconstruction. Petit = rien d'important ne manque.
  labels                    : chaque point reconstruit a-t-il la classe du vrai point le plus proche ?
  volume (si --solid)       : volume reconstruit / volume vrai. > 100 % : on a « rempli »
                              ce qui est caché sous les objets (inévitable vu de dessus).

    python evaluate_recon.py recon_renders_top
    python evaluate_recon.py recon_renders_top_solid -n 100
"""

import argparse
import json
from pathlib import Path

import numpy as np

from shapesgen import CLASS_NAMES_FR, data_path, read_ply, resolve, sample_surface, triangle_areas_and_normals


def nearest(query, ref, chunk=1024):
    """Distance et indice du point de ref le plus proche de chaque point de query (exact, par blocs)."""
    q, r = query.astype(np.float32), ref.astype(np.float32)
    rr = (r ** 2).sum(1)
    dist, idx = np.empty(len(q), np.float32), np.empty(len(q), np.int64)
    for s in range(0, len(q), chunk):
        b = q[s:s + chunk]
        d2 = (b ** 2).sum(1)[:, None] + rr[None, :] - 2 * b @ r.T
        j = d2.argmin(1)
        idx[s:s + chunk] = j
        dist[s:s + chunk] = np.sqrt(np.maximum(d2[np.arange(len(b)), j], 0))
    return dist, idx


def volume(vertices, faces):
    t = vertices[faces]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recon", help="nom dans shapes-datasets/recon/ ou chemin")
    ap.add_argument("-n", type=int, default=None, help="nombre de reconstructions évaluées")
    ap.add_argument("--n-recon", type=int, default=4000, help="points tirés sur la reconstruction")
    ap.add_argument("--n-gt", type=int, default=16000, help="points tirés sur le vrai maillage")
    ap.add_argument("--tol", type=float, default=0.5, help="seuil (mm) pour « bien placé »")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    folder = Path(resolve(args.recon, "recon"))
    meta = json.loads((folder / "index.json").read_text())
    items = meta["items"][:args.n]
    rng = np.random.default_rng(args.seed)

    acc, comp, inside, covered, vol_ratio = [], [], [], [], []
    conf = np.zeros((5, 5), np.int64)                       # vraie classe x classe reconstruite
    for it in items:
        rv, rf, rl = read_ply(folder / it["recon"])
        part = np.load(folder / f"{it['name']}_part.npy")
        gv, gf, gl = read_ply(data_path(it["mesh"]))

        top = part == 0                                        # seulement le dessus mesuré
        rp, _, rlab, _ = sample_surface(rv, rf[top], args.n_recon, rng, rl[top])
        gp, gn, glab, _ = sample_surface(gv, gf, args.n_gt, rng, gl)

        d_acc, j = nearest(rp, gp)
        acc.append(d_acc)
        inside.append((d_acc < args.tol).mean())
        np.add.at(conf, (glab[j], rlab), 1)

        up = gn[:, 2] > 0.1                                    # faces tournées vers la caméra
        d_comp, _ = nearest(gp[up], rp)
        comp.append(d_comp)
        covered.append((d_comp < args.tol).mean())
        if meta.get("solid"):
            vol_ratio.append(volume(rv, rf) / volume(gv, gf))

    acc, comp = np.concatenate(acc), np.concatenate(comp)
    print(f"{len(items)} reconstructions évaluées ({folder.name})\n")
    print(f"Précision    : médiane {np.median(acc):.3f} mm | moyenne {acc.mean():.3f} mm | "
          f"95 % des points à moins de {np.percentile(acc, 95):.2f} mm")
    print(f"               {100 * np.mean(inside):.1f} % des points reconstruits à moins de {args.tol} mm")
    print(f"Complétude   : médiane {np.median(comp):.3f} mm | {100 * np.mean(covered):.1f} % des surfaces "
          f"tournées vers le haut retrouvées à moins de {args.tol} mm")
    if vol_ratio:
        print(f"Volume       : {100 * np.mean(vol_ratio):.0f} % du vrai volume en moyenne "
              "(> 100 % = parties cachées « remplies »)")
    labels_ok = np.trace(conf) / conf.sum()
    print(f"\nLabels       : {100 * labels_ok:.2f} % des points ont la bonne classe")
    print(f"{'':<10}" + "".join(f"{c[:8]:>10}" for c in CLASS_NAMES_FR) + "   <- reconstruit")
    for i, c in enumerate(CLASS_NAMES_FR):
        row = 100 * conf[i] / max(conf[i].sum(), 1)
        print(f"{c:<10}" + "".join(f"{v:10.2f}" for v in row))

    result = {"n": len(items), "accuracy_median_mm": float(np.median(acc)),
              "accuracy_mean_mm": float(acc.mean()), "accuracy_p95_mm": float(np.percentile(acc, 95)),
              "accuracy_within_tol": float(np.mean(inside)), "completeness_median_mm": float(np.median(comp)),
              "completeness_within_tol": float(np.mean(covered)), "tol_mm": args.tol,
              "label_accuracy": float(labels_ok), "volume_ratio": float(np.mean(vol_ratio)) if vol_ratio else None,
              "confusion": conf.tolist()}
    (folder / "eval_recon.json").write_text(json.dumps(result, indent=1))
    print(f"\nRésultats sauvegardés dans {folder / 'eval_recon.json'}")


if __name__ == "__main__":
    main()
