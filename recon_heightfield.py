"""
shapes-recon, version 1 : reconstruire la forme 3D à partir d'une vue de dessus.

Entrées (pour chaque image, produites par shapes-2d/render_views.py) :
    masks_color/<nom>.png   image COLORÉE : la couleur dit quelle forme est où
    depth/<nom>.png         carte de hauteur : clair = proche de la caméra
    index.csv               paramètres de la caméra (pixels -> millimètres)

Étapes :
  1. couleur -> classe   : chaque pixel prend la classe dont la couleur est la plus proche
  2. hauteur -> mm       : le niveau de gris redonne l'altitude réelle
  3. pixel -> point 3D   : la position du pixel redonne x et y en mm
  4. maillage            : 2 triangles par carré de 4 pixels voisins (champ de hauteur)
  5. solide (--solid)    : on referme par des parois et un fond, comme une pièce posée sur la table
  6. couleur des faces   : la classe majoritaire de leurs 3 sommets

Limite à connaître : une caméra au-dessus ne voit pas ce qui est SOUS un objet
(le dessous d'une sphère, une pyramide accrochée sur le côté vue par la tranche).
C'est une reconstruction 2,5D : une surface z = f(x, y), pas un volume complet.

    python recon_heightfield.py renders_top --split test -n 20
    python recon_heightfield.py renders_top --split test --solid --out recon_top_solid
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from shapesgen import CLASS_COLORS, CLASS_COLORS_2D, data_path, resolve, write_mesh_ply


# ---------------------------------------------------------------------------
# 1-3 : images -> points 3D labellisés
# ---------------------------------------------------------------------------
def colors_to_labels(rgb):
    """Image colorée [H, W, 3] -> classe par pixel (0 = fond, 1..5 = formes).
    Couleur la plus proche : robuste à une légère compression ou un flou."""
    pal = CLASS_COLORS_2D.astype(np.float32)                          # [6, 3]
    d = ((rgb[..., None, :].astype(np.float32) - pal) ** 2).sum(-1)   # [H, W, 6]
    return d.argmin(-1).astype(np.int64)


def pixels_to_world(row, depth_u8):
    """-> (xyz [H, W, 3] en mm, masque des pixels mesurés [H, W])."""
    size = int(row["size"])
    extent, zmin, zmax = float(row["extent_mm"]), float(row["zmin_mm"]), float(row["zmax_mm"])
    center = np.array([float(row["center_x"]), float(row["center_y"]), float(row["center_z"])])
    az = np.radians(float(row["azimuth_deg"]))

    v, u = np.mgrid[0:size, 0:size].astype(np.float64)
    x_cam = ((u + 0.5) / size - 0.5) * 2 * extent          # inverse de la projection du rendu
    y_cam = (0.5 - (v + 0.5) / size) * 2 * extent
    d = depth_u8.astype(np.float64)
    z_cam = zmin + (d - 40.0) / 215.0 * (zmax - zmin)        # inverse de l'encodage 40..255
    measured = d > 0

    c, s = np.cos(az), np.sin(az)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])   # même rotation que le rendu
    cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    world = cam @ R + center                                  # R^T appliqué à chaque point
    return world, measured


# ---------------------------------------------------------------------------
# 4-6 : points -> maillage
# ---------------------------------------------------------------------------
def heightfield_mesh(xyz, labels, valid, solid=False, floor_z=None):
    """Triangule la grille de pixels valides. Renvoie (vertices, faces, face_labels 0..4,
    face_part) avec face_part = 0 dessus, 1 paroi, 2 fond."""
    H, W = valid.shape
    idx = -np.ones((H, W), dtype=np.int64)
    idx[valid] = np.arange(valid.sum())
    verts = xyz[valid]
    vlab = labels[valid] - 1                                  # classes 3D : 0..4

    a, b = idx[:-1, :-1], idx[:-1, 1:]                        # carrés de 4 pixels voisins
    c, d = idx[1:, :-1], idx[1:, 1:]
    full = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
    # image : y vers le bas -> ordre (a, c, b) pour des normales vers le haut (+z)
    tris = np.concatenate([np.stack([a[full], c[full], b[full]], 1),
                           np.stack([b[full], c[full], d[full]], 1)])
    parts = [np.zeros(len(tris), np.int64)]
    faces = [tris]

    if solid:
        n = len(verts)
        floor = verts.min(axis=0)[2] if floor_z is None else floor_z
        bottom = verts.copy()
        bottom[:, 2] = floor
        verts = np.vstack([verts, bottom])
        vlab = np.concatenate([vlab, vlab])
        faces.append(tris[:, ::-1] + n)                       # fond : même grille, retournée
        parts.append(np.full(len(tris), 2))
        # parois : sur chaque arête de bord du dessus (utilisée par un seul triangle)
        e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        key = np.sort(e, axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        border = e[cnt[inv.ravel()] == 1]                     # orientées comme dans leur triangle
        p, q = border[:, 0], border[:, 1]
        walls = np.concatenate([np.stack([q, p, p + n], 1), np.stack([q, p + n, q + n], 1)])
        faces.append(walls)
        parts.append(np.ones(len(walls), np.int64))

    faces = np.concatenate(faces)
    part = np.concatenate(parts)
    l0, l1, l2 = vlab[faces].T                                # classe majoritaire des 3 sommets
    face_labels = np.where(l1 == l2, l1, l0)
    return verts, faces, face_labels, part


def reconstruct(renders, row, solid=False):
    rgb = np.array(Image.open(renders / row["mask"].replace("masks/", "masks_color/")).convert("RGB"))
    depth = np.array(Image.open(renders / row["depth"]))
    labels = colors_to_labels(rgb)
    xyz, measured = pixels_to_world(row, depth)
    valid = measured & (labels > 0)
    # le plan de la table = le point le plus bas de l'objet, connu de la caméra (zmin)
    floor_z = float(row["zmin_mm"]) + float(row["center_z"])
    return heightfield_mesh(xyz, labels, valid, solid=solid, floor_z=floor_z)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", help="rendus vue de dessus : nom dans shapes-datasets/renders/ ou chemin")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("-n", type=int, default=None, help="nombre d'images (défaut : toutes)")
    ap.add_argument("--solid", action="store_true", help="refermer par des parois et un fond")
    ap.add_argument("--out", default=None, help="nom dans shapes-datasets/recon/ (défaut : recon_<rendus>)")
    args = ap.parse_args()

    renders = Path(resolve(args.renders, "renders"))
    with open(renders / "index.csv", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == args.split]
    if not rows or "extent_mm" not in rows[0]:
        raise SystemExit(f"{renders} n'a pas les paramètres de caméra : relancer shapes-2d/render_views.py "
                         "(version qui enregistre extent_mm, zmin_mm, zmax_mm...)")
    if float(rows[0]["elevation_deg"]) != 90.0:
        raise SystemExit("Ces rendus ne sont pas en vue de dessus")
    rows = rows[:args.n]
    out = Path(resolve(args.out or f"recon_{renders.name}{'_solid' if args.solid else ''}", "recon"))
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    index = []
    for i, row in enumerate(rows):
        verts, faces, flab, part = reconstruct(renders, row, args.solid)
        name = Path(row["image"]).stem
        write_mesh_ply(out / f"{name}.ply", verts, faces, CLASS_COLORS[flab], flab)
        np.save(out / f"{name}_part.npy", part.astype(np.uint8))   # dessus / paroi / fond
        index.append({"name": name, "recon": f"{name}.ply", "mesh": row["mesh"],
                      "n_vertices": int(len(verts)), "n_faces": int(len(faces))})
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print(f"{i + 1}/{len(rows)} reconstructions | {time.time() - t0:.0f}s")

    (out / "index.json").write_text(json.dumps({"renders": str(renders.resolve()), "split": args.split,
                                                "solid": args.solid, "items": index}, indent=1))
    print(f"\nMaillages reconstruits (.ply colorés) dans {out}")
    print("-> à ouvrir dans MeshLab, à côté du maillage d'origine (colonne mesh de index.json)")


if __name__ == "__main__":
    main()
