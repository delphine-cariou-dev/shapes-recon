"""
Version 2 de shapes-recon : la scène décrite par des PARAMÈTRES.

Un objet = un pavé + 4 formes (cylindre, sphère, cube, pyramide), chacune une seule fois.
Le .json du maillage d'origine donne tous les paramètres exacts : ce sont les CIBLES
que le réseau apprend à prédire depuis la vue de dessus.

Repère : celui de la CAMÉRA (origine au centre de l'image, axes x, y de l'image, z vers
le haut). Toutes les longueurs sont divisées par extent_mm (demi-largeur de l'image en mm) :
le réseau prédit des fractions d'image, sans avoir à deviner le zoom. On remultiplie ensuite.

Vecteur de sortie du réseau (TARGET_LAYOUT) :
    box_center (3), box_dims (3)
    pour chaque forme : face (6 logits, classification), anchor (3), tailles..., rotation
"""

import sys
from pathlib import Path

import numpy as np

import shapesgen

# Les fonctions de construction des formes vivent dans shapes-datagen/generate_data.py
sys.path.insert(0, str(Path(shapesgen.__file__).resolve().parents[1]))
import generate_data as gd  # noqa: E402

SHAPES = ["cylinder", "sphere", "cube", "pyramid"]
FACES = ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
FACE_TO_AXIS = {"+X": (0, 1), "-X": (0, -1), "+Y": (1, 1), "-Y": (1, -1), "+Z": (2, 1), "-Z": (2, -1)}
SIZE_KEYS = {"cylinder": ["radius", "height"], "sphere": ["radius"],
             "cube": ["side"], "pyramid": ["base", "height"]}
HAS_ANGLE = {"cylinder": False, "sphere": False, "cube": True, "pyramid": True}
LABEL_OF = {"box": 0, "cylinder": 1, "sphere": 2, "cube": 3, "pyramid": 4}


def _layout():
    """Nom et taille de chaque bloc de la sortie, dans l'ordre."""
    lay = [("box_center", 3), ("box_dims", 3)]
    for s in SHAPES:
        lay.append((f"{s}_face", len(FACES)))                          # classification
        lay.append((f"{s}_anchor", 3))
        lay.append((f"{s}_sizes", len(SIZE_KEYS[s]) + 1))              # + enfoncement
        if HAS_ANGLE[s]:
            lay.append((f"{s}_angle", 2))                               # cos 4θ, sin 4θ
    return lay


TARGET_LAYOUT = _layout()
OUT_DIM = sum(n for _, n in TARGET_LAYOUT)


def slices():
    out, i = {}, 0
    for name, n in TARGET_LAYOUT:
        out[name] = slice(i, i + n)
        i += n
    return out


SLICES = slices()


# ---------------------------------------------------------------------------
# .json + caméra  ->  cibles (fractions d'image, repère caméra)
# ---------------------------------------------------------------------------
def encode(meta, cam):
    """meta : contenu du .json ; cam : ligne de index.csv (center_*, extent_mm).
    Renvoie (regression [OUT_DIM] float32, faces {forme: indice}).
    Les blocs *_face de la régression restent à 0 (ils sont traités à part)."""
    ext = float(cam["extent_mm"])
    center = np.array([float(cam["center_x"]), float(cam["center_y"]), float(cam["center_z"])])
    y = np.zeros(OUT_DIM, np.float32)
    b = meta["box"]
    y[SLICES["box_center"]] = (np.zeros(3) - center) / ext          # le pavé est à l'origine du .json
    y[SLICES["box_dims"]] = np.array([b["length_x"], b["width_y"], b["height_z"]]) / ext
    faces = {}
    by_type = {o["type"]: o for o in meta["objects"]}
    for s in SHAPES:
        o = by_type[s]
        faces[s] = FACES.index(o["face"])
        y[SLICES[f"{s}_anchor"]] = (np.array(o["anchor"]) - center) / ext
        y[SLICES[f"{s}_sizes"]] = np.array([o[k] for k in SIZE_KEYS[s]] + [o["penetration"]]) / ext
        if HAS_ANGLE[s]:
            t = np.radians(o["rotation_deg"]) * 4                       # symétrie de 90°
            y[SLICES[f"{s}_angle"]] = [np.cos(t), np.sin(t)]
    return y, faces


def decode(pred, face_idx, cam):
    """Sortie du réseau (une image) -> paramètres en mm, repère caméra."""
    ext = float(cam["extent_mm"])
    p = {"box_center": pred[SLICES["box_center"]] * ext,
         "box_dims": np.abs(pred[SLICES["box_dims"]]) * ext, "shapes": {}}
    for s in SHAPES:
        sizes = np.abs(pred[SLICES[f"{s}_sizes"]]) * ext
        d = {"face": FACES[face_idx[s]], "anchor": pred[SLICES[f"{s}_anchor"]] * ext,
             "penetration": float(sizes[-1])}
        d.update({k: float(v) for k, v in zip(SIZE_KEYS[s], sizes[:-1])})
        if HAS_ANGLE[s]:
            c, si = pred[SLICES[f"{s}_angle"]]
            d["rotation"] = float(np.arctan2(si, c) / 4)
        else:
            d["rotation"] = 0.0
        p["shapes"][s] = d
    return p


# ---------------------------------------------------------------------------
# paramètres -> maillage (mêmes constructions que generate_data.py)
# ---------------------------------------------------------------------------
def build_mesh(params, sphere_subdiv=2, cyl_segments=16, union=True):
    """Renvoie (vertices, faces, face_labels) dans le repère caméra (mm)."""
    L, W, H = params["box_dims"]
    bc = params["box_center"]
    half = np.array([L, W, H]) / 2
    v, f = gd.make_box(L, W, H)
    parts, labels = [(v + bc, f)], [LABEL_OF["box"]]
    for s, d in params["shapes"].items():
        axis, sign = FACE_TO_AXIS[d["face"]]
        R, a1, a2 = gd.face_frame(axis, sign)
        depth, th = d["penetration"], d["rotation"]
        if s == "sphere":
            r = d["radius"]
            v, f = gd.make_icosphere(r, sphere_subdiv)
            v = v + [0, 0, r - depth]
        elif s == "cylinder":
            v, f = gd.make_cylinder(d["radius"], d["height"], cyl_segments)
            v = v - [0, 0, depth]
        elif s == "cube":
            c = d["side"]
            v, f = gd.make_box(c, c, c)
            v = (gd.rot_z(th) @ v.T).T + [0, 0, c / 2 - depth]
        else:
            v, f = gd.make_pyramid(d["base"], d["height"])
            v = (gd.rot_z(th) @ v.T).T - [0, 0, depth]
        anchor = np.array(d["anchor"], dtype=float)
        anchor[axis] = bc[axis] + sign * half[axis]       # posé exactement sur la face prédite
        parts.append(((R @ v.T).T + anchor, f))
        labels.append(LABEL_OF[s])

    if union:
        v, f, _ = gd.boolean_union(parts)
    else:
        vs, fs, off = [], [], 0
        for pv, pf in parts:
            vs.append(pv)
            fs.append(pf + off)
            off += len(pv)
        v, f = np.vstack(vs), np.vstack(fs)
    return v, f, gd.label_faces(v, f, parts, labels)
