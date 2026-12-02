# shapes-recon

Reconstruire la forme 3D d'un objet à partir de sa **vue de dessus** : l'image colorée
(chaque couleur = une forme) et la carte de hauteur.

Version 1 : reconstruction géométrique, sans apprentissage. Chaque pixel devient un point 3D
(position + hauteur, en mm grâce aux paramètres de caméra), la grille de pixels est triangulée,
et chaque triangle prend la couleur de sa forme. Avec `--solid`, la surface est refermée par
des parois et un fond, comme une pièce posée sur la table.

Limite : une caméra au-dessus ne voit pas ce qui est sous un objet. C'est une reconstruction
2,5D (z = f(x, y)), pas un volume complet.

## Installation

```bash
conda activate ml-practice
pip install -r requirements.txt
```

## Pipeline

Les rendus doivent venir de la version de `shapes-2d/render_views.py` qui enregistre les
paramètres de caméra (`extent_mm`, `zmin_mm`, `zmax_mm`...).

```bash
python recon_heightfield.py renders_top --split test --solid
python evaluate_recon.py recon_renders_top_solid
```

Les `.ply` reconstruits (colorés) sont dans `shapes-datasets/recon/<nom>/`, à ouvrir dans
MeshLab à côté du maillage d'origine.

## Mesures

| Mesure | Question |
| --- | --- |
| Précision (mm) | La surface reconstruite est-elle au bon endroit ? |
| Complétude (mm) | Les surfaces visibles d'en haut sont-elles toutes retrouvées ? |
| Labels (%) | Chaque point a-t-il la bonne forme ? |
| Volume (%) | Quelle part du volume est retrouvée (avec `--solid`) ? |

## Pistes

1. Partir des masques **prédits** par le U-Net de shapes-2d, et des hauteurs **débruitées**.
2. Ajuster une forme géométrique par région (sphère, cylindre, cube, pyramide) : on retrouve
   alors aussi la partie cachée, et des paramètres (rayon, côté, hauteur).
3. Combiner plusieurs vues pour reconstruire les côtés.
