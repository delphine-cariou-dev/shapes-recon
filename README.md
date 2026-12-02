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

## Version 2 — régression des paramètres par CNN

La vue de dessus ne montre pas les côtés ni le dessous : la version 1 les « invente » en
tirant des murs verticaux. La version 2 apprend un **a priori** à partir des maillages
d'origine : un CNN prédit les paramètres de l'objet (pavé + 4 formes), et on reconstruit
l'objet **complet**, parties cachées comprises.

| Sortie du CNN | Type | Cible (dans le `.json` du maillage) |
| --- | --- | --- |
| Centre et dimensions du pavé | régression | `box` |
| Face portant chaque forme (6 choix) | classification | `face` |
| Position, tailles, enfoncement | régression | `anchor`, `radius`/`side`/`base`/`height`, `penetration` |
| Rotation du cube et de la pyramide | régression de (cos 4θ, sin 4θ) | `rotation_deg` (symétrie de 90°) |

Choix techniques : longueurs prédites en fractions d'image (divisées par `extent_mm`),
**CoordConv** (canaux x, y en entrée) et carte finale aplatie plutôt que moyennée, pour
garder la position ; loss = SmoothL1 + 0,2 × cross-entropy.

```bash
python train_params.py renders_top --num-workers 4
python recon_params.py renders_top --ckpt checkpoints_params_renders_top/best_params.pth --compare recon_renders_top_solid
```

`recon_params.py` écrit les maillages complets (et les paramètres prédits en `.json`) dans
`shapes-datasets/recon/params_<rendus>/`, puis compare v2 et v1 sur **toute** la surface du
vrai objet (distance de Chamfer, en mm).

## Pistes

1. Partir des masques **prédits** par le U-Net de shapes-2d, et des hauteurs **débruitées**.
2. Ajuster une forme géométrique par région (moindres carrés, sans apprentissage) et comparer
   à la version 2.
3. Combiner plusieurs vues pour reconstruire les côtés.
4. Prédire les paramètres à partir d'images bruitées, ou débruitées.
