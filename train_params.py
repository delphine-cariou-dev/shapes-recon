"""
Version 2 de shapes-recon : un CNN prédit les PARAMÈTRES de l'objet depuis la vue de dessus.

Entrée  : image grise + carte de hauteur [2, H, W] + 2 canaux de coordonnées (CoordConv)
          + (zmin, zmax) de la caméra
Sortie  : 56 nombres (voir params.py)
            - classification : sur quelle face du pavé est chaque forme (6 choix)
            - régression     : dimensions du pavé, position / taille / enfoncement /
                               rotation de chaque forme (fractions d'image)
Loss    : SmoothL1 (régression) + cross-entropy (faces)
Cibles  : les .json des maillages d'origine (apprentissage supervisé)

    python train_params.py renders_top --epochs 2          # essai
    python train_params.py renders_top --num-workers 4     # vrai entraînement
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import params as P
from shapesgen import data_path, resolve

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Données
# ---------------------------------------------------------------------------
def cam_vector(row):
    ext = float(row["extent_mm"])
    return np.array([float(row["zmin_mm"]) / ext, float(row["zmax_mm"]) / ext], np.float32)


class ParamDataset(Dataset):
    def __init__(self, renders, rows):
        self.renders, self.rows = Path(renders), rows
        self.meta = [json.loads(data_path(r["mesh"]).with_suffix(".json").read_text()) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        gray = np.array(Image.open(self.renders / r["image"]), np.float32) / 255
        depth = np.array(Image.open(self.renders / r["depth"]), np.float32) / 255
        y, faces = P.encode(self.meta[i], r)
        face_t = torch.tensor([faces[s] for s in P.SHAPES])
        return (torch.from_numpy(np.stack([gray, depth])), torch.from_numpy(cam_vector(r)),
                torch.from_numpy(y), face_t, torch.tensor(float(r["extent_mm"])))


# ---------------------------------------------------------------------------
# Modèle
# ---------------------------------------------------------------------------
def block(c_in, c_out):
    """Conv 3x3 (stride 2 : divise la taille par 2) -> BN -> ReLU -> Conv 3x3 -> BN -> ReLU"""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(True))


class ParamNet(nn.Module):
    """CNN : 6 réductions de taille (256 -> 4), puis un MLP sur la carte 4x4 APLATIE.
    On n'utilise pas de moyenne globale (global average pooling) : elle effacerait
    la POSITION des formes, qu'on veut justement prédire."""

    def __init__(self, in_ch=2, width=32, out_dim=P.OUT_DIM, image_size=256):
        super().__init__()
        ch = [in_ch + 2, width, 2 * width, 4 * width, 8 * width, 8 * width, 8 * width]
        self.encoder = nn.Sequential(*[block(a, b) for a, b in zip(ch[:-1], ch[1:])])
        side = image_size // 64
        self.head = nn.Sequential(
            nn.Linear(ch[-1] * side * side + 2, 512), nn.ReLU(True), nn.Dropout(0.2),
            nn.Linear(512, 256), nn.ReLU(True), nn.Linear(256, out_dim))

    def forward(self, x, cam):
        b, _, h, w = x.shape
        ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
        feat = self.encoder(torch.cat([x, xs, ys], 1))           # CoordConv : x, y en entrée
        return self.head(torch.cat([feat.flatten(1), cam], 1))  # + zmin, zmax de la caméra


def split_output(out):
    """-> (régression [B, OUT_DIM] avec les logits de face mis à 0, logits [B, 4, 6])"""
    reg = out.clone()
    logits = []
    for s in P.SHAPES:
        sl = P.SLICES[f"{s}_face"]
        logits.append(out[:, sl])
        reg[:, sl] = 0
    return reg, torch.stack(logits, 1)


# ---------------------------------------------------------------------------
def run_epoch(model, loader, device, optimizer=None, face_weight=0.2):
    train = optimizer is not None
    model.train(train)
    tot = {"loss": 0.0, "reg": 0.0, "face_acc": 0.0, "n": 0}
    with torch.set_grad_enabled(train):
        for x, cam, y, faces, _ in loader:
            x, cam, y, faces = x.to(device), cam.to(device), y.to(device), faces.to(device)
            out = model(x, cam)
            reg, logits = split_output(out)
            l_reg = F.smooth_l1_loss(reg, y, beta=0.02)
            l_face = F.cross_entropy(logits.reshape(-1, len(P.FACES)), faces.reshape(-1))
            loss = l_reg + face_weight * l_face
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            n = x.size(0)
            tot["loss"] += loss.item() * n
            tot["reg"] += l_reg.item() * n
            tot["face_acc"] += (logits.argmax(-1) == faces).float().mean().item() * n
            tot["n"] += n
    return {k: v / tot["n"] for k, v in tot.items() if k != "n"}


@torch.no_grad()
def param_errors(model, loader, device):
    """Erreurs moyennes en MM (fractions d'image x extent) par groupe de paramètres."""
    model.eval()
    sums, n = {}, 0
    face_ok = np.zeros(len(P.SHAPES))
    for x, cam, y, faces, ext in loader:
        out = model(x.to(device), cam.to(device)).cpu()
        reg, logits = split_output(out)
        ext = ext[:, None]
        for name, sl in P.SLICES.items():
            if name.endswith("_face") or name.endswith("_angle"):
                continue
            err = ((reg[:, sl] - y[:, sl]).abs() * ext).mean(1)
            sums[name] = sums.get(name, 0.0) + err.sum().item()
        face_ok += (logits.argmax(-1) == faces).float().sum(0).numpy()
        n += len(x)
    res = {k: v / n for k, v in sums.items()}
    res.update({f"{s}_face_acc": float(face_ok[i] / n) for i, s in enumerate(P.SHAPES)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders", help="rendus vue de dessus avec paramètres de caméra (nom ou chemin)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out", default=None, help="défaut : checkpoints_params_<rendus>")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renders = Path(resolve(args.renders, "renders"))
    with open(renders / "index.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if "extent_mm" not in rows[0] or float(rows[0]["elevation_deg"]) != 90.0:
        raise SystemExit("Il faut des rendus en vue de dessus AVEC paramètres de caméra "
                         "(shapes-2d/render_views.py récent)")
    size = int(rows[0]["size"])
    out = Path(args.out) if args.out else HERE / f"checkpoints_params_{renders.name}"
    out.mkdir(parents=True, exist_ok=True)

    sets = {s: ParamDataset(renders, [r for r in rows if r["split"] == s]) for s in ("train", "val", "test")}
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    loaders = {"train": DataLoader(sets["train"], shuffle=True, drop_last=True, **common),
               "val": DataLoader(sets["val"], **common), "test": DataLoader(sets["test"], **common)}

    model = ParamNet(2, args.width, P.OUT_DIM, size).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    config = {"width": args.width, "image_size": size, "renders": str(renders.resolve()),
              "out_dim": P.OUT_DIM}
    print(f"device {device} | {n_par:,} paramètres | train {len(sets['train'])} / val {len(sets['val'])} "
          f"/ test {len(sets['test'])} | sortie {P.OUT_DIM} nombres\n")

    best = float("inf")
    with open(out / "history_params.csv", "w", newline="") as fh:
        log = csv.writer(fh)
        log.writerow(["epoch", "lr", "train_loss", "val_loss", "val_reg", "val_face_acc"])
        for epoch in range(1, args.epochs + 1):
            t0, lr = time.time(), optimizer.param_groups[0]["lr"]
            tr = run_epoch(model, loaders["train"], device, optimizer)
            va = run_epoch(model, loaders["val"], device)
            scheduler.step()
            improved = va["loss"] < best
            if improved:
                best = va["loss"]
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "config": config},
                           out / "best_params.pth")
            log.writerow([epoch, lr, tr["loss"], va["loss"], va["reg"], va["face_acc"]])
            fh.flush()
            print(f"ep {epoch:3d} | lr {lr:.1e} | train {tr['loss']:.4f} | val {va['loss']:.4f} "
                  f"(régression {va['reg']:.4f}, faces {100 * va['face_acc']:.1f} %) | "
                  f"{time.time() - t0:5.1f}s {'*' if improved else ''}")

    ckpt = torch.load(out / "best_params.pth", map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    err = param_errors(model, loaders["test"], device)
    print(f"\n=== TEST (best_params.pth, époque {ckpt['epoch']}) : erreur moyenne en mm ===")
    for k, v in err.items():
        print(f"  {k:<22}: {100 * v:.1f} % bonnes faces" if k.endswith("face_acc") else f"  {k:<22}: {v:.2f} mm")
    (out / "eval_params.json").write_text(json.dumps(err, indent=1))


if __name__ == "__main__":
    main()
