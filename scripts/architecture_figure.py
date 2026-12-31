"""Paper-style figure of the CAMNet pipeline drawn with real AirSAS data and a real trained model.

Step 1 shows an actual delay-and-sum scene, the seven target patches cut from it, and a box mask.
Step 2 shows CAMNet on a held-out patch: its real feature maps, class activation map, class
probabilities, and the upsampled map against the box, and the weight map of the resonance loss.

The model is trained here on target positions 0-5 of every scene found and the figure shows a patch
from position 6, which it never saw. The checkpoint is cached, so later runs only redraw.

    python scripts/architecture_figure.py --data-root data/airsas/scenes
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.airsas import NOMINAL, cut_patches, load_image, scene_files, to_unit  # noqa: E402
from src.data.resonance import auto_resonance_box, box_to_mask  # noqa: E402
from src.models.cam_net import CAMNet, resonance_loss, resonance_weights, run_strips  # noqa: E402

EDGE, TRAP, LOSS, TXT, BOX = "#9aa3b5", "#d5dae3", "#f6d3c4", "#222222", "#00c8e0"
W, H = 12.0, 9.2  # figure inches


def train(x, m, y, epochs, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    model = CAMNet(1, 2, True, 8)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    X, M, Y = torch.tensor((x - 0.5) / 0.25)[:, None], torch.tensor(m), torch.tensor(y)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Y))
        for i in range(0, len(Y), 16):
            b = perm[i:i + 16]
            xb, mb = X[b], M[b]
            if np.random.rand() < 0.5:
                xb, mb = xb.flip(-1), mb.flip(-1)
            logits, cam = run_strips(model, xb, 8, "whole")
            loss = F.cross_entropy(logits, Y[b]) + resonance_loss(cam, mb, 0.5)
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {ep + 1}/{epochs}  loss {loss.item():.3f}", flush=True)
    return model.eval()


def locate(path):
    """Where cut_patches centres each target (same search), for drawing boxes on the scene."""
    mag = np.abs(load_image(path))
    out = []
    for r, c in NOMINAL:
        r0, c0 = max(r - 40, 0), max(c - 40, 0)
        sub = mag[r0:r + 40, c0:c + 40]
        pr, pc = np.unravel_index(sub.argmax(), sub.shape)
        out.append((pr + r0, pc + c0))
    return mag, out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", default=os.path.join(ROOT, "data", "airsas", "scenes"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--checkpoint", default=os.path.join(ROOT, "experiments", "figure_camnet.pt"))
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "figures", "camnet_architecture.png"))
    args = p.parse_args()

    files = scene_files(args.data_root)
    patches = [q for f in files for q in cut_patches(f)]
    x = np.stack([to_unit(q.image) for q in patches])
    y = np.array([1 if q.target == "t2" else 0 for q in patches])
    boxes = [([list(b)] if (b := auto_resonance_box(img)) and lab else []) for img, lab in zip(x, y)]
    m = np.stack([box_to_mask(b, img.shape) for b, img in zip(boxes, x)]).astype(np.float32)
    pos = np.array([q.position for q in patches])
    tr = pos != 6
    if os.path.exists(args.checkpoint):
        model = CAMNet(1, 2, False, 8); model.load_state_dict(torch.load(args.checkpoint)); model.eval()
    else:
        print(f"training on {tr.sum()} patches (positions 0-5), {args.epochs} epochs")
        model = train(x[tr], m[tr], y[tr], args.epochs)
        os.makedirs(os.path.dirname(args.checkpoint), exist_ok=True)
        torch.save(model.state_dict(), args.checkpoint)

    hollow_files = [f for f in files if os.path.basename(f).startswith("t2")]
    scene_path = hollow_files[0]
    scene_name = os.path.basename(scene_path)[:-3]
    idx = {q.name: i for i, q in enumerate(patches)}
    k = idx[f"{scene_name}_p6"]                      # held-out position
    solid_k = idx[[q.name for q in patches if q.target == "t1" and q.position == 6][0]]

    with torch.no_grad():
        xt = torch.tensor((x[k] - 0.5) / 0.25)[None, None]
        feats = model.features(xt)[0]                                  # 512 x h x w
        logits, cams = model(xt)
        prob = torch.softmax(logits, 1)[0].numpy()
        cam_coarse = cams[0, 1].numpy()
        cam_up = torch.sigmoid(F.interpolate(cams[:, 1:2], size=x[k].shape, mode="bilinear", align_corners=False))[0, 0].numpy()
        ps = torch.softmax(model(torch.tensor((x[solid_k] - 0.5) / 0.25)[None, None])[0], 1)[0].numpy()
    wdiff = (model.fc.weight[1] - model.fc.weight[0]).detach().numpy()
    top_ch = np.argsort(-wdiff * feats.mean((1, 2)).numpy())[:3]

    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, 1); ov.set_ylim(0, 1); ov.axis("off")

    def img_ax(x0, y0, w_in, img, cmap="gray", title=None, **kw):
        h_in = w_in * img.shape[0] / img.shape[1]
        a = fig.add_axes([x0, y0, w_in / W, h_in / H])
        a.imshow(img, cmap=cmap, interpolation=kw.pop("interp", "nearest"), **kw)
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_color(EDGE); s.set_linewidth(0.8)
        if title:
            a.set_title(title, fontsize=9, color=TXT, pad=3)
        return a, h_in / H

    def arrow(p0, p1, rad=0.0, ls="-"):
        ov.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12, color="#7d8698", lw=1.4,
                                     linestyle=ls, connectionstyle=f"arc3,rad={rad}"))

    def box(cx, cy, w, h, text, fc=TRAP, fs=9.5):
        ov.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                    fc=fc, ec=EDGE, lw=0.8))
        ov.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=TXT)

    def trap(x0, x1, cy, h0, h1, text):
        ov.add_patch(Polygon([[x0, cy - h0 / 2], [x1, cy - h1 / 2], [x1, cy + h1 / 2], [x0, cy + h0 / 2]],
                             fc=TRAP, ec="none"))
        ov.text((x0 + x1) / 2, cy, text, rotation=90, ha="center", va="center", fontsize=9.5, color=TXT)

    def panel(y0, y1, title):
        ov.add_patch(FancyBboxPatch((0.012, y0), 0.976, y1 - y0, boxstyle="round,pad=0,rounding_size=0.015",
                                    fc="none", ec="#c4c4c4", lw=1.2))
        ov.text(0.028, y1 - 0.028, title, fontsize=14, color=TXT, va="center")

    # ---------------- Step 1: data ----------------
    panel(0.655, 0.988, "Step 1: AirSAS scene  \u2192  target patches  \u2192  box mask")
    mag, centres = locate(scene_path)
    scene_db = np.clip(20 * np.log10(mag / mag.max() + 1e-12), -50, 0)
    a, h = img_ax(0.03, 0.69, 4.1, scene_db, interp="bilinear")
    for j, (r, c) in enumerate(centres):
        a.add_patch(Rectangle((c - 48, r - 24), 96, 128, fill=False, ec=BOX, lw=1))
        a.text(c - 46, r - 30, f"p{j}", color=BOX, fontsize=7)
    a.set_title(f"Real delay-and-sum image, {scene_name} (hollow spheres), range downward", fontsize=8.5, pad=3)
    arrow((0.385, 0.79), (0.425, 0.79))
    ov.text(0.405, 0.815, "cut\n128\u00d796", ha="center", fontsize=8, color=TXT)
    shown = [(f"{scene_name}_p0", "hollow, p0"), (f"{scene_name}_p4", "hollow, p4"),
             (patches[solid_k].name.replace("_p6", "_p0"), "solid, p0")]
    for j, (name, lab) in enumerate(shown):
        img_ax(0.435 + j * 0.088, 0.705, 0.9, x[idx[name]], title=lab)
    arrow((0.70, 0.79), (0.745, 0.79))
    ov.text(0.722, 0.815, "box\naround\ntail", ha="center", fontsize=8, color=TXT)
    i0 = idx[f"{scene_name}_p0"]
    a, _ = img_ax(0.755, 0.705, 0.9, x[i0], title="patch + box")
    for r0, r1, c0, c1 in boxes[i0]:
        a.add_patch(Rectangle((c0 - .5, r0 - .5), c1 - c0 + 1, r1 - r0 + 1, fill=False, ec=BOX, lw=1.5))
    img_ax(0.845, 0.705, 0.9, m[i0], cmap="gray", title="box mask")
    ov.text(0.80, 0.672, "solid (non-resonant) patches get an empty mask", fontsize=8, ha="center", color="#555")

    # ---------------- Step 2: model ----------------
    panel(0.012, 0.635, "Step 2: CAMNet (ResNet-18 + class activation map), trained with two losses")
    cy = 0.33
    a, h = img_ax(0.03, cy - 0.075, 1.0, x[k], title=f"input {scene_name}_p6\n(held-out position)")
    arrow((0.115, cy), (0.135, cy))
    trap(0.138, 0.192, cy, 0.20, 0.13, "ResNet-18\nconv1 \u2013 layer2")
    trap(0.198, 0.240, cy, 0.13, 0.13, "layer3 \u2013 layer4\n(stride removed)")
    arrow((0.243, cy), (0.262, cy))
    fh = 0.62 * feats.shape[1] / feats.shape[2] / H
    for j, ch in enumerate(top_ch[::-1]):
        img_ax(0.265 + j * 0.012, cy - fh / 2 + 0.015 - j * 0.015, 0.62, feats[ch].numpy(), cmap="viridis")
    ov.text(0.31, cy - 0.10, f"features {feats.shape[0]}\u00d7{feats.shape[1]}\u00d7{feats.shape[2]}\n(3 real channels shown)",
            ha="center", fontsize=8, color=TXT)
    arrow((0.345, cy), (0.385, cy))
    ov.text(0.365, cy + 0.015, "\u00d7 w$_{res}$", ha="center", fontsize=9, color=TXT)
    a, h = img_ax(0.39, cy - 0.055, 0.75, cam_coarse, cmap="magma", title="class activation\nmap 16\u00d712")

    # upper branch: classification
    arrow((0.455, cy + 0.04), (0.50, 0.50), rad=-0.2)
    box(0.545, 0.50, 0.085, 0.05, "average\n+ bias")
    arrow((0.588, 0.50), (0.605, 0.50))
    ab = fig.add_axes([0.655, 0.455, 0.085, 0.09])
    ab.barh([0, 1], prob, color=["#9aa3b5", "#e07b54"]); ab.set_xlim(0, 1)
    ab.set_yticks([0, 1], ["solid", "hollow"], fontsize=8); ab.tick_params(axis="x", labelsize=7)
    ab.set_title("P(class)", fontsize=8.5, pad=2)
    for i, v in enumerate(prob):
        ab.text(min(v + 0.03, 0.75), i, f"{v:.2f}", va="center", fontsize=7.5)
    arrow((0.748, 0.50), (0.778, 0.50))
    box(0.86, 0.50, 0.15, 0.06, "Cross-entropy\nvs. class label", fc=LOSS)

    # lower branch: resonance loss
    arrow((0.455, cy - 0.06), (0.50, 0.18), rad=0.2)
    ov.text(0.47, 0.20, "upsample", fontsize=8, color=TXT, ha="right")
    a, h = img_ax(0.51, 0.08, 1.0, x[k], title="map vs. box")
    a.imshow(cam_up, cmap="magma", alpha=0.55, vmin=0, vmax=1)
    for r0, r1, c0, c1 in boxes[k]:
        a.add_patch(Rectangle((c0 - .5, r0 - .5), c1 - c0 + 1, r1 - r0 + 1, fill=False, ec=BOX, lw=1.5))
    wmap = resonance_weights(torch.tensor(m[k])[None], 0.5)[0].numpy()
    img_ax(0.605, 0.08, 1.0, wmap, cmap="cividis", title="weight map\n(box \u00d7 depth)",
           norm=LogNorm(vmin=0.5, vmax=wmap.max()))
    ov.text(0.647, 0.058, f"box \u00d7{wmap.max() / 1:.0f}, rows 0.5 \u2192 1 with depth", fontsize=7.5, ha="center", color="#555")
    arrow((0.70, 0.14), (0.775, 0.14))
    box(0.86, 0.14, 0.15, 0.07, "Resonance loss\nweighted overlap\nwith the box", fc=LOSS, fs=9)

    arrow((0.86, 0.468), (0.86, 0.36)); arrow((0.86, 0.177), (0.86, 0.29))
    box(0.86, 0.325, 0.15, 0.055, "Total loss\nCE + \u03bb \u00b7 resonance loss", fc=LOSS)
    ov.text(0.975, 0.022, f"Model trained on positions 0\u20135 of {len(files)} scenes; position 6 never seen. "
            f"Solid p6 in the same run: P(hollow) = {ps[1]:.2f}.", fontsize=7.5, color="#555", ha="right")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200)
    fig.savefig(os.path.splitext(args.out)[0] + ".pdf")
    print("saved", args.out, f"| P(hollow) on {patches[k].name} = {prob[1]:.2f}, on {patches[solid_k].name} = {ps[1]:.2f}")


if __name__ == "__main__":
    main()
