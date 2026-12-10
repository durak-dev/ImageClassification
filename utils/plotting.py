"""All plotting functions of the project, in one place.

  Images     plot_images            a grid of images from a dataframe (preprocessing, label checks)
             show_expert_patches    which patches a pMoE expert picked on one image
  pMoE       show_patch_shares      how often each patch position is kept, per expert (heatmaps)

utils/funcs.py still offers plot_images and first_name (it imports them from here),
so older notebooks that do `from utils.funcs import *` keep working.
"""
import math

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def first_name(description):
    """'tabby, tabby cat' -> 'tabby'"""
    return str(description).split(',')[0]


def plot_images(data, path_col='path', title_cols=None, n=None, ncols=8,
                size=2, shuffle=False, seed=0, transform=None):
    """Plot images from a dataframe in a grid.

    title_cols: a column name or a list of column names to show above each image.
    n: how many images to show (default: all rows).
    shuffle: pick random rows instead of the first ones.
    transform: optional function applied to each image before showing it,
               e.g. transform=denoise_image to see the corrected version.
    """
    if shuffle:
        data = data.sample(frac=1, random_state=seed)
    if n is not None:
        data = data.head(n)
    if isinstance(title_cols, str):
        title_cols = [title_cols]

    nrows = math.ceil(len(data) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 1.1),
                             squeeze=False)
    axes = axes.flatten()

    for ax in axes:
        ax.axis('off')

    for i in range(len(data)):
        row = data.iloc[i]
        ax = axes[i]
        image = np.array(Image.open(row[path_col]).convert('RGB'))
        if transform is not None:
            image = transform(image)
        ax.imshow(image)
        if title_cols:
            title = '\n'.join(first_name(row[c]) for c in title_cols)
            ax.set_title(title, fontsize=8)

    plt.tight_layout()
    plt.show()


def show_expert_patches(image, top_idx, grid, expert=None, ax=None):
    """Draw which patches the pMoE experts picked for ONE image.
    image   : (size, size, 3) array
    top_idx : (k, l) patch numbers for this image  (= pmoe.kept_patches(...)[0][i])
    grid    : (H, W) patch grid                    (= pmoe.kept_patches(...)[1])
    expert  : None -> one panel per expert; or one expert number -> a single panel
    Each picked patch is outlined in the expert's colour (patch p is at row p // W, column p % W)."""
    size_h, size_w = image.shape[0], image.shape[1]
    grid_h, grid_w = grid
    cell_h, cell_w = size_h / grid_h, size_w / grid_w
    experts = range(top_idx.shape[0]) if expert is None else [expert]

    if ax is None:
        fig, axes = plt.subplots(1, len(experts), figsize=(3.2 * len(experts), 3.4), squeeze=False)
        axes = axes[0]
    else:
        axes = [ax]

    for a, e in zip(axes, experts):
        a.imshow(np.clip(image / 255.0 if image.max() > 1.5 else image, 0, 1))
        for p in top_idx[e]:
            row, col = divmod(int(p), grid_w)
            a.add_patch(plt.Rectangle((col * cell_w, row * cell_h), cell_w, cell_h,
                                      fill=False, edgecolor=f"C{e}", linewidth=2))
        a.set_title(f"expert {e}"); a.axis("off")
    if ax is None:
        plt.tight_layout(); plt.show()


def show_patch_shares(idx, grid):
    """Heatmaps of how often a pMoE layer keeps each patch position: all experts together, then each expert.
    idx  : (images, k, l) patch numbers  (= pmoe.kept_patches(...)[0])
    grid : (H, W) patch grid             (= pmoe.kept_patches(...)[1])
    All panels share one colour scale; a random choice would keep every position equally often (1 / (H * W))."""
    n = grid[0] * grid[1]
    maps = [np.bincount(idx.ravel(), minlength=n).reshape(grid) / idx.size]
    maps += [np.bincount(idx[:, e].ravel(), minlength=n).reshape(grid) / idx[:, e].size for e in range(idx.shape[1])]
    top = max(m.max() for m in maps)
    fig, axes = plt.subplots(math.ceil(len(maps) / 3), 3, figsize=(9, 3 * math.ceil(len(maps) / 3)), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= len(maps):
            continue
        ax.imshow(maps[k], cmap="Blues", vmin=0, vmax=top)
        for (r, c), v in np.ndenumerate(maps[k]):
            ax.text(c, r, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 * top else "black")
        ax.set_title("all experts" if k == 0 else f"expert {k - 1}")
    fig.suptitle(f"Share of the kept patches at each position (random choice: {1 / n:.0%} each)")
    plt.tight_layout(); plt.show()

