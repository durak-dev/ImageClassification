"""Images in memory, class-balanced subsets and tf.data pipelines.

All images of a split are decoded once, resized to 64x64 and kept as a uint8 array (train 42,000 images = about
0.5 GB). A training subset is then just a list of row numbers, so every model trained on (n, seed) sees exactly
the same images."""
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import keras

from utils.funcs import balance_frame, split_dir, CORRECTED_LABELS_FILE


def _decode(paths, size):
    def load(path):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        return tf.cast(tf.round(tf.image.resize(img, (size, size))), tf.uint8)
    ds = tf.data.Dataset.from_tensor_slices(paths).map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(1024)
    return np.concatenate([batch.numpy() for batch in ds])


def load_images(data_dir, size=64, cache_dir=None):
    """{split: (images uint8 (N, size, size, 3), labels int32 (N,), frame)} for train / val / test, plus
    'classes' (class_id of label 0, 1, ...; sorted train class ids). The train frame has a column 'row' = position
    in the image array. Images come from data/<split>/images_deblurred/ (utils.autoencoder.ensure_deblurred).
    With cache_dir the arrays are saved as <cache_dir>/<split>_<size>_images_deblurred.npz and reused."""
    frames = {s: pd.read_csv(os.path.join(split_dir(data_dir, s, "labels"), CORRECTED_LABELS_FILE))
              for s in ("train", "val", "test")}
    classes = sorted(frames["train"]["class_id"].unique())
    to_label = {c: i for i, c in enumerate(classes)}
    folder = "images_deblurred"
    data = {"classes": classes}
    for split, frame in frames.items():
        frame = frame.reset_index(drop=True).assign(row=lambda f: np.arange(len(f)))
        labels = frame["class_id"].map(to_label)
        assert labels.notna().all(), f"{split} has classes that are not in train"
        cache = os.path.join(cache_dir, f"{split}_{size}_{folder}.npz") if cache_dir else None
        if cache and os.path.exists(cache):
            images = np.load(cache)["images"]
        else:
            paths = (os.path.join(data_dir, split, folder) + "/" + frame["filename"].astype(str)).values
            images = _decode(paths, size)
            if cache:
                os.makedirs(cache_dir, exist_ok=True)
                np.savez(cache, images=images)
        assert len(images) == len(frame)
        data[split] = (images, labels.values.astype("int32"), frame)
    return data


def keep_classes(data, classes):
    """load_images' output restricted to `classes` (class ids): labels renumbered 0, 1, ... in the order of `classes`,
    and the frames' 'row' renumbered to match the smaller image arrays."""
    to_label = {c: i for i, c in enumerate(classes)}
    out = {"classes": list(classes)}
    for split in ("train", "val", "test"):
        images, _, frame = data[split]
        keep = frame["class_id"].isin(classes).values
        frame = frame[keep].reset_index(drop=True).assign(row=lambda f: np.arange(len(f)))
        out[split] = (images[keep], frame["class_id"].map(to_label).values.astype("int32"), frame)
    return out


def balanced_subset(frame, n, seed):
    """n images of every class, no image twice (utils.funcs.balance_frame, 'undersample'). The same (n, seed)
    always gives the same images; n must not exceed the smallest class."""
    sub = balance_frame(frame, "undersample", target=n, seed=seed)
    counts = sub["class_id"].value_counts()
    assert counts.min() == counts.max() == n, f"not every class has {n} images"
    assert not sub["row"].duplicated().any(), "an image appears twice"
    return sub


def mix_batch(x, y, mixup_alpha=0.2, cutmix_alpha=1.0):
    """MixUp or CutMix (50/50 per batch) with a shuffled copy of the same batch. y: one-hot rows, mixed in the
    same proportion as the pixels (for CutMix: the share of the image the pasted rectangle covers)."""
    def beta(alpha):                                 # one draw from Beta(alpha, alpha), from two gamma draws
        a, b = tf.random.gamma([], alpha), tf.random.gamma([], alpha)
        return a / (a + b + 1e-8)

    perm = tf.random.shuffle(tf.range(tf.shape(x)[0]))
    x2, y2 = tf.gather(x, perm), tf.gather(y, perm)

    def mixup():
        lam = beta(mixup_alpha)
        return lam * x + (1.0 - lam) * x2, lam

    def cutmix():
        lam = beta(cutmix_alpha)
        h, w = tf.shape(x)[1], tf.shape(x)[2]
        ch = tf.cast(tf.cast(h, tf.float32) * tf.sqrt(1.0 - lam), tf.int32)
        cw = tf.cast(tf.cast(w, tf.float32) * tf.sqrt(1.0 - lam), tf.int32)
        cy, cx = tf.random.uniform([], 0, h, tf.int32), tf.random.uniform([], 0, w, tf.int32)
        y0, y1 = tf.maximum(cy - ch // 2, 0), tf.minimum(cy + ch // 2, h)
        x0, x1 = tf.maximum(cx - cw // 2, 0), tf.minimum(cx + cw // 2, w)
        rows, cols = tf.range(h)[:, None], tf.range(w)[None, :]
        box = tf.cast((rows >= y0) & (rows < y1) & (cols >= x0) & (cols < x1), x.dtype)[None, :, :, None]
        covered = tf.cast((y1 - y0) * (x1 - x0), tf.float32) / tf.cast(h * w, tf.float32)
        return x * (1.0 - box) + x2 * box, 1.0 - covered

    mixed, lam = tf.cond(tf.random.uniform([]) < 0.5, cutmix, mixup)
    return mixed, lam * y + (1.0 - lam) * y2


def to_dataset(images, labels, n_classes, shuffle=False, augment=False, seed=0, batch=128):
    """Batches of (float32 0-255 images, one-hot labels).
    shuffle: a new order every epoch. augment: a random horizontal flip and a random shift by up to 4 pixels per
    image (the border is mirrored), then MixUp or CutMix per batch. Without either, the images are used as they are."""
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch).map(lambda x, y: (tf.cast(x, tf.float32), tf.one_hot(y, n_classes)),
                             num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        move = keras.Sequential([keras.layers.RandomFlip("horizontal", seed=seed),
                                 keras.layers.RandomTranslation(4 / 64, 4 / 64, fill_mode="reflect", seed=seed)])
        ds = ds.map(lambda x, y: mix_batch(move(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
