"""Denoising autoencoder: an encoder–decoder with skip connections (U-Net style) whose encoder is a frozen
ImageNet VGG16. Used in Preprocessing.ipynb, section 5b.

The dataset has no (distorted, clean) pairs, so they are made: clean images are distorted on purpose
(degrade_image) and the network learns to undo the distortion.
"""
import io
import os
import shutil

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input

from utils.funcs import split_dir, materialize_splits, SPLITS

KINDS = ('untouched', 'noise', 'blur', 'noise+blur')
WEIGHTS_FILE = os.path.join('autoencoder_deblurring', 'vgg16_unet_decoder.npz')   # relative to the project root


# ---------------------------------------------------------------------------
# Loading images
# ---------------------------------------------------------------------------

def load_images(paths):
    """Read image files into one uint8 array (N, 64, 64, 3). Grayscale files get 3 channels."""
    return np.stack([np.array(Image.open(p).convert('RGB')) for p in paths])


# ---------------------------------------------------------------------------
# Synthetic distortion
# ---------------------------------------------------------------------------

def degrade_image(image, kind, rng, noise_sigma=(10, 40), blur_sigma=(1.6, 2.8),
                  jpeg_prob=0.5, jpeg_quality=(70, 95)):
    """Distort a clean uint8 RGB image, in the order distortion happens to real photos:

    1. blur  (kind 'blur' or 'noise+blur'): Gaussian blur, sigma drawn from blur_sigma (pixels).
    2. noise (kind 'noise' or 'noise+blur'): Gaussian grain on every pixel and channel,
       sigma drawn from noise_sigma (gray levels, 0-255).
    3. JPEG  (distorted kinds, with probability jpeg_prob): saved as JPEG at a quality drawn from
       jpeg_quality and read back. The dataset files are JPEGs, so real grain has been through
       JPEG compression; this makes the synthetic grain look the same.
    'untouched' returns the image unchanged, so the model also learns to leave good images alone.
    rng: np.random.default_rng(seed), so the distortion is reproducible.
    """
    x = image.astype(np.float32)
    if kind in ('blur', 'noise+blur'):
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(*blur_sigma))
    if kind in ('noise', 'noise+blur'):
        x = x + rng.normal(0, rng.uniform(*noise_sigma), x.shape)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if kind != 'untouched' and rng.random() < jpeg_prob:
        buffer = io.BytesIO()
        Image.fromarray(x).save(buffer, format='JPEG', quality=int(rng.integers(jpeg_quality[0], jpeg_quality[1] + 1)))
        x = np.array(Image.open(buffer))
    return x


def make_pairs(clean, kinds, seed, **distortion):
    """Distort every image of a uint8 array (N, 64, 64, 3).
    kinds: one kind for all images, or a list with one kind per image.
    Returns the distorted uint8 array (same order as clean)."""
    rng = np.random.default_rng(seed)
    if isinstance(kinds, str):
        kinds = [kinds] * len(clean)
    return np.stack([degrade_image(img, kind, rng, **distortion) for img, kind in zip(clean, kinds)])


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_vgg_unet():
    """Encoder–decoder with skip connections (U-Net style) whose encoder is a frozen ImageNet VGG16
    (input and output: 64x64x3 images in [0, 1]).

    encoder: VGG16 without its classifier, frozen (transfer learning, Class 17).
             Its feature maps at 64, 32, 16 and 8 pixels are the skip connections;
             block5 (4x4x512) is the bottleneck.
    decoder: four times: upsample x2 -> concatenate the encoder map of the same size (skip
             connection, Classes 21-22) -> batch normalization -> two 3x3 convolutions.
             Batch normalization brings the VGG16 features (values in the hundreds) and the
             decoder features to one scale, which keeps training stable.
    output:  a 1x1 convolution predicts a correction that is added to the input image (residual
             output), so parts that are fine only need a correction of zero. It starts with zero
             weights, so training starts from 'change nothing'.
    """
    vgg = VGG16(weights='imagenet', include_top=False, input_shape=(64, 64, 3))
    vgg.trainable = False
    skip_names = ['block1_conv2', 'block2_conv2', 'block3_conv3', 'block4_conv3']
    encoder = keras.Model(vgg.input, [vgg.get_layer(n).output for n in skip_names + ['block5_conv3']],
                          name='vgg16_encoder')

    inputs = keras.Input((64, 64, 3))                                  # values 0-1
    x = layers.Lambda(lambda t: preprocess_input(t * 255.0), name='vgg_preprocess')(inputs)

    # ENCODER: skip maps e1 (64 x 64), e2 (32 x 32), e3 (16 x 16), e4 (8 x 8) and the 4 x 4 bottleneck.
    # The frozen VGG16 always runs in inference mode (training=False, Class 17).
    e1, e2, e3, e4, bottleneck = encoder(x, training=False)

    # DECODER WITH SKIP CONNECTIONS

    # 4 x 4 -> 8 x 8
    d4 = layers.UpSampling2D(2)(bottleneck)
    d4 = layers.Concatenate(name='skip_connection_4')([d4, e4])
    d4 = layers.BatchNormalization()(d4)
    d4 = layers.Conv2D(256, 3, padding='same', activation='relu')(d4)
    d4 = layers.Conv2D(256, 3, padding='same', activation='relu')(d4)

    # 8 x 8 -> 16 x 16
    d3 = layers.UpSampling2D(2)(d4)
    d3 = layers.Concatenate(name='skip_connection_3')([d3, e3])
    d3 = layers.BatchNormalization()(d3)
    d3 = layers.Conv2D(128, 3, padding='same', activation='relu')(d3)
    d3 = layers.Conv2D(128, 3, padding='same', activation='relu')(d3)

    # 16 x 16 -> 32 x 32
    d2 = layers.UpSampling2D(2)(d3)
    d2 = layers.Concatenate(name='skip_connection_2')([d2, e2])
    d2 = layers.BatchNormalization()(d2)
    d2 = layers.Conv2D(64, 3, padding='same', activation='relu')(d2)
    d2 = layers.Conv2D(64, 3, padding='same', activation='relu')(d2)

    # 32 x 32 -> 64 x 64
    d1 = layers.UpSampling2D(2)(d2)
    d1 = layers.Concatenate(name='skip_connection_1')([d1, e1])
    d1 = layers.BatchNormalization()(d1)
    d1 = layers.Conv2D(32, 3, padding='same', activation='relu')(d1)
    d1 = layers.Conv2D(32, 3, padding='same', activation='relu')(d1)

    # starts at zero: before training the model returns its input unchanged
    correction = layers.Conv2D(3, 1, kernel_initializer='zeros', name='correction')(d1)
    outputs = layers.Add(name='restored')([inputs, correction])
    return keras.Model(inputs, outputs, name='vgg16_unet')


def restore(model, images, batch_size=256):
    """Run the model on a uint8 array; returns uint8."""
    out = model.predict(images.astype(np.float32) / 255.0, batch_size=batch_size, verbose=0)
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)


def decoder_layers(model):
    """All layers except the frozen VGG16 encoder: the part of the network that is trained."""
    return [layer for layer in model.layers if layer.name != 'vgg16_encoder']


def save_decoder_weights(model, path):
    """Save only the trained layers (~16 MB instead of ~75 MB for the whole network).
    The frozen encoder is left out: build_vgg_unet loads the same ImageNet weights again."""
    np.savez(path, *[w for layer in decoder_layers(model) for w in layer.get_weights()])


def load_decoder_weights(model, path):
    """Load weights saved by save_decoder_weights into a model from build_vgg_unet."""
    with np.load(path) as f:
        weights = [f[f'arr_{i}'] for i in range(len(f.files))]
    for layer in decoder_layers(model):
        n = len(layer.get_weights())
        if n:
            layer.set_weights(weights[:n])
            weights = weights[n:]


# ---------------------------------------------------------------------------
# Restoring a split (Preprocessing.ipynb, section 5b)
# ---------------------------------------------------------------------------

def restore_split(model, df_split, data_dir, split, out_sub='images_deblurred', batch_size=256, jpeg_quality=95):
    """Write data/<split>/<out_sub>/, a complete copy of the split: images flagged as blurry
    (is_blurry) are deblurred by the model, all others are copied unchanged.
    Input: data/<split>/images/; output: JPEG quality 95, as in section 5.
    Returns df_split with 'orig_path', 'path' (the new file) and 'was_restored'."""
    src_dir, out_dir = split_dir(data_dir, split, 'images'), split_dir(data_dir, split, out_sub)
    os.makedirs(out_dir, exist_ok=True)
    df = df_split.copy()
    df['orig_path'] = [os.path.join(src_dir, f) for f in df['filename']]
    df['path'] = [os.path.join(out_dir, f) for f in df['filename']]
    df['was_restored'] = df['is_blurry']

    for src, dst in zip(df.loc[~df.was_restored, 'orig_path'], df.loc[~df.was_restored, 'path']):
        shutil.copy2(src, dst)

    flagged = df[df.was_restored]
    for start in range(0, len(flagged), batch_size):
        part = flagged.iloc[start:start + batch_size]
        for image, dst in zip(restore(model, load_images(part['orig_path'])), part['path']):
            Image.fromarray(image).save(dst, quality=jpeg_quality)

    print(f"{split:5s}: {len(flagged)} restored, {len(df) - len(flagged)} copied -> {out_dir}")
    return df


def ensure_deblurred(root):
    """Make sure data/{split}/images_deblurred/ exists, for the model notebooks (IMAGES = 'deblurred').
    A missing or incomplete split is made as in Preprocessing.ipynb, section 5b: the blurry images
    (is_blurry in checkpoints/df_fixed.csv) are deblurred with the stored weights (WEIGHTS_FILE),
    all others copied. Needs only files from the repository."""
    data_dir = os.path.join(root, 'data')

    def complete(split):
        out, raw = split_dir(data_dir, split, 'images_deblurred'), split_dir(data_dir, split, 'images')
        return os.path.isdir(out) and os.path.isdir(raw) and len(os.listdir(out)) == len(os.listdir(raw))

    if all(complete(split) for split in SPLITS):
        print('deblurred images found')
        return
    weights = os.path.join(root, WEIGHTS_FILE)
    if not os.path.exists(weights):
        raise FileNotFoundError(f"{weights} is missing: run git pull, or Preprocessing.ipynb section 5b")
    # raw images of every split (skips files that are already there)
    materialize_splits(os.path.join(data_dir, 'original'), data_dir,
                       pd.read_csv(os.path.join(data_dir, 'split_manifest.csv')))
    fixes = pd.read_csv(os.path.join(root, 'checkpoints', 'df_fixed.csv'))
    model = build_vgg_unet()
    load_decoder_weights(model, weights)
    for split in SPLITS:
        restore_split(model, fixes[fixes.split == split], data_dir, split)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def psnr(clean, images):
    """Peak signal-to-noise ratio per image, in dB (higher = closer to the clean image).
    Identical images would give infinity; they are counted as 60 dB."""
    mse = ((clean.astype(np.float64) - images.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
    return np.minimum(10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-10)), 60.0)


def ssim(clean, images):
    """Structural similarity per image (1 = identical): compares local brightness, contrast and
    structure, so it reacts to lost edges and texture more than PSNR does."""
    return tf.image.ssim(tf.constant(clean), tf.constant(images), max_val=255).numpy()


def show_rows(rows, n=8, titles=None, size=1.6):
    """Compare versions of the same images: one row per version, one column per image.
    rows: {row label: uint8 array (N, H, W, 3) or list of file paths}."""
    rows = {k: (load_images(v) if isinstance(v, list) else v) for k, v in rows.items()}
    n = min([n] + [len(v) for v in rows.values()])
    fig, axes = plt.subplots(len(rows), n, figsize=(n * size, len(rows) * size * 1.05), squeeze=False)
    for r, (label, images) in enumerate(rows.items()):
        for c in range(n):
            axes[r, c].imshow(images[c])
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(label, fontsize=9)
            if r == 0 and titles is not None:
                axes[r, c].set_title(str(titles[c]), fontsize=8)
    plt.tight_layout(); plt.show()
