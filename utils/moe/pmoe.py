"""pMoE: patch-level routing inside a Wide ResNet, as in Chowdhury et al., ICML 2023
(code: github.com/nowazrabbani/pMoE_CNN, file wideresnet_moe_bin.py, CelebA 64x64 setting).

The WRN's last group is replaced by: BN-ReLU-Conv3x3 (stride 2) -> a 16x16 feature map cut into 4x4 patches
(16 patches). Every expert has its own gate: a learned kernel scores each patch, a softmax runs over ALL patches,
the expert keeps its top-l patches, multiplied by their softmax value, and every other patch is set to 0.
Each expert is BN-ReLU-Conv3x3 with 64k / n_experts filters; the experts' maps are concatenated (64k channels,
the same width as the CNN's last group), then BN-ReLU, global average pooling and one Dense layer.
With these widths the model has about as many parameters as the plain WRN (build_wrn)."""
import numpy as np
import tensorflow as tf
import keras
from keras import layers

from .wrn import wrn_trunk


class PatchGate(layers.Layer):
    """One expert's router. Input (batch, H, W, C) -> same shape, with all but the top-l patches set to 0 and the
    kept patches multiplied by their softmax score (softmax over all patches). No bias, kernel ~ N(0, 1e-4)."""

    def __init__(self, l, patch, **kw):
        super().__init__(**kw)
        self.l, self.patch = l, patch

    def build(self, input_shape):
        self.grid = (input_shape[1] // self.patch, input_shape[2] // self.patch)
        self.kernel = self.add_weight(name="kernel", shape=(self.patch, self.patch, input_shape[-1], 1),
                                      initializer=keras.initializers.RandomNormal(stddev=1e-4))

    def scores(self, x):
        """Softmax over all patches: (batch, n_patches), patch i at row i // grid_w, column i % grid_w."""
        s = tf.nn.conv2d(x, self.kernel, strides=self.patch, padding="VALID")      # (batch, gh, gw, 1)
        return tf.nn.softmax(tf.reshape(s, (-1, self.grid[0] * self.grid[1])), axis=-1)

    def call(self, x):
        values, idx = tf.math.top_k(self.scores(x), k=self.l)
        mask = tf.reduce_sum(tf.one_hot(idx, self.grid[0] * self.grid[1]) * values[..., None], axis=1)
        mask = tf.reshape(mask, (-1, self.grid[0], self.grid[1], 1))
        mask = tf.repeat(tf.repeat(mask, self.patch, axis=1), self.patch, axis=2)    # one value per patch pixel
        return x * mask


def build_wrn_pmoe(k=4, n_experts=8, l=2, patch=4, n_classes=200, size=64, name="pmoe", dropout=0.0):
    """WRN-10-k with its last group replaced by the pMoE layer (see the module docstring); optional dropout before
    the classifier. Outputs logits."""
    inp = keras.Input((size, size, 3))
    x = layers.ReLU()(layers.BatchNormalization()(wrn_trunk(inp, k)))
    x = layers.Conv2D(64 * k, 3, strides=2, padding="same")(x)                     # 16x16x64k
    experts = []
    for i in range(n_experts):
        h = PatchGate(l, patch, name=f"gate_{i}")(x)
        h = layers.ReLU()(layers.BatchNormalization()(h))
        experts.append(layers.Conv2D(64 * k // n_experts, 3, padding="same", name=f"expert_{i}")(h))
    x = layers.ReLU()(layers.BatchNormalization()(layers.Concatenate()(experts)))
    x = layers.GlobalAveragePooling2D()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(n_classes)(x), name=name)


def kept_patches(model, images):
    """Patch indices each expert keeps: (batch, n_experts, l), and the patch grid (gh, gw)."""
    gates = [layer for layer in model.layers if isinstance(layer, PatchGate)]
    fmap = keras.Model(model.input, gates[0].input).predict(images, verbose=0)    # all gates read the same map
    idx = np.stack([tf.math.top_k(g.scores(fmap), k=g.l).indices.numpy() for g in gates], axis=1)
    return idx, gates[0].grid


def mean_overlap(idx, n_patches):
    """Average number of patches two different experts share per image, and the number random picks would give."""
    _, n_experts, l = idx.shape
    shared = [len(set(img[a]) & set(img[c])) for img in idx for a in range(n_experts) for c in range(a + 1, n_experts)]
    return float(np.mean(shared)), l * l / n_patches


def check_against_reference(l=2, patch=4, shape=(4, 16, 16, 64), seed=0):
    """Max absolute difference between PatchGate and the paper's own gate layer (reference_gate.gate) with the
    same kernel on a random input. Should be ~1e-7."""
    from .reference_gate import gate
    x = tf.random.stateless_normal(shape, seed=(seed, 0))
    mine = PatchGate(l, patch)
    ref = gate(l, (patch, patch), (patch, patch), gating_activation=tf.nn.softmax,
               gating_kernel_initializer=keras.initializers.RandomNormal(stddev=1.0))
    mine(x), ref(x)                                                                   # build both
    mine.kernel.assign(ref.gating_kernel)                                             # same router weights
    return float(tf.reduce_max(tf.abs(mine(x) - ref(x))))
