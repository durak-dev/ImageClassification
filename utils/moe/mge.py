"""MGE-CNN: a mixture of granularity-specific experts (Zhang, Huang, Liu, Tao, ICCV 2019), trained from scratch.

As in the paper:
* T experts, each its own network (no shared weights). Expert t+1 does not see the whole image but a zoomed-in
  crop: Grad-CAM of expert t (gradient ReLU-ed, averaged per channel, weighted sum of the last conv map) is scaled
  to 0..1, the box around the region >= 0.2 is cropped from the image and resized to the full input size.
  Grad-CAM uses the true class in training and the predicted class at test time. No gradient flows from a later
  expert into an earlier one (the box is a constant for the later expert).
* Each expert has a large-part branch (deep conv block + global average pooling) and a small-part branch
  (1x1 conv + global max pooling); both features are L2-normalised and concatenated for the expert's decision.
  Loss per expert = three cross-entropies (large, small, decision).
* KL penalty between consecutive experts: both class distributions without the true class (renormalised),
  D = KL(P_t || P_t+1) with P_t held fixed, penalty = exp(-D).
* A gate gives one weight per expert; the prediction is the gate-weighted average of the experts' probabilities,
  and the gate loss is the cross-entropy of that average. Total loss = sum of all of the above (weights 1).

Choices of this implementation (not in, or not specified by, the paper):
* Experts are WRN-10-k (from scratch, 64x64) instead of ImageNet-pretrained ResNet-50 at 448x448.
* Small-part branch: Conv1x1 with `small_filters` filters (paper: 10 x classes) on the group-2 map.
* Gate: one Dense layer on the first expert's globally pooled group-2 map.
* Box: around ALL cells above the threshold (paper: the largest connected region).
* Crops are composed in original-image coordinates and always cut from the original image (no double resizing).
* Losses work on one-hot rows, so MixUp / CutMix labels and label smoothing (regularised recipe) are
  supported; the true class for Grad-CAM and the KL mask is the label's largest entry.
* Warm-up: `crop_on` is 0 for the first epochs (set by a callback in runs.py), so experts 2+ see the whole image
  until expert 1's Grad-CAM means something. With crop_on = 0 for the whole run this is the "MGE-nocrop" ablation.
"""
import numpy as np
import tensorflow as tf
import keras
from keras import layers

from .wrn import wrn_block, wrn_trunk


def build_expert(k=4, n_classes=200, size=64, small_filters=400, name="expert", dropout=0.0):
    """One expert. Outputs: last conv map (Grad-CAM), pooled group-2 map (gate input), logits of the large branch,
    the small branch and the decision. dropout > 0: dropout before each of the three classifiers."""
    drop = (lambda t: layers.Dropout(dropout)(t)) if dropout else (lambda t: t)
    inp = keras.Input((size, size, 3))
    trunk = wrn_trunk(inp, k)                                                          # 32x32x32k
    fmap = layers.ReLU()(layers.BatchNormalization()(wrn_block(trunk, 64 * k, 2)))    # 16x16x64k
    f_large = layers.GlobalAveragePooling2D()(fmap)
    f_small = layers.ReLU()(layers.BatchNormalization()(layers.Conv2D(small_filters, 1)(trunk)))
    f_small = layers.GlobalMaxPooling2D()(f_small)
    both = layers.Concatenate()([layers.UnitNormalization()(f_large), layers.UnitNormalization()(f_small)])
    outputs = [fmap, layers.GlobalAveragePooling2D()(trunk),
               layers.Dense(n_classes, name="large")(drop(f_large)),
               layers.Dense(n_classes, name="small")(drop(f_small)),
               layers.Dense(n_classes, name="decision")(drop(both))]
    return keras.Model(inp, outputs, name=name)


class MGECNN(keras.Model):
    """Call returns the gate-weighted class probabilities (not logits)."""

    def __init__(self, experts, n_classes, threshold=0.2, label_smoothing=0.0, **kw):
        super().__init__(**kw)
        self.experts, self.n_classes, self.threshold = experts, n_classes, threshold
        self.label_smoothing = label_smoothing
        self.gate = layers.Dense(len(experts), name="gate")
        self.crop_on = self.add_weight(name="crop_on", shape=(), initializer="zeros", trainable=False)
        self.trackers = [keras.metrics.Mean(name=n) for n in ("loss", "cls_loss", "kl_loss", "gate_loss")]
        self.acc = keras.metrics.CategoricalAccuracy(name="accuracy")
        self.f1 = keras.metrics.F1Score(average="macro", name="f1")      # of the gate-weighted mixture

    @property
    def metrics(self):
        return self.trackers + [self.acc, self.f1]

    # ---- forward pass
    def attention_box(self, fmap, grads):
        """Grad-CAM box (y0, x0, y1, x1), 0..1, relative to the expert's input. Full box if nothing passes."""
        cam = tf.reduce_sum(tf.reduce_mean(tf.nn.relu(grads), axis=[1, 2], keepdims=True) * fmap, axis=-1)
        lo = tf.reduce_min(cam, axis=[1, 2], keepdims=True)
        hi = tf.reduce_max(cam, axis=[1, 2], keepdims=True)
        mask = (cam - lo) / (hi - lo + 1e-8) >= self.threshold
        h, w = cam.shape[1], cam.shape[2]
        rows = tf.cast(tf.reduce_any(mask, axis=2), tf.int32)
        cols = tf.cast(tf.reduce_any(mask, axis=1), tf.int32)
        y0, x0 = tf.argmax(rows, 1), tf.argmax(cols, 1)
        y1, x1 = h - tf.argmax(tf.reverse(rows, [1]), 1), w - tf.argmax(tf.reverse(cols, [1]), 1)
        return tf.cast(tf.stack([y0 / h, x0 / w, y1 / h, x1 / w], axis=1), tf.float32)

    def forward(self, images, cam_labels=None, training=False):
        """Experts in order. Returns dict: heads = [(large, small, decision) logits per expert], gates (batch, T),
        probs (batch, classes), boxes = [box per expert in original-image coordinates]."""
        b = tf.shape(images)[0]
        full = tf.tile(tf.constant([[0.0, 0.0, 1.0, 1.0]]), [b, 1])
        on = keras.ops.convert_to_tensor(self.crop_on)
        box, x, heads, boxes = full, images, [], []
        for t, expert in enumerate(self.experts):
            boxes.append(box)
            if t == len(self.experts) - 1:                       # last expert: no box needed after it
                fmap, pooled, large, small, logits = expert(x, training=training)
            else:
                with tf.GradientTape() as tape:
                    fmap, pooled, large, small, logits = expert(x, training=training)
                    cls = cam_labels if cam_labels is not None else tf.argmax(logits, -1, output_type=tf.int32)
                    score = tf.reduce_sum(tf.gather(logits, cls, batch_dims=1))
                rel = tf.stop_gradient(self.attention_box(fmap, tape.gradient(score, fmap)))
                h, w = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
                new = tf.stack([box[:, 0] + rel[:, 0] * h, box[:, 1] + rel[:, 1] * w,
                                box[:, 0] + rel[:, 2] * h, box[:, 1] + rel[:, 3] * w], axis=1)
                box = on * new + (1.0 - on) * full
                x = tf.image.crop_and_resize(images, box, tf.range(b), tuple(images.shape[1:3]))
            if t == 0:
                gates = tf.nn.softmax(self.gate(pooled))
            heads.append((large, small, logits))
        experts_probs = tf.stack([tf.nn.softmax(h[2]) for h in heads], axis=1)            # (batch, T, classes)
        probs = tf.reduce_sum(gates[..., None] * experts_probs, axis=1)
        return dict(heads=heads, gates=gates, probs=probs, boxes=boxes)

    def call(self, images, training=False):
        return self.forward(images, training=training)["probs"]

    # ---- losses and training
    def kl_penalty(self, logits_prev, logits_next, y):
        """exp(-KL(P_prev || P_next)), both without the true class; P_prev is held fixed."""
        drop_true = tf.one_hot(y, self.n_classes) * -1e9
        logp = tf.nn.log_softmax(tf.stop_gradient(logits_prev) + drop_true)
        logq = tf.nn.log_softmax(logits_next + drop_true)
        return tf.reduce_mean(tf.exp(-tf.reduce_sum(tf.exp(logp) * (logp - logq), axis=-1)))

    def targets(self, y):
        """Labels as one-hot rows (class ids are converted; MixUp / CutMix rows stay mixed), the label-smoothed
        version used by the losses, and the dominant class (for Grad-CAM and the KL mask)."""
        onehot = tf.cast(y, tf.float32) if y.shape.rank == 2 else tf.one_hot(y, self.n_classes)
        smooth = onehot * (1.0 - self.label_smoothing) + self.label_smoothing / self.n_classes
        return onehot, smooth, tf.argmax(onehot, -1, output_type=tf.int32)

    def losses_of(self, out, smooth, cls):
        def ce(logits):
            return tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=smooth, logits=logits))
        cls_loss = tf.add_n([ce(large) + ce(small) + ce(logits) for large, small, logits in out["heads"]])
        kl_loss = tf.add_n([self.kl_penalty(a[2], b[2], cls) for a, b in zip(out["heads"][:-1], out["heads"][1:])])
        gate_loss = -tf.reduce_mean(tf.reduce_sum(smooth * tf.math.log(out["probs"] + 1e-7), axis=-1))
        return cls_loss, kl_loss, gate_loss

    def _record(self, y, probs, *parts):
        for tracker, value in zip(self.trackers, [tf.add_n(list(parts)), *parts]):
            tracker.update_state(value)
        self.acc.update_state(y, probs)
        self.f1.update_state(y, probs)
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        x, y = data
        onehot, smooth, cls = self.targets(y)
        with tf.GradientTape() as tape:
            out = self.forward(x, cam_labels=cls, training=True)
            parts = self.losses_of(out, smooth, cls)
            loss = tf.add_n(list(parts))
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return self._record(onehot, out["probs"], *parts)

    def test_step(self, data):
        x, y = data
        onehot, smooth, cls = self.targets(y)
        out = self.forward(x, training=False)                     # Grad-CAM on the predicted class
        return self._record(onehot, out["probs"], *self.losses_of(out, smooth, cls))


def build_mge_cnn(k=4, n_experts=3, n_classes=200, size=64, small_filters=400, name="mge", dropout=0.0,
                  label_smoothing=0.0):
    experts = [build_expert(k, n_classes, size, small_filters, name=f"expert_{t}", dropout=dropout)
               for t in range(n_experts)]
    model = MGECNN(experts, n_classes, label_smoothing=label_smoothing, name=name)
    model(tf.zeros((2, size, size, 3)))                          # builds every layer before training
    model.f1.update_state(tf.zeros((2, n_classes)), tf.zeros((2, n_classes)))   # creates the F1 counters here,
    model.f1.reset_state()                                       # not inside the compiled train step
    model.built = True
    return model


def inspect(model, images, batch=128):
    """Eval-mode look at the images: boxes (n, T, 4) in original-image coordinates, gate weights (n, T),
    each expert's predicted class (n, T) and the mixture's (n,). Runs `batch` images at a time: the Grad-CAM
    tape keeps every expert's activations, which for 512 images at once can fill the GPU."""
    parts = []
    for start in range(0, len(images), batch):
        out = model.forward(tf.convert_to_tensor(images[start:start + batch], tf.float32), training=False)
        parts.append(dict(boxes=np.stack([b.numpy() for b in out["boxes"]], axis=1),
                          gates=out["gates"].numpy(),
                          expert_pred=np.stack([tf.argmax(h[2], -1).numpy() for h in out["heads"]], axis=1),
                          pred=out["probs"].numpy().argmax(1)))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def plot_crops(images, boxes, n=6):
    """Each row: one image with every expert's box drawn on it (expert 1 is always the full image)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    size = images.shape[1]
    colors = ["white", "orange", "red", "cyan"]
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.4))
    for ax, img, bxs in zip(axes, images[:n], boxes[:n]):
        ax.imshow(np.asarray(img).astype("uint8"))
        for t, (y0, x0, y1, x1) in enumerate(bxs):
            ax.add_patch(Rectangle((x0 * size, y0 * size), (x1 - x0) * size, (y1 - y0) * size,
                                   fill=False, lw=1.5, color=colors[t % len(colors)]))
        ax.axis("off")
    fig.suptitle("crop of each expert (white = expert 1, orange = 2, red = 3)")
    plt.tight_layout()
    plt.show()
