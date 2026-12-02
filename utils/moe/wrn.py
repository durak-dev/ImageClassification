"""Wide ResNet as in the pMoE paper's code (github.com/nowazrabbani/pMoE_CNN, MIT): pre-activation blocks,
one block per group (WRN-10-k), widths 16k / 32k / 64k. The paper uses k = 10; here k = 4 by default.
Images go in as 0-255 floats; the model divides by 255 itself."""
import keras
from keras import layers


def wrn_block(x, channels, stride):
    """BN-ReLU-Conv3x3, BN-ReLU-Conv3x3, added to the input (1x1 conv on the input when the shape changes)."""
    out = layers.ReLU()(layers.BatchNormalization()(x))
    out = layers.Conv2D(channels, 3, strides=stride, padding="same")(out)
    out = layers.ReLU()(layers.BatchNormalization()(out))
    out = layers.Conv2D(channels, 3, padding="same")(out)
    if stride != 1 or x.shape[-1] != channels:
        x = layers.Conv2D(channels, 1, strides=stride)(x)
    return layers.Add()([x, out])


def wrn_trunk(x, k=4):
    """Stem + groups 1 and 2: 64x64x3 -> 32x32x(32k). Shared by the CNN, pMoE and every MGE expert."""
    x = layers.Rescaling(1 / 255)(x)
    x = layers.Conv2D(16, 3, padding="same")(x)
    x = wrn_block(x, 16 * k, 1)          # group 1: 64x64
    return wrn_block(x, 32 * k, 2)       # group 2: 32x32


def build_wrn(k=4, n_classes=200, size=64, name="cnn", dropout=0.0):
    """The plain CNN: trunk, group 3 (16x16x64k), BN-ReLU, global average pooling, [dropout], Dense -> logits."""
    inp = keras.Input((size, size, 3))
    x = wrn_block(wrn_trunk(inp, k), 64 * k, 2)
    x = layers.ReLU()(layers.BatchNormalization()(x))
    x = layers.GlobalAveragePooling2D()(x)
    if dropout:
        x = layers.Dropout(dropout)(x)
    return keras.Model(inp, layers.Dense(n_classes)(x), name=name)
