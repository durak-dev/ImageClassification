"""Training and scoring one model (pMoE_vs_Dense.ipynb).

Files per run, inside OUT: history_logs/<run_id>.csv (loss, accuracy and macro-F1 per epoch, train and val) and
models/<run_id>.weights.h5 (the final weights). A run whose weights exist is finished; an interrupted run continues
from its last finished epoch (checkpoints/<run_id>/, deleted when the run ends)."""
import os
import numpy as np
import pandas as pd
import keras
from sklearn.metrics import f1_score

from .data import to_dataset

OUT = "pMoE_vs_Dense"


def done(run_id, out=OUT):
    """True if the run has finished (its final weights exist)."""
    return os.path.exists(f"{out}/models/{run_id}.weights.h5")


def fit(net, run_id, train, val, epochs, bar, out=OUT):
    """Train a compiled model for `epochs` epochs, log every epoch and save the final weights.
    bar: a tqdm bar counting the epochs of a whole training cell."""
    for folder in ("history_logs", "models", "checkpoints"):
        os.makedirs(f"{out}/{folder}", exist_ok=True)
    log_path = f"{out}/history_logs/{run_id}.csv"
    bar.set_description(run_id)
    if os.path.exists(log_path):
        bar.update(len(pd.read_csv(log_path)))                    # epochs done before an interruption
    net.fit(train, validation_data=val, epochs=epochs, verbose=0, callbacks=[
        keras.callbacks.BackupAndRestore(f"{out}/checkpoints/{run_id}"),   # continue after an interruption
        keras.callbacks.CSVLogger(log_path, append=True),
        keras.callbacks.LambdaCallback(on_epoch_end=lambda epoch, logs: bar.update(1))])
    net.save_weights(f"{out}/models/{run_id}.weights.h5")


def scores(net, data, train_rows):
    """Loss (cross-entropy), accuracy and macro-F1 of a model on its own training images (`train_rows`, used as they
    are: no augmentation), on val and on test. One dict per split."""
    images, labels, _ = data["train"]
    splits = {"train": (images[train_rows], labels[train_rows]), "val": data["val"][:2], "test": data["test"][:2]}
    out = []
    for split, (x, y) in splits.items():
        logits = net.predict(to_dataset(x, y, len(data["classes"])), verbose=0)
        probs = keras.ops.convert_to_numpy(keras.ops.softmax(logits))
        pred = probs.argmax(1)
        out.append(dict(split=split, loss=float(-np.log(probs[np.arange(len(y)), y] + 1e-7).mean()),
                        accuracy=float((pred == y).mean()), f1=float(f1_score(y, pred, average="macro"))))
    return out
