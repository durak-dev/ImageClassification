"""Training one configuration, the results table, and a few analysis helpers.

Every run trains with the regularised recipe: plain SGD with a constant learning rate and weight decay 5e-4 (not on
biases / batch norm), label smoothing 0.1, dropout 0.3 before every classifier layer, and a random horizontal flip
plus MixUp or CutMix on every training batch (data.to_dataset).

Every run gets an id built from its settings. `run` skips a run whose id is already in <out>/results/runs.csv,
and an interrupted run continues from its last finished epoch (checkpoints/<id>/, deleted when the run ends).
Files per run (inside <out>): history_logs/<id>.csv (loss, accuracy and macro-F1 per epoch, train and val),
models/<id>.weights.h5, probs/<id>_val.npy.
Scores: val_acc / val_f1 of the last epoch, and val_acc_last5 = mean val accuracy of the last 5 epochs (less noisy).
Training prints nothing: pass a tqdm bar (`bar`) shared by the whole training cell to see the progress."""
import os
import json
import time
import numpy as np
import pandas as pd
import keras
from sklearn.metrics import f1_score

from .wrn import build_wrn
from .pmoe import build_wrn_pmoe
from .mge import build_mge_cnn
from .data import balanced_subset, to_dataset

OUT = "pMoE_MGE_comparison"


def build(model, cfg):
    """model 'cnn' | 'pmoe' (cfg: experts, l) | 'mge' (cfg: experts, crops), with dropout 0.3 before the
    classifier(s). MGE computes its own losses, so it gets the label smoothing here."""
    if model == "cnn":
        return build_wrn(4, dropout=0.3)
    if model == "pmoe":
        return build_wrn_pmoe(4, cfg["experts"], cfg["l"], dropout=0.3)
    if model == "mge":
        return build_mge_cnn(4, cfg["experts"], dropout=0.3, label_smoothing=0.1)
    raise ValueError(f"unknown model {model!r}")


class PruneVsCNN(keras.callbacks.Callback):
    """Stops a run that is clearly behind the plain CNN trained on the same images: at 40 % and 70 % of the epochs,
    if its mean val accuracy over the last 3 epochs is more than 2 points below the CNN's over the same epochs.
    `reference`: the CNN's val accuracy per epoch (from its log)."""

    def __init__(self, reference, epochs, margin=0.02):
        super().__init__()
        self.reference, self.margin = np.asarray(reference, dtype=float), margin
        self.checks = {max(2, round(0.4 * epochs)) - 1, max(2, round(0.7 * epochs)) - 1}
        self.mine, self.pruned_at = [], None

    def on_epoch_end(self, epoch, logs=None):
        self.mine.append(logs["val_accuracy"])
        if epoch in self.checks and epoch < len(self.reference):
            mine, cnn = np.mean(self.mine[-3:]), self.reference[max(0, epoch - 2): epoch + 1].mean()
            if mine < cnn - self.margin:
                self.pruned_at = epoch + 1
                self.model.stop_training = True


def run(data, label, model, cfg, n, seed, epochs, lr, stage="final", init=0, prune_against=None, bar=None, out=OUT):
    """Train `model` with settings `cfg` on n images per class (subset `seed`) for `epochs` epochs, score it on val,
    save log / weights / val probabilities and add a row to the results table. Returns the row.
    label: the arm's name in the analysis ('CNN', 'pMoE-all', ...). init: changes only the initial weights
    (ensemble members). prune_against: the CNN's row for the same (n, seed) - stop early if clearly behind it.
    bar: a tqdm bar counting epochs over a whole training cell. It moves one step per epoch; a run that is already
    done, or stopped early, moves it by the epochs it skips. Without a bar, one line per run is printed."""
    run_id = "_".join([stage, label, *(f"{key}{value}" for key, value in sorted(cfg.items())),
                       f"n{n}", f"s{seed}", f"i{init}", f"lr{lr}", f"e{epochs}"])
    done = load_results(out)
    if run_id in set(done.get("id", [])):
        if bar is not None:
            bar.update(epochs)
        else:
            print("already done:", run_id)
        return done[done["id"] == run_id].iloc[0]
    for folder in ("results", "history_logs", "models", "probs", "checkpoints"):
        os.makedirs(os.path.join(out, folder), exist_ok=True)

    keras.backend.clear_session()                     # free the previous run's models (long sweeps)
    keras.utils.set_random_seed(1000 * seed + init)
    images, labels, frame = data["train"]
    n_classes = len(data["classes"])
    rows = balanced_subset(frame, n, seed)["row"].values
    train = to_dataset(images[rows], labels[rows], n_classes, train=True, seed=seed)
    val = to_dataset(*data["val"][:2], n_classes)

    net = build(model, cfg)
    optimizer = keras.optimizers.SGD(lr, weight_decay=5e-4)
    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])
    if model == "mge":                                # own losses; no XLA (it has no kernel for crop_and_resize)
        net.compile(optimizer=optimizer, jit_compile=False)
    else:
        net.compile(optimizer, keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.1),
                    metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"),
                             keras.metrics.F1Score(average="macro", name="f1")])

    log_path = os.path.join(out, "history_logs", f"{run_id}.csv")
    callbacks = [keras.callbacks.BackupAndRestore(os.path.join(out, "checkpoints", run_id)),
                 keras.callbacks.CSVLogger(log_path, append=True)]
    if model == "mge":                                # crops start after 20 % of the epochs; never if crops=False
        start = round(0.2 * epochs) if cfg.get("crops", True) else epochs + 1
        callbacks.append(keras.callbacks.LambdaCallback(
            on_epoch_begin=lambda epoch, logs=None: net.crop_on.assign(1.0 if epoch >= start else 0.0)))
    pruner = None
    if prune_against is not None:
        reference = pd.read_csv(os.path.join(out, "history_logs", f"{prune_against['id']}.csv"))["val_accuracy"]
        pruner = PruneVsCNN(reference, epochs)
        callbacks.append(pruner)

    if bar is not None:
        bar.set_description(f"{label} n={n} seed={seed}")
        bar.update(len(pd.read_csv(log_path)) if os.path.exists(log_path) else 0)   # epochs before an interruption
        callbacks.append(keras.callbacks.LambdaCallback(on_epoch_end=lambda epoch, logs=None: bar.update(1)))
    else:
        print(f"--- {run_id}: {len(rows)} images, {net.count_params():,} weights")
    t0 = time.time()
    history = net.fit(train, validation_data=val, epochs=epochs, callbacks=callbacks, verbose=0)
    seconds = time.time() - t0

    probs = net.predict(val, verbose=0)
    if model != "mge":                                # CNN / pMoE output logits, MGE outputs probabilities
        probs = keras.ops.convert_to_numpy(keras.ops.softmax(probs))
    np.save(os.path.join(out, "probs", f"{run_id}_val.npy"), probs.astype(np.float16))
    net.save_weights(os.path.join(out, "models", f"{run_id}.weights.h5"))
    log = pd.read_csv(log_path)                       # all epochs, also those before an interruption
    pred = probs.argmax(1)
    row = dict(time=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), id=run_id, stage=stage, label=label,
               model=model, cfg=json.dumps(cfg, sort_keys=True), n=n, seed=seed, init=init, lr=lr, epochs=epochs,
               val_acc=round(float((pred == data["val"][1]).mean()), 4),
               val_f1=round(float(f1_score(data["val"][1], pred, average="macro")), 4),
               val_acc_last5=round(float(log["val_accuracy"].tail(5).mean()), 4),
               train_acc=round(float(log["accuracy"].iloc[-1]), 4), epochs_done=len(log),
               pruned_at=pruner.pruned_at if pruner and pruner.pruned_at else np.nan,
               params=int(net.count_params()), sec_per_epoch=round(seconds / max(1, len(history.epoch)), 1))
    results_path = os.path.join(out, "results", "runs.csv")
    pd.concat([done, pd.DataFrame([row])], ignore_index=True).to_csv(results_path, index=False)
    summary_line = (f"val acc {row['val_acc']:.4f} (last 5 epochs {row['val_acc_last5']:.4f})  macro-F1 {row['val_f1']:.4f}"
                    + (f"  stopped after epoch {row['pruned_at']}" if pruner and pruner.pruned_at else ""))
    if bar is not None:
        bar.update(epochs - len(log))                 # the epochs a run stopped early skipped
        bar.set_postfix_str(f"last: {label} n={n} seed={seed}, {summary_line}")
    else:
        print("   ", summary_line, f"({row['sec_per_epoch']} s/epoch)")
    return pd.Series(row)


def ensemble(data, members, label, out=OUT):
    """One results row for the average of the val probabilities of finished runs (rows returned by `run`).
    No per-epoch history, so val_acc_last5 is empty: compare an ensemble on val_acc."""
    first = members[0]
    run_id = f"{first['stage']}_{label}_n{first['n']}_s{first['seed']}_e{first['epochs']}"
    done = load_results(out)
    if run_id in set(done.get("id", [])):
        return done[done["id"] == run_id].iloc[0]
    probs = np.mean([np.load(os.path.join(out, "probs", f"{m['id']}_val.npy")).astype(np.float32) for m in members], 0)
    np.save(os.path.join(out, "probs", f"{run_id}_val.npy"), probs.astype(np.float16))
    pred = probs.argmax(1)
    row = dict(time=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), id=run_id, stage=first["stage"], label=label,
               model="ensemble", cfg=json.dumps({"members": [m["id"] for m in members]}), n=first["n"],
               seed=first["seed"], init=0, lr=first["lr"], epochs=first["epochs"],
               val_acc=round(float((pred == data["val"][1]).mean()), 4),
               val_f1=round(float(f1_score(data["val"][1], pred, average="macro")), 4),
               params=int(sum(int(m["params"]) for m in members)),
               sec_per_epoch=round(sum(float(m["sec_per_epoch"]) for m in members), 1))
    pd.concat([done, pd.DataFrame([row])], ignore_index=True).to_csv(os.path.join(out, "results", "runs.csv"),
                                                                      index=False)
    return pd.Series(row)


def load_results(out=OUT):
    path = os.path.join(out, "results", "runs.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def load_model(run_id, out=OUT):
    """Rebuild a finished run's model and load its final weights."""
    r = load_results(out).set_index("id").loc[run_id]
    net = build(r["model"], json.loads(r["cfg"]))
    net.load_weights(os.path.join(out, "models", f"{run_id}.weights.h5"))
    if r["model"] == "mge":                           # predict() would otherwise use XLA, which has no CropAndResize
        net.compile(jit_compile=False)
    return net


def split_scores(data, rows, out=OUT):
    """Loss, accuracy and macro-F1 of finished runs (rows of the results table) on three splits: `train` = the run's
    own training images, clean (no flip, no mixing, so the gap to val shows how much it overfits), `val` and `test`.
    Loss = cross-entropy without label smoothing. An ensemble averages its members' probabilities.
    Returns one row per (run, split): label, n, seed, split, loss, accuracy, f1."""
    results = load_results(out).set_index("id")
    images, labels, frame = data["train"]
    n_classes = len(data["classes"])
    table = []
    for _, row in rows.iterrows():
        members = json.loads(row["cfg"])["members"] if row["model"] == "ensemble" else [row["id"]]
        nets = {m: load_model(m, out) for m in members}
        own = balanced_subset(frame, int(row["n"]), int(row["seed"]))["row"].values
        for split, (x, y) in {"train": (images[own], labels[own]), "val": data["val"][:2],
                              "test": data["test"][:2]}.items():
            ds = to_dataset(x, y, n_classes)
            probs = []
            for m, net in nets.items():
                p = net.predict(ds, verbose=0)           # MGE outputs probabilities, CNN / pMoE logits
                probs.append(p if results.loc[m, "model"] == "mge" else keras.ops.convert_to_numpy(keras.ops.softmax(p)))
            probs = np.mean(probs, axis=0)
            pred = probs.argmax(1)
            table.append(dict(label=row["label"], n=int(row["n"]), seed=int(row["seed"]), split=split,
                              loss=float(-np.log(probs[np.arange(len(y)), y] + 1e-7).mean()),
                              accuracy=float((pred == y).mean()),
                              f1=float(f1_score(y, pred, average="macro"))))
        del nets
        keras.backend.clear_session()                 # free the models before the next run
    return pd.DataFrame(table)


# ---------------------------------------------------------------- analysis
def summary(results, metric="val_acc_last5"):
    """Mean and std over subsets: one row per arm, one column group per n (images per class)."""
    return results.groupby(["label", "n"])[metric].agg(["mean", "std", "count"]).unstack("n").round(4)


def paired(results, a, b, metric="val_acc_last5"):
    """Gain of arm a over arm b on the same subsets (n, seed): mean, std, number of subsets, subsets where a is
    better. Decision rule (fixed before the runs): a helps if it is better on all 3 subsets at >= 2 of the sizes."""
    A = results[results["label"] == a].set_index(["n", "seed"])[metric]
    B = results[results["label"] == b].set_index(["n", "seed"])[metric]
    d = (A - B).dropna()
    g = d.groupby(level="n")
    table = pd.DataFrame({"gain": g.mean(), "std": g.std(), "subsets": g.size(),
                          "a_better": g.apply(lambda s: int((s > 0).sum()))}).round(4)
    complete = (table["subsets"] >= 3).sum()
    helps = ((table["a_better"] == table["subsets"]) & (table["subsets"] >= 3)).sum() >= 2
    verdict = "HELPS" if helps else ("no detectable gain" if complete >= 2 else "not enough runs (stopped at the gate?)")
    print(f"{a} vs {b} ({metric}): {verdict}")
    return table


def plot_curves(results, labels, metric="val_acc_last5"):
    """Metric vs images per class, mean +- std over subsets, one line per arm."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label in labels:
        g = results[results["label"] == label].groupby("n")[metric]
        if len(g):
            ax.errorbar(g.mean().index, g.mean(), g.std(), marker="o", capsize=3, label=label)
    ax.set(xlabel="training images per class", ylabel=metric, title=f"{metric} (mean ± std over subsets)")
    ax.legend()
    plt.show()
