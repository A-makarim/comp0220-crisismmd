"""Counterfactual test of the *mora* shortcut in Part A (inference only, logged as one run).

All 447 training tweets containing the token *mora* come from the Sri Lanka floods (Cyclone
Mora) and 87% of them are not informative. If the text models use the token as a shortcut,
then on the saved final checkpoints (3 seeds per model):

* **removal**: deleting *mora* from the test tweets that contain it should lower
  P(not informative) far more than deleting the same number of random other tokens;
* **insertion**: appending *mora* to informative test tweets from the other six events
  should flip some predictions to *not informative*, far more often than appending
  control words with a similar training frequency and a neutral label distribution.

The original predictions are recomputed from the checkpoints and must match the saved
prediction files, so the edits are the only change.

Outputs:
* results/tables/shortcut_mora.csv     one row per model, seed and test
* results/tables/shortcut_summary.md   mean and std over seeds
* results/figures/shortcut_mora.png

Usage:
    python scripts/shortcut_test.py              # run the test (about 2 min on the GPU)
    python scripts/shortcut_test.py --plot-only  # redraw the figure from the saved table
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.counterfactual import append_token, as_tokens_text, remove_random_tokens, remove_token  # noqa: E402
from crisismmd.data import CrisisDataset, get_task, load_split  # noqa: E402
from crisismmd.features import load_feature_cache  # noqa: E402
from crisismmd.metrics import macro_f1  # noqa: E402
from crisismmd.models import ModelConfig, build_model  # noqa: E402
from crisismmd.paths import CHECKPOINT_DIR, FIGURES_DIR, PREDICTIONS_DIR, TABLES_DIR  # noqa: E402
from crisismmd.runlog import RunLogger  # noqa: E402
from crisismmd.text import Vocabulary, tokenize  # noqa: E402
from crisismmd.train import make_loader, predict  # noqa: E402

TOKEN = "mora"
SOURCE_EVENT = "srilanka_floods"
MODELS = ("text_cnn", "fusion_cnn", "text_bilstm", "fusion_bilstm")
SEEDS = (0, 1, 2)
N_CONTROL_WORDS = 20
TASK = get_task("A")
INF, NOT_INF = TASK.classes.index("informative"), TASK.classes.index("not_informative")


def final_checkpoint(model: str, seed: int) -> tuple[Path, pd.DataFrame]:
    """Checkpoint of the final run and its saved test predictions (found via the prediction file)."""
    matches = sorted(PREDICTIONS_DIR.glob(f"R*-A-{model}-s{seed}_test.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one final test prediction file for {model}/s{seed}")
    run_id = matches[0].name.removesuffix("_test.csv")
    return CHECKPOINT_DIR / f"{run_id}.pt", pd.read_csv(matches[0], dtype={"image_id": str})


def control_words(train: pd.DataFrame, vocab: Vocabulary) -> list[str]:
    """Words with a training frequency like TOKEN's (within 4x) but a label mix like the whole
    training set (within 8 points) and no single event providing more than half their tweets."""
    doc_freq, not_inf, by_event = Counter(), Counter(), {}
    for text, y, event in zip(train["tweet_text"], train["y"], train["event_name"]):
        for tok in set(tokenize(text)):
            doc_freq[tok] += 1
            not_inf[tok] += int(y == NOT_INF)
            by_event.setdefault(tok, Counter())[event] += 1
    base_rate = float((train["y"] == NOT_INF).mean())
    target = doc_freq[TOKEN]
    candidates = [
        w for w, n in doc_freq.items()
        if w in vocab.stoi and w != TOKEN and not w.startswith("<") and len(w) > 2
        and target / 4 <= n <= target * 4 and abs(not_inf[w] / n - base_rate) <= 0.08
        and max(by_event[w].values()) / n <= 0.5
    ]
    candidates.sort(key=lambda w: (abs(np.log(doc_freq[w] / target)), w))
    return candidates[:N_CONTROL_WORDS]


def cue_words(train: pd.DataFrame, vocab: Vocabulary) -> list[str]:
    """Words that lean towards not-informative like TOKEN does, but do not come from its event.

    They occur in at least 50 training tweets, at least 70% of them not informative and at
    most half of them from SOURCE_EVENT.
    """
    doc_freq, not_inf, source = Counter(), Counter(), Counter()
    for text, y, event in zip(train["tweet_text"], train["y"], train["event_name"]):
        for tok in set(tokenize(text)):
            doc_freq[tok] += 1
            not_inf[tok] += int(y == NOT_INF)
            source[tok] += int(event == SOURCE_EVENT)
    found = [w for w, n in doc_freq.items()
             if w in vocab.stoi and w != TOKEN and not w.startswith("<") and len(w) > 2
             and n >= 50 and not_inf[w] / n >= 0.7 and source[w] / n <= 0.5]
    return sorted(found, key=lambda w: (-not_inf[w] / doc_freq[w], w))


class Scorer:
    """Runs one checkpoint on edited versions of a set of test examples."""

    def __init__(self, ckpt_path: Path, features: dict, device: torch.device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.vocab = Vocabulary(ckpt["vocab"])
        self.model = build_model(ckpt["model"], len(self.vocab), len(TASK.classes), ModelConfig())
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()
        self.features, self.device = features, device

    @torch.no_grad()
    def probs(self, df: pd.DataFrame, texts: list[str]) -> np.ndarray:
        data = CrisisDataset(df.assign(tweet_text=texts), self.vocab, self.features)
        probs, _, _ = predict(self.model, make_loader(data, 512, shuffle=False), self.device)
        return probs


def run_tests(test: pd.DataFrame, controls: list[str], cues: list[str], features: dict, device: torch.device) -> pd.DataFrame:
    tokens = [tokenize(t) for t in test["tweet_text"]]
    has_token = np.array([TOKEN in t for t in tokens])
    n_token = np.array([t.count(TOKEN) for t in tokens])
    insert_pool = ((test["event_name"] != SOURCE_EVENT) & (test["y"] == INF)).to_numpy()
    y = test["y"].to_numpy()
    original_texts = [as_tokens_text(t) for t in test["tweet_text"]]
    removed_texts = [remove_token(t, TOKEN) for t in test["tweet_text"]]

    rows = []
    for model in MODELS:
        for seed in SEEDS:
            ckpt, saved = final_checkpoint(model, seed)
            if not np.array_equal(saved["image_id"].to_numpy(), test["image_id"].to_numpy()):
                raise ValueError(f"row order of the saved predictions for {model}/s{seed} differs")
            scorer = Scorer(ckpt, features, device)
            p_orig = scorer.probs(test, original_texts)
            saved_pred = saved["pred"].map({c: i for i, c in enumerate(TASK.classes)}).to_numpy()
            agreement = float((p_orig.argmax(1) == saved_pred).mean())
            if agreement < 0.999:
                raise RuntimeError(f"{ckpt.name} does not reproduce its saved predictions ({agreement:.4f})")

            # Removal: only the tweets that contain the token are edited.
            sub = test[has_token]
            p_rm = scorer.probs(sub, [removed_texts[i] for i in np.flatnonzero(has_token)])
            rng = np.random.default_rng(seed)
            control_texts = [remove_random_tokens(test["tweet_text"].iat[i], n_token[i], rng, protect=TOKEN)
                             for i in np.flatnonzero(has_token)]
            p_ctrl = scorer.probs(sub, control_texts)
            p_all_rm = p_orig.copy()
            p_all_rm[has_token] = p_rm

            # Insertion: informative tweets from the other events, originally predicted informative.
            base = insert_pool & (p_orig.argmax(1) == INF)
            idx = np.flatnonzero(base)
            pool = test.iloc[idx]
            p_ins = scorer.probs(pool, [append_token(test["tweet_text"].iat[i], TOKEN) for i in idx])
            ctrl_flips, cue_flips = (
                [(scorer.probs(pool, [append_token(test["tweet_text"].iat[i], w) for i in idx]).argmax(1)
                  == NOT_INF).mean() for w in words]
                for words in (controls, cues)
            )

            rows.append({
                "model": model, "seed": seed, "checkpoint": ckpt.stem, "reproduced": round(agreement, 4),
                "n_with_token": int(has_token.sum()),
                "p_not_inf_original": float(p_orig[has_token, NOT_INF].mean()),
                "p_not_inf_removed": float(p_rm[:, NOT_INF].mean()),
                "p_not_inf_control_removed": float(p_ctrl[:, NOT_INF].mean()),
                "acc_original": float((p_orig[has_token].argmax(1) == y[has_token]).mean()),
                "acc_removed": float((p_rm.argmax(1) == y[has_token]).mean()),
                "acc_control_removed": float((p_ctrl.argmax(1) == y[has_token]).mean()),
                "test_macro_f1_original": macro_f1(y, p_orig.argmax(1), 2),
                "test_macro_f1_removed": macro_f1(y, p_all_rm.argmax(1), 2),
                "n_insert_pool": len(idx),
                "flip_rate_token": float((p_ins.argmax(1) == NOT_INF).mean()),
                "flip_rate_control_mean": float(np.mean(ctrl_flips)),
                "flip_rate_control_max": float(np.max(ctrl_flips)),
                "flip_rate_cue_mean": float(np.mean(cue_flips)),
                "flip_rate_cue_max": float(np.max(cue_flips)),
            })
            r = rows[-1]
            print(f"{model:14s} s{seed}: P(not inf) {r['p_not_inf_original']:.3f} -> removed "
                  f"{r['p_not_inf_removed']:.3f} (control {r['p_not_inf_control_removed']:.3f}); "
                  f"flips {r['flip_rate_token']:.3f} (control {r['flip_rate_control_mean']:.3f})")
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in results.columns if c.startswith(("p_not_inf", "acc_", "test_macro", "flip_rate"))]
    agg = results.groupby("model", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.round(4).reset_index()


def plot(results: pd.DataFrame, path: Path) -> None:
    names = {"text_cnn": "Text\n(CNN)", "fusion_cnn": "Fusion\n(CNN)",
             "text_bilstm": "Text\n(BiLSTM)", "fusion_bilstm": "Fusion\n(BiLSTM)"}
    means = results.groupby("model", sort=False).mean(numeric_only=True).loc[list(MODELS)]
    stds = results.groupby("model", sort=False).std(numeric_only=True).loc[list(MODELS)]
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.6))
    panels = [
        (axes[0], [("p_not_inf_original", "original", "#9c9c9c"),
                   ("p_not_inf_control_removed", "random tokens removed", "#257de0"),
                   ("p_not_inf_removed", f"'{TOKEN}' removed", "#f47230")],
         f"Tweets containing '{TOKEN}' (n={results['n_with_token'].iat[0]})", "mean P(not informative)"),
        (axes[1], [("flip_rate_control_mean", "control word appended", "#257de0"),
                   ("flip_rate_cue_mean", "other cue word appended", "#8e7cc3"),
                   ("flip_rate_token", f"'{TOKEN}' appended", "#f47230")],
         f"Informative tweets from other events (n≈{int(results['n_insert_pool'].mean())})",
         "flipped to not informative"),
    ]
    for (ax, series, title, ylabel), ymax in zip(panels, (1.0, 0.35)):
        width = 0.8 / len(series)
        for k, (col, label, colour) in enumerate(series):
            pos = x - 0.4 + width * (k + 0.5)
            ax.bar(pos, means[col], width * 0.92, yerr=stds[col], color=colour, label=label,
                   error_kw={"elinewidth": 1, "ecolor": "#4d4d4d"})
        ax.set_xticks(x, [names[m] for m in MODELS], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.24), handlelength=1.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot-only", action="store_true", help="redraw the figure from shortcut_mora.csv")
    args = parser.parse_args()
    if args.plot_only:
        plot(pd.read_csv(TABLES_DIR / "shortcut_mora.csv"), FIGURES_DIR / "shortcut_mora.png")
        return

    train, test = load_split("A", "train"), load_split("A", "test")
    with RunLogger(
        part="A", task=TASK.name, model="shortcut_test", run_type="exploratory",
        purpose=f"counterfactual test of the '{TOKEN}' shortcut on saved checkpoints (inference only)",
        n_train=0, batch_size=512, reused_artefacts="final Part A checkpoints; cached ResNet18 features",
    ) as run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vocab = Vocabulary(torch.load(final_checkpoint("text_cnn", 0)[0], weights_only=True)["vocab"])
        controls = control_words(train, vocab)
        cues = cue_words(train, vocab)
        print(f"control words ({len(controls)}): {', '.join(controls)}")
        print(f"cue words ({len(cues)}): {', '.join(cues)}")
        results = run_tests(test, controls, cues, load_feature_cache(), device)
        run.update(notes=f"control words: {' '.join(controls)}; cue words: {' '.join(cues)}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(TABLES_DIR / "shortcut_mora.csv", index=False)
    summary = summarise(results)
    (TABLES_DIR / "shortcut_summary.md").write_text(
        f"Control words: {', '.join(controls)}\n\nCue words: {', '.join(cues)}\n\n" + summary.to_markdown(index=False) + "\n", encoding="utf-8")
    plot(results, FIGURES_DIR / "shortcut_mora.png")
    print(summary.T.to_string())


if __name__ == "__main__":
    main()
