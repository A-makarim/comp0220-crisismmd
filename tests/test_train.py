import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from crisismmd.metrics import classification_report, macro_f1
from crisismmd.models import build_model
from crisismmd.train import (
    TrainConfig,
    balanced_sampler,
    class_weights_from_labels,
    make_loader,
    predict,
    set_seed,
    train,
)


class ToyDataset(Dataset):
    """Label is decided by the first image feature, so the image model can learn it."""

    def __init__(self, n=256, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.y = torch.randint(0, 2, (n,), generator=g)
        self.image = torch.randn(n, 512, generator=g)
        self.image[:, :8] += 3 * (2 * self.y[:, None] - 1)  # clear signal in 8 features
        self.tokens = torch.randint(2, 20, (n, 8), generator=g)
        self.lengths = torch.full((n,), 8)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return {"tokens": self.tokens[i], "lengths": self.lengths[i], "image": self.image[i], "y": self.y[i],
                "index": torch.tensor(i)}


def test_training_learns_and_keeps_best_weights():
    set_seed(0)
    device = torch.device("cpu")
    model = build_model("image_mlp", vocab_size=20, n_classes=2)
    train_loader = make_loader(ToyDataset(512, seed=0), 64, shuffle=True)
    val_loader = make_loader(ToyDataset(256, seed=1), 64, shuffle=False)

    result = train(model, train_loader, val_loader, 2, TrainConfig(max_epochs=6), device, log=lambda *_: None)

    assert result.best_val_f1 > 0.8
    assert 1 <= result.best_epoch <= result.epochs_completed <= 6
    probs, y, _ = predict(model, val_loader, device)
    assert macro_f1(y, probs.argmax(1), 2) == pytest.approx(result.best_val_f1)


def test_selection_averages_multiple_validation_conditions():
    set_seed(0)
    model = build_model("image_mlp", vocab_size=20, n_classes=2)
    train_loader = make_loader(ToyDataset(256, seed=0), 64, shuffle=True)
    vals = {"a": make_loader(ToyDataset(64, seed=1), 64, shuffle=False),
            "b": make_loader(ToyDataset(64, seed=2), 64, shuffle=False)}
    result = train(model, train_loader, vals, 2, TrainConfig(max_epochs=2), torch.device("cpu"), log=lambda *_: None)
    last = result.history[-1]
    assert last["val_macro_f1"] == pytest.approx((last["val_macro_f1_a"] + last["val_macro_f1_b"]) / 2)


def test_early_stopping_respects_patience():
    set_seed(0)
    model = build_model("image_mlp", vocab_size=20, n_classes=2)
    loader = make_loader(ToyDataset(128), 64, shuffle=False)
    cfg = TrainConfig(max_epochs=20, patience=2, lr=0.0)  # lr=0: no improvement after epoch 1
    result = train(model, loader, loader, 2, cfg, torch.device("cpu"), log=lambda *_: None)
    assert result.best_epoch == 1
    assert result.epochs_completed == 3
    assert result.stopped_early


def test_seeding_gives_identical_initialisation():
    def init_weights(seed):
        set_seed(seed)
        return torch.cat([p.flatten() for p in build_model("fusion_cnn", 20, 2).parameters()])

    assert torch.equal(init_weights(3), init_weights(3))
    assert not torch.equal(init_weights(3), init_weights(4))


def test_class_weights_are_inverse_frequency():
    w = class_weights_from_labels(np.array([0, 0, 0, 1]), 2)
    assert torch.allclose(w, torch.tensor([4 / 6, 2.0]))
    with pytest.raises(ValueError):
        class_weights_from_labels(np.array([0, 0]), 2)


def test_macro_f1_counts_missing_classes():
    # predicting only class 0 on a 3-class task must not ignore classes 1 and 2
    assert macro_f1([0, 1, 2], [0, 0, 0], 3) == pytest.approx((0.5 + 0 + 0) / 3)


def test_report_counts_correct_per_class():
    report = classification_report([0, 1, 1, 2], [0, 1, 0, 2], ("a", "b", "c"))
    assert report["per_class"]["b"]["correct"] == 1
    assert report["per_class"]["b"]["support"] == 2
    assert report["confusion_matrix"][1] == [1, 1, 0]


def test_logged_training_loss_is_the_weighted_mean_with_class_weights():
    # lr=0 and no dropout: the model never changes, so the logged epoch loss must equal
    # the class-weighted cross-entropy over the whole training set
    set_seed(0)
    model = build_model("image_mlp", vocab_size=20, n_classes=2)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    data = ToyDataset(200, seed=0)
    weights = torch.tensor([1.0, 3.0])
    result = train(model, make_loader(data, 64, shuffle=False), make_loader(ToyDataset(64, seed=1), 64, shuffle=False),
                   2, TrainConfig(lr=0.0, max_epochs=1), torch.device("cpu"), class_weights=weights,
                   log=lambda *_: None)
    model.eval()
    with torch.no_grad():
        batch = {"tokens": data.tokens, "lengths": data.lengths, "image": data.image}
        expected = torch.nn.functional.cross_entropy(model(batch), data.y, weight=weights).item()
    assert result.history[0]["train_loss"] == pytest.approx(expected, rel=1e-5)


def test_balanced_sampler_draws_classes_equally():
    labels = np.array([0] * 900 + [1] * 90 + [2] * 10)
    drawn = np.bincount(labels[list(balanced_sampler(labels, 3, seed=0))], minlength=3)
    assert drawn.sum() == 1000
    assert (abs(drawn / 1000 - 1 / 3) < 0.06).all()
