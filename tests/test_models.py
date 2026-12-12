import pytest
import torch

from crisismmd.models import MODELS, build_model, count_trainable


def make_batch(batch_size=4, seq_len=64, vocab=50):
    lengths = torch.tensor([64, 10, 3, 1])[:batch_size]
    tokens = torch.zeros(batch_size, seq_len, dtype=torch.long)
    for i, n in enumerate(lengths):
        tokens[i, :n] = torch.randint(2, vocab, (int(n),))
    return {"tokens": tokens, "lengths": lengths, "image": torch.randn(batch_size, 512)}


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n_classes", [2, 5])
def test_models_produce_logits(name, n_classes):
    model = build_model(name, vocab_size=50, n_classes=n_classes)
    logits = model(make_batch())
    assert logits.shape == (4, n_classes)
    assert torch.isfinite(logits).all()


def test_fusion_swap_keeps_image_branch_and_head_identical():
    cnn = build_model("fusion_cnn", vocab_size=50, n_classes=2)
    lstm = build_model("fusion_bilstm", vocab_size=50, n_classes=2)
    assert cnn.text_encoder.out_dim == lstm.text_encoder.out_dim == 300
    head_shapes = lambda m: [p.shape for p in m.head.parameters()]  # noqa: E731
    assert head_shapes(cnn) == head_shapes(lstm)


def test_padding_does_not_change_textcnn_output():
    model = build_model("text_cnn", vocab_size=50, n_classes=2).eval()
    tokens = torch.zeros(1, 64, dtype=torch.long)
    tokens[0, :5] = torch.tensor([5, 6, 7, 8, 9])
    short = {"tokens": tokens[:, :8], "lengths": torch.tensor([5]), "image": torch.randn(1, 512)}
    long = {"tokens": tokens, "lengths": torch.tensor([5]), "image": torch.randn(1, 512)}
    with torch.no_grad():
        enc = model.text_encoder
        assert torch.allclose(enc(short["tokens"], short["lengths"]), enc(long["tokens"], long["lengths"]), atol=1e-6)


def test_image_model_ignores_text():
    model = build_model("image_mlp", vocab_size=50, n_classes=2).eval()
    batch = make_batch()
    other = dict(batch, tokens=torch.randint(2, 50, batch["tokens"].shape))
    with torch.no_grad():
        assert torch.equal(model(batch), model(other))


def test_parameter_counts_are_reported():
    assert count_trainable(build_model("image_mlp", 50, 2)) == 512 * 256 + 256 + 256 * 2 + 2


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model("fusion_transformer", vocab_size=10, n_classes=2)
