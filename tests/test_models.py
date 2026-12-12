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


def test_full_availability_matches_plain_fusion():
    torch.manual_seed(0)
    model = build_model("fusion_cnn", vocab_size=50, n_classes=2).eval()
    batch = make_batch()
    with torch.no_grad():
        plain = model(batch)
        flagged = model(dict(batch, text_avail=torch.ones(4), image_avail=torch.ones(4)))
    assert torch.allclose(plain, flagged)


def test_missing_modality_is_zeroed_and_flagged():
    model = build_model("fusion_cnn", vocab_size=50, n_classes=2, availability_indicators=True).eval()
    seen = {}
    model.head.register_forward_hook(lambda m, inp, out: seen.update(x=inp[0]))
    batch = make_batch()
    with torch.no_grad():
        model(dict(batch, text_avail=torch.tensor([1.0, 0, 1, 1]), image_avail=torch.tensor([1.0, 1, 0, 1])))
    x = seen["x"]
    assert x.shape[1] == 300 + 512 + 2
    assert torch.all(x[1, :300] == 0)               # text missing
    assert torch.all(x[2, 300:812] == 0)            # image missing
    assert torch.equal(x[:, -2:], torch.tensor([[1.0, 1], [0, 1], [1, 0], [1, 1]]))


def test_modality_dropout_never_hides_both_and_only_in_training():
    model = build_model("fusion_cnn", vocab_size=50, n_classes=2, availability_indicators=True,
                        modality_dropout=0.9)
    batch = make_batch()
    model.train()
    text_av, image_av = model._availability(batch)
    assert torch.all(text_av + image_av >= 1)
    model.eval()
    text_av, image_av = model._availability(batch)
    assert torch.all(text_av == 1) and torch.all(image_av == 1)


def test_unimodal_models_reject_missing_modality_options():
    with pytest.raises(ValueError):
        build_model("text_cnn", vocab_size=50, n_classes=2, modality_dropout=0.3)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model("fusion_transformer", vocab_size=10, n_classes=2)
