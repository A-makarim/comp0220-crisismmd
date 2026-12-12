import torch
from PIL import Image

from crisismmd.features import ImageFiles, build_encoder


def test_encoder_is_frozen_and_outputs_512_features():
    encoder = build_encoder()
    assert not encoder.training
    assert not any(p.requires_grad for p in encoder.parameters())
    with torch.inference_mode():
        out = encoder(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 512)


def test_image_files_flags_unreadable_images(tmp_path):
    good = tmp_path / "good.png"
    Image.new("RGB", (300, 200), color=(10, 20, 30)).save(good)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    missing = tmp_path / "missing.jpg"

    ds = ImageFiles(["g", "b", "m"], [good, broken, missing])
    tensor, ok, _ = ds[0]
    assert ok and tensor.shape == (3, 224, 224)
    assert ds[1][1] is False
    assert ds[2][1] is False
