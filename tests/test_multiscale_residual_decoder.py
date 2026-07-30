import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "STD-PLM" / "src"))

from model.model import MultiScaleResidualDecoder


def test_multiscale_residual_decoder_preserves_initial_prediction_and_gradients():
    torch.manual_seed(17)
    head = MultiScaleResidualDecoder(
        sample_len=12,
        input_dim=1,
        output_len=12,
        output_dim=1,
    )
    base = torch.randn(2, 3, 12, requires_grad=True)
    history = torch.randn(2, 3, 12)

    out = head(base, history)

    assert out.shape == base.shape
    assert torch.allclose(out, base)
    out.square().mean().backward()
    assert base.grad is not None
    assert head.residual_mlp[-1].weight.grad is not None
