import sys
from pathlib import Path

import torch
from torch import nn


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "STD-PLM" / "src"))

from model.model import ComplementaryDualPathModel, NodeHorizonComplementaryFusion


class ConstantPath(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, template):
        return torch.full_like(template, self.value), [template.sum() * 0]


def test_node_horizon_fusion_applies_equal_weight_and_bias():
    bias = torch.tensor([[[1.0, -1.0], [2.0, -2.0]]])
    fusion = NodeHorizonComplementaryFusion(
        node_count=2,
        output_len=2,
        candidate_weight=0.5,
        node_horizon_bias=bias,
    )
    baseline = torch.zeros(3, 2, 2)
    candidate = torch.full_like(baseline, 4.0)

    output = fusion(baseline, candidate)

    assert torch.allclose(output, torch.full_like(output, 2.0) + bias)


def test_dual_path_model_combines_predictions_and_auxiliary_losses():
    fusion = NodeHorizonComplementaryFusion(node_count=2, output_len=2)
    model = ComplementaryDualPathModel(
        ConstantPath(2.0), ConstantPath(6.0), fusion
    )
    template = torch.zeros(1, 2, 2)

    prediction, losses = model(template)

    assert torch.allclose(prediction, torch.full_like(prediction, 4.0))
    assert len(losses) == 2
