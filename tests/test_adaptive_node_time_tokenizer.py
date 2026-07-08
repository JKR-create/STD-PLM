import sys
import unittest
from pathlib import Path

import torch

SRC = Path(__file__).resolve().parents[1] / "code" / "STD-PLM" / "src"
sys.path.insert(0, str(SRC))

from model.model import AdaptiveNodeTimeTokenizer


class AdaptiveNodeTimeTokenizerTest(unittest.TestCase):
    def test_preserves_token_shape_and_exposes_valid_gate(self):
        torch.manual_seed(7)
        batch_size = 2
        node_count = 5
        sample_len = 12
        features = 1
        emb_dim = 32
        node_emb_dim = 8
        tim_dim = 16

        module = AdaptiveNodeTimeTokenizer(
            sample_len=sample_len,
            features=features,
            node_emb_dim=node_emb_dim,
            emb_dim=emb_dim,
            tim_dim=tim_dim,
            dropout=0.0,
            use_node_embedding=True,
        )

        base_token = torch.randn(batch_size, node_count, emb_dim)
        x = torch.randn(batch_size, node_count, sample_len * features)
        te = torch.randn(batch_size, sample_len, tim_dim)
        ne = torch.randn(node_count, node_emb_dim)
        mask = torch.ones(batch_size, sample_len, node_count, features)

        out = module(base_token, x, te, ne, mask)

        self.assertEqual(out.shape, base_token.shape)
        self.assertEqual(module.last_gate.shape, base_token.shape)
        self.assertTrue(torch.all(module.last_gate >= 0))
        self.assertTrue(torch.all(module.last_gate <= 1))

    def test_initial_output_is_close_to_base_token(self):
        torch.manual_seed(11)
        module = AdaptiveNodeTimeTokenizer(
            sample_len=12,
            features=1,
            node_emb_dim=8,
            emb_dim=32,
            tim_dim=16,
            dropout=0.0,
            use_node_embedding=True,
        )

        base_token = torch.randn(2, 5, 32)
        x = torch.randn(2, 5, 12)
        te = torch.randn(2, 12, 16)
        ne = torch.randn(5, 8)
        mask = torch.ones(2, 12, 5, 1)

        out = module(base_token, x, te, ne, mask)

        self.assertLess(torch.mean(torch.abs(out - base_token)).item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
