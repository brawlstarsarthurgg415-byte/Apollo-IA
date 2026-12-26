import unittest
import torch
from apollo.model import ApolloConfig, ApolloLM


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = ApolloLM(ApolloConfig(vocab_size=280,context=16,width=16,layers=1,heads=2,dropout=0.0))
        self.model.eval()

    def test_forward_shape_and_backward(self):
        tokens=torch.randint(0,280,(2,12))
        logits=self.model(tokens)
        self.assertEqual(tuple(logits.shape),(2,12,280))
        logits.square().mean().backward()
        self.assertIsNotNone(self.model.token.weight.grad)
        self.assertTrue(torch.isfinite(self.model.token.weight.grad).all())

    def test_causal_mask_blocks_future_token(self):
        first=torch.tensor([[10,11,12,13]])
        changed=torch.tensor([[10,11,99,98]])
        with torch.no_grad():
            a=self.model(first); b=self.model(changed)
        self.assertTrue(torch.allclose(a[:,:2],b[:,:2],atol=1e-6,rtol=1e-6))

    def test_context_limit(self):
        with self.assertRaises(ValueError):
            self.model(torch.zeros((1,17),dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
