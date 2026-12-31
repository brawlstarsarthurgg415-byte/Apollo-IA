import math
import unittest

import torch

from train import batch_sft, encode_sft_documents, evaluate_sft_token_loss, evaluate_token_loss


class ConstantLogitModel(torch.nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.calls = 0

    def forward(self, values):
        self.calls += 1
        return torch.zeros((*values.shape, self.vocab_size), dtype=torch.float32, device=values.device)


class TrainingSelectionTests(unittest.TestCase):
    def test_full_validation_visits_every_document_deterministically(self):
        model = ConstantLogitModel(vocab_size=4)
        model.train()
        docs = [
            [0, 1, 2, 3, 0],
            [1, 2, 3, 0, 1, 2],
        ]
        loss, token_count = evaluate_token_loss(
            model, docs, context=2, device=torch.device("cpu"), vocab_size=4
        )
        self.assertAlmostEqual(loss, math.log(4), places=6)
        self.assertEqual(token_count, 9)
        self.assertEqual(model.calls, 5)
        self.assertTrue(model.training)

    def test_sft_documents_include_bos_eos_per_example(self):
        from apollo.tokenizer import ByteBPETokenizer
        from train import SFT_EXAMPLE_SEPARATOR, encode_documents

        first = "SYSTEM A\nPedido do usuário:\nCrie uma forma.\nSaída completa:\n<html></html>"
        second = "SYSTEM B\nPedido do usuário:\nCrie uma capa.\nSaída completa:\n<svg></svg>"
        tokenizer = ByteBPETokenizer.train([first, second], vocab_size=260)
        document = first + SFT_EXAMPLE_SEPARATOR + second
        encoded = encode_documents(
            tokenizer, [("pair.txt", document, "sha")], context=512,
            label="Training", sft_format=True,
        )[0]
        self.assertEqual(encoded[0], 1)
        self.assertEqual(encoded[-1], 2)
        self.assertEqual(encoded.count(1), 2)
        self.assertEqual(encoded.count(2), 2)

    def test_sft_batch_masks_prompt_and_trains_only_answer_plus_eos(self):
        from apollo.tokenizer import ByteBPETokenizer

        sample = (
            "Você é o agente de programação da Apollo.\n"
            "Pedido do usuário:\nCrie um pequeno componente original.\n"
            "Saída completa:\n<svg><title>Lua</title></svg>"
        )
        tokenizer = ByteBPETokenizer.train([sample], vocab_size=260)
        examples = encode_sft_documents(
            tokenizer, [("answer.txt", sample, "sha256")], "Training"
        )
        ids, answer_start = examples[0]
        _x, labels = batch_sft(
            examples, size=1, ctx=len(ids) - 1, device=torch.device("cpu")
        )
        supervised = labels[0][labels[0] != -100].tolist()
        self.assertEqual(supervised, ids[answer_start:])
        self.assertTrue((labels[0][:answer_start - 1] == -100).all())

    def test_sft_validation_counts_answer_tokens_and_eos_only(self):
        from apollo.tokenizer import ByteBPETokenizer

        sample = (
            "Você é o agente visual da Apollo.\n"
            "Pedido do usuário:\nCrie uma capa simples.\n"
            "Saída completa:\n<svg/>"
        )
        tokenizer = ByteBPETokenizer.train([sample], vocab_size=260)
        examples = encode_sft_documents(
            tokenizer, [("cover.txt", sample, "sha256")], "Validation"
        )
        ids, answer_start = examples[0]
        model = ConstantLogitModel(vocab_size=tokenizer.vocab_size)
        model.train()
        loss, token_count = evaluate_sft_token_loss(
            model, examples, context=max(2, len(ids) - 1),
            device=torch.device("cpu"), vocab_size=tokenizer.vocab_size,
        )
        self.assertEqual(token_count, len(ids) - answer_start)
        self.assertAlmostEqual(loss, math.log(tokenizer.vocab_size), places=6)
        self.assertTrue(model.training)

    def test_variable_length_batch_pads_targets_with_ignore_index(self):
        from train import batch
        torch.manual_seed(3)
        x, y = batch(
            [[1, 10, 11, 2], [1, 20, 21, 22, 23, 24, 2]],
            size=2, ctx=32, device=torch.device("cpu"),
        )
        self.assertEqual(x.shape, y.shape)
        self.assertEqual(x.shape[0], 2)
        self.assertTrue((y == -100).any())
        self.assertTrue((x[y == -100] == 0).all())

    def test_validation_is_independent_of_rng_state(self):
        model = ConstantLogitModel(vocab_size=4)
        docs = [[0, 1, 2, 3], [3, 2, 1, 0]]
        torch.manual_seed(1)
        first = evaluate_token_loss(model, docs, 2, torch.device("cpu"), 4)
        torch.manual_seed(999)
        second = evaluate_token_loss(model, docs, 2, torch.device("cpu"), 4)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
