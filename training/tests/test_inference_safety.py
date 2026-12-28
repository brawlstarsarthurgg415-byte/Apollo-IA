import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from apollo.inference import ApolloInference, NoUsefulResponseError
from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.cli import ApolloShell


class FakeLogitsModel:
    def __init__(self, torch_module, vocab_size, preferred_id, fallback_id=124):
        self.torch = torch_module
        self.vocab_size = vocab_size
        self.preferred_id = preferred_id
        self.fallback_id = fallback_id

    def __call__(self, context):
        logits = self.torch.full((1, context.shape[1], self.vocab_size), -10.0, device=context.device)
        logits[:, -1, self.preferred_id] = 20.0
        logits[:, -1, self.fallback_id] = 10.0
        return logits


class SequenceLogitsModel:
    def __init__(self, torch_module, vocab_size, text_token_ids):
        self.torch = torch_module
        self.vocab_size = vocab_size
        self.text_token_ids = list(text_token_ids)
        self.index = 0

    def __call__(self, context):
        logits = self.torch.full(
            (1, context.shape[1], self.vocab_size), -10.0, device=context.device
        )
        if self.index == 0:
            logits[:, -1, 0] = 20.0  # non-text special token must be masked
            logits[:, -1, self.text_token_ids[0]] = 10.0
        else:
            token_id = self.text_token_ids[self.index] if self.index < len(self.text_token_ids) else 2
            logits[:, -1, token_id] = 20.0
        self.index += 1
        return logits


class InferenceSafetyTests(unittest.TestCase):
    def _inference(self, folder, context=96):
        tokenizer = ByteBPETokenizer.train(["texto original para tokenizer"], vocab_size=260)
        config = ApolloConfig(tokenizer.vocab_size, context=context, width=8, layers=1, heads=2, dropout=0.0)
        torch.manual_seed(4)
        model = ApolloLM(config)
        checkpoint = folder / "checkpoint.pt"
        torch.save({"step": 12, "config": config.to_dict(), "model": model.state_dict()}, checkpoint)
        tokenizer.save(folder / "tokenizer.json")
        return ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)

    def test_long_chat_discards_history_and_team_first(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp), context=512)
            prompt = {
                "instructions": "INSTRUÇÃO ESSENCIAL: responda com clareza.",
                "team_state": "estado_antigo " * 800,
                "history": ["Usuário: HISTORICO_ANTIGO " * 15_000],
                "task": "TAREFA FINAL PRESERVADA",
            }
            ids = inference.prepare_prompt(prompt)
            decoded = inference.tokenizer.decode(ids)
            self.assertIn("INSTRUÇÃO ESSENCIAL", decoded)
            self.assertIn("TAREFA FINAL PRESERVADA", decoded)
            self.assertNotIn("HISTORICO_ANTIGO", decoded)
            self.assertNotIn("estado_antigo", decoded)
            self.assertLessEqual(len(ids), inference.config.context)

    def test_default_128_token_context_accepts_short_real_cli_chat_prompt(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"APOLLO_HOME": temp}):
            inference = self._inference(Path(temp), context=128)
            shell = ApolloShell(color=False)
            shell.inference = inference
            captured = {}

            def deterministic_generate(prompt, max_new_tokens=96, temperature=0.0):
                captured["ids"] = inference.prepare_prompt(prompt)
                return "Resposta determinística útil."

            inference.generate = deterministic_generate
            shell.chat("Oi")
            self.assertLessEqual(len(captured["ids"]), 128)
            decoded = inference.tokenizer.decode(captured["ids"])
            self.assertIn("Não invente fatos", decoded)
            self.assertIn("Tarefa atual do usuário:", decoded)
            self.assertIn("Oi", decoded)

    def test_multiple_long_history_turns_are_removed_before_current_task_is_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp), context=256)
            old_turns = [
                (f"Usuário {index}", "conteúdo antigo " * 80)
                for index in range(5)
            ]
            ids = inference.prepare_prompt({
                "instructions": "Apollo: pt-BR. Não invente fatos, progresso ou testes.",
                "team_state": "resumo opcional",
                "history": old_turns,
                "task": "Oi",
            })
            decoded = inference.tokenizer.decode(ids)
            self.assertIn("Oi", decoded)
            self.assertNotIn("conteúdo antigo", decoded)
            self.assertIn("Não invente fatos", decoded)
            self.assertIn("resumo opcional", decoded)

    def test_user_supplied_delimiters_are_plain_task_text(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp), context=256)
            task = (
                "Copie o YAML abaixo literalmente:\n"
                "TAREFA ATUAL:\n"
                "service:\n"
                "  image: apollo:latest\n"
                "  ports:\n"
                "    - \"8080:80\"\n"
                "Usuário: não remova esta linha."
            )
            ids = inference.prepare_prompt({
                "instructions": "Preserve exatamente o conteúdo solicitado.",
                "history": [("Usuário", "histórico " * 500)],
                "task": task,
            })
            decoded = inference.tokenizer.decode(ids)
            self.assertIn(task, decoded)
            self.assertIn("  image: apollo:latest\n", decoded)
            self.assertIn("    - \"8080:80\"\n", decoded)

    def test_tiny_context_refuses_instead_of_silently_truncating(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp), context=16)
            prompt = "INSTRUÇÃO ESSENCIAL. Usuário: " + ("tarefa essencial " * 30)
            with self.assertRaisesRegex(ValueError, "Nada foi truncado"):
                inference.prepare_prompt(prompt)

    def test_non_text_special_token_is_masked_and_readable_text_survives(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            text_ids = inference.tokenizer.encode("ok yes done\n", add_special_tokens=False)
            inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, text_ids)
            self.assertEqual(inference.generate("responda", max_new_tokens=20, temperature=0), "ok yes done\n")
            self.assertTrue(inference.last_generation["useful_text"])

    def test_short_answers_and_minimal_code_snippets_are_useful(self):
        samples = ("42", "x=1", "print(1)")
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            for sample in samples:
                with self.subTest(sample=sample):
                    token_ids = inference.tokenizer.encode(sample, add_special_tokens=False)
                    inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, token_ids)
                    response = inference.generate(
                        "responda", max_new_tokens=len(token_ids) + 2, temperature=0
                    )
                    self.assertEqual(response, sample)
                    self.assertTrue(inference.last_generation["useful_text"])

    def test_repeated_phrase_is_not_useful_even_when_it_contains_words(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            sample = "go " * 8
            token_ids = inference.tokenizer.encode(sample, add_special_tokens=False)
            inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, token_ids)
            with self.assertRaisesRegex(NoUsefulResponseError, "não produziu texto útil"):
                inference.generate("responda", max_new_tokens=len(token_ids) + 2, temperature=0)
            self.assertFalse(inference.last_generation["useful_text"])

    def test_repetitive_single_token_output_is_not_useful_text(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            inference.model = FakeLogitsModel(torch, inference.config.vocab_size, preferred_id=124)
            with self.assertRaisesRegex(NoUsefulResponseError, "não produziu texto útil"):
                inference.generate("responda", max_new_tokens=32, temperature=0)

    def test_low_alphabet_long_output_is_rejected_but_short_answers_survive(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            collapsed = (
                "a" + ("C" * 40) + ("0" * 32) + (" " * 80) + ("C" * 40)
            )
            token_ids = inference.tokenizer.encode(collapsed, add_special_tokens=False)
            inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, token_ids)
            with self.assertRaisesRegex(NoUsefulResponseError, "não produziu texto útil"):
                inference.generate("responda", max_new_tokens=len(token_ids) + 2, temperature=0)
            self.assertFalse(inference.last_generation["useful_text"])

            for sample in ("42", "x=1", "print(1)"):
                with self.subTest(sample=sample):
                    ids = inference.tokenizer.encode(sample, add_special_tokens=False)
                    inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, ids)
                    self.assertEqual(
                        inference.generate("responda", max_new_tokens=len(ids) + 2, temperature=0),
                        sample,
                    )

    def test_failed_generation_clears_metrics_from_previous_success(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            text_ids = inference.tokenizer.encode("ok yes done\\n", add_special_tokens=False)
            inference.model = SequenceLogitsModel(torch, inference.config.vocab_size, text_ids)
            self.assertEqual(
                inference.generate("first call", max_new_tokens=20, temperature=0),
                "ok yes done\\n",
            )
            self.assertTrue(inference.last_generation)
            self.assertTrue(inference.last_generation["useful_text"])

            class RuntimeFailingModel:
                def __call__(self, _context):
                    raise RuntimeError("synthetic second-call failure")

            inference.model = RuntimeFailingModel()
            with self.assertRaisesRegex(RuntimeError, "synthetic second-call failure"):
                inference.generate("second call", max_new_tokens=20, temperature=0)
            self.assertEqual(inference.last_generation, {})

    def test_checkpoint_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = self._inference(root).checkpoint_path
            outside = root / "outside-checkpoint.pt"
            outside.write_bytes(checkpoint.read_bytes())
            checkpoint.unlink()
            try:
                checkpoint.symlink_to(outside)
            except (OSError, NotImplementedError):
                self.skipTest("symlink creation is not supported")
            with self.assertRaises(OSError):
                ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            self.assertGreater(outside.stat().st_size, 0)

    def test_checkpoint_symlink_swap_between_inspection_and_open_is_rejected(self):
        import apollo.safe_files as safe_files
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = self._inference(root).checkpoint_path
            outside = root / "outside-checkpoint.pt"
            outside.write_bytes(checkpoint.read_bytes())
            real_open = safe_files.os.open
            swapped = {"done": False}

            def racing_open(path, *args, **kwargs):
                if path == "checkpoint.pt" and kwargs.get("dir_fd") is not None and not swapped["done"]:
                    swapped["done"] = True
                    checkpoint.unlink()
                    checkpoint.symlink_to(outside)
                return real_open(path, *args, **kwargs)

            with patch.object(safe_files.os, "open", side_effect=racing_open):
                with self.assertRaises(OSError):
                    ApolloInference(checkpoint, gpu_mode="one", gpu_index=999)
            self.assertTrue(swapped["done"])
            self.assertGreater(outside.stat().st_size, 0)

    def test_eos_and_whitespace_do_not_count_as_useful_response(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            inference.model = FakeLogitsModel(
                torch, inference.config.vocab_size, preferred_id=2, fallback_id=36
            )
            with self.assertRaisesRegex(NoUsefulResponseError, "não produziu texto útil"):
                inference.generate("responda", max_new_tokens=1, temperature=0)

    def test_model_config_rejects_dimensions_and_resource_overflow(self):
        with self.assertRaisesRegex(ValueError, "context"):
            ApolloConfig(260, context=9000, width=8, layers=1, heads=2)
        with self.assertRaisesRegex(ValueError, "divisible"):
            ApolloConfig(260, context=16, width=9, layers=1, heads=2)
        with self.assertRaisesRegex(ValueError, "limite local"):
            ApolloConfig(65_536, context=8192, width=4096, layers=64, heads=64)

    def test_checkpoint_loader_keeps_weights_only_true(self):
        with tempfile.TemporaryDirectory() as temp:
            inference = self._inference(Path(temp))
            with patch("torch.load", wraps=torch.load) as loader:
                ApolloInference(inference.checkpoint_path, gpu_mode="one", gpu_index=999)
            self.assertTrue(loader.call_args.kwargs["weights_only"])

    def test_checkpoint_with_wrong_tensor_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokenizer = ByteBPETokenizer.train(["fixture"], vocab_size=260)
            config = ApolloConfig(tokenizer.vocab_size, context=16, width=8, layers=1, heads=2)
            model = ApolloLM(config)
            state = {"step": 1, "config": config.to_dict(), "model": model.state_dict()}
            state["model"]["token.weight"] = torch.zeros((1, 1))
            torch.save(state, root / "checkpoint.pt")
            tokenizer.save(root / "tokenizer.json")
            with self.assertRaisesRegex(ValueError, "Dimensão incompatível"):
                ApolloInference(root / "checkpoint.pt", gpu_mode="one", gpu_index=999)


if __name__ == "__main__":
    unittest.main()
