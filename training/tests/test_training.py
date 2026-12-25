import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from evaluate import evaluate
from train import train,validate_split

class TrainingSmokeTests(unittest.TestCase):
    def _dataset(self,root):
        train_dir=root/"corpus"; val_dir=root/"validation"; train_dir.mkdir(); val_dir.mkdir()
        (train_dir/"train_a.txt").write_text("def soma(a, b):\n    return a + b\n"*20,encoding="utf-8")
        (train_dir/"train_b.txt").write_text("def dobro(valor):\n    return valor * 2\n"*20,encoding="utf-8")
        (val_dir/"validacao.txt").write_text("def subtrai(a, b):\n    return a - b\n"*20,encoding="utf-8")
        (train_dir/"manifest.jsonl").write_text('{"source_id":"project-treino","project":"repo-treino","split":"corpus"}\n',encoding="utf-8")
        (val_dir/"manifest.jsonl").write_text('{"source_id":"project-validacao","project":"repo-validacao","split":"validation"}\n',encoding="utf-8")
        return train_dir,val_dir

    def test_missing_independent_validation_is_an_error(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); train_dir=root/"corpus"; train_dir.mkdir()
            (train_dir/"only.txt").write_text("print('train') "*20,encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Validation"): validate_split(train_dir,root/"missing-validation")

    def test_same_text_cannot_be_in_both_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); train_dir=root/"corpus"; val_dir=root/"validation"
            train_dir.mkdir(); val_dir.mkdir(); sample="def f(): return 1\n"*20
            (train_dir/"a.txt").write_text(sample,encoding="utf-8"); (val_dir/"b.txt").write_text(sample,encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"duplicates"): validate_split(train_dir,val_dir)

    def test_same_project_cannot_leak_across_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            train_dir,val_dir=self._dataset(Path(temp))
            (val_dir/"manifest.jsonl").write_text('{"source_id":"other-source","project":"repo-treino","split":"validation"}\n',encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"same source/project"): validate_split(train_dir,val_dir)

    def test_real_pytorch_smoke_training_and_checkpoint_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); train_dir,val_dir=self._dataset(root); out=root/"runs"/"apollo-smoke"
            args=SimpleNamespace(data=str(train_dir),validation_data=str(val_dir),out=str(out),steps=2,batch_size=2,context=8,width=16,layers=1,heads=2,vocab_size=270,lr=1e-3,checkpoint_every=1,log_every=1,seed=11,resume=False)
            summary=train(args); self.assertEqual(summary["steps"],2)
            checkpoint=out/"checkpoint.pt"; self.assertTrue(checkpoint.exists()); self.assertTrue((out/"tokenizer.json").exists())
            result=evaluate(train_dir,val_dir,checkpoint); self.assertEqual(result["checkpoint_step"],2); self.assertGreater(result["tokens_evaluated"],0)

if __name__ == "__main__": unittest.main()
