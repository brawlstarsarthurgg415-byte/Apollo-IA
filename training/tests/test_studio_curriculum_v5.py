import hashlib
import unittest
from pathlib import Path

from apollo.dataset import risk_findings
from apollo.tokenizer import ByteBPETokenizer
from prepare_studio_curriculum_v5 import LICENSES, SPLITS, SFT_EXAMPLE_SEPARATOR, _example
from train import encode_documents, batch
import torch

ROOT=Path(__file__).resolve().parents[1]

class StudioCurriculumV5Tests(unittest.TestCase):
    def test_train_validation_projects_disjoint(self):
        a={x[2] for x in SPLITS["corpus"]}; b={x[2] for x in SPLITS["validation"]}
        self.assertEqual(len(a),9); self.assertEqual(len(b),9); self.assertFalse(a&b)

    def test_all_sft_outputs_pass_real_format_validators(self):
        root=ROOT/"studio_curriculum_v5"
        for split,entries in (("train",SPLITS["corpus"]),("validation",SPLITS["validation"])):
            for name,_sid,_project,role in entries:
                path=root/split/name; text=path.read_text(encoding="utf-8")
                self.assertEqual(risk_findings(text),[],msg=str(path))
                stats=_example(path,role,text)
                self.assertGreater(stats["prompt_chars"],8)
                self.assertGreater(stats["answer_chars"],80)

    def test_sft_encoder_marks_each_example_with_bos_eos(self):
        a="SYSTEM\\nPedido do usuário:\\nPedido A.\\nSaída completa:\\n<svg/>"
        b="SYSTEM\\nPedido do usuário:\\nPedido B.\\nSaída completa:\\n<svg/>"
        tok=ByteBPETokenizer.train([a,b],vocab_size=260)
        enc=encode_documents(tok,[("pair.txt",a+SFT_EXAMPLE_SEPARATOR+b,"x")],context=128,label="test",sft_format=True)[0]
        self.assertEqual(enc[0],1); self.assertEqual(enc[-1],2)
        self.assertEqual(enc.count(1),2); self.assertEqual(enc.count(2),2)

    def test_variable_batch_ignores_padding(self):
        x,y=batch([[1,7,8,2],[1,9,10,11,12,2]],2,32,torch.device("cpu"))
        self.assertEqual(tuple(x.shape),tuple(y.shape))
        self.assertTrue((y==-100).any())
        self.assertTrue((x[y==-100]==0).all())

    def test_reference_mit_license_hashes(self):
        root=ROOT/"studio_curriculum_v5"/"THIRD_PARTY_LICENSES"
        for _,filename,expected,_marker in LICENSES:
            self.assertEqual(hashlib.sha256((root/filename).read_bytes()).hexdigest(),expected)

if __name__=="__main__": unittest.main()
