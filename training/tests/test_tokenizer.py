import tempfile,unittest
from pathlib import Path
from apollo.tokenizer import ByteBPETokenizer
class Tests(unittest.TestCase):
 def test_roundtrip(self):
  samples=["Olá Apollo 🚀","def add(a,b): return a+b","acentuação çã"] ; t=ByteBPETokenizer.train(samples,300,1)
  for x in samples: self.assertEqual(t.decode(t.encode(x)),x)
 def test_save_load(self):
  t=ByteBPETokenizer.train(["abc abc","def def"],270,1)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"tok.json"; t.save(p); self.assertEqual(ByteBPETokenizer.load(p).decode(t.encode("abc def")),"abc def")
if __name__=="__main__": unittest.main()
