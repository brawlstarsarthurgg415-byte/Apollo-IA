import tempfile,unittest
from pathlib import Path
from apollo.tokenizer import ByteBPETokenizer
class Tests(unittest.TestCase):
 def test_roundtrip(self):
  samples=["Olá Apollo 🚀","def add(a,b): return a+b","acentuação çã"] ; t=ByteBPETokenizer.train(samples,300,1)
  for x in samples: self.assertEqual(t.decode(t.encode(x)),x)

 def test_fast_encoding_matches_sequential_reference(self):
  samples=[
   "aaaa aaaab aaaa",
   "banana bandana banana",
   "Olá Apollo 🚀 — partículas, geometria e WebGL",
   "function update(dt) { x += speed * dt; } " * 3,
  ]
  tokenizer=ByteBPETokenizer.train(samples,320,1)
  def slow_encode(text,add_special_tokens=True):
   ids=[4+byte for byte in text.encode("utf-8")]
   while len(ids)>1:
    choice=None
    rank=None
    for index in range(len(ids)-1):
     pair=(ids[index]-4,ids[index+1]-4)
     candidate=tokenizer.ranks.get(pair)
     if candidate is not None and (rank is None or candidate<rank):
      choice=index
      rank=candidate
    if choice is None:
     break
    ids[choice:choice+2]=[4+256+rank]
   return ([1]+ids+[2]) if add_special_tokens else ids
  for sample in samples:
   self.assertEqual(tokenizer.encode(sample),slow_encode(sample))
   self.assertEqual(tokenizer.decode(tokenizer.encode(sample)),sample)

 def test_bulk_merge_handles_overlapping_pairs_left_to_right(self):
  tokenizer=ByteBPETokenizer.train(["aaaa aaaa aaaa"],280,1)
  for sample in ("aaaa", "aaaaa", "aaaaaaaa", "aaaa aaaa"):
   self.assertEqual(tokenizer.decode(tokenizer.encode(sample)),sample)

 def test_save_load(self):
  t=ByteBPETokenizer.train(["abc abc","def def"],270,1)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"tok.json"; t.save(p); self.assertEqual(ByteBPETokenizer.load(p).decode(t.encode("abc def")),"abc def")
 def test_save_rejects_symlink_destination_without_following_it(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); target=root/"tokenizer.json"; outside=root/"outside.json"
   outside.write_text("sentinel")
   try:
    target.symlink_to(outside)
   except (OSError, NotImplementedError):
    self.skipTest("symlink creation is not supported")
   tokenizer=ByteBPETokenizer.train(["fixture fixture"],270,1)
   with self.assertRaises(OSError):
    tokenizer.save(target)
   self.assertEqual(outside.read_text(),"sentinel")

 def test_save_rejects_predictable_temporary_symlink(self):
  from unittest.mock import patch
  import apollo.safe_files as safe_files
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); target=root/"tokenizer.json"; outside=root/"outside.json"
   outside.write_text("sentinel")
   temporary=root/".tokenizer.json.apollo-fixed.tmp"
   try:
    temporary.symlink_to(outside)
   except (OSError, NotImplementedError):
    self.skipTest("symlink creation is not supported")
   tokenizer=ByteBPETokenizer.train(["fixture fixture"],270,1)
   with patch.object(safe_files.secrets,"token_hex",return_value="fixed"):
    with self.assertRaises(OSError):
     tokenizer.save(target)
   self.assertEqual(outside.read_text(),"sentinel")

 def test_load_rejects_symlink_and_open_time_swap(self):
  from unittest.mock import patch
  import apollo.safe_files as safe_files
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); target=root/"tokenizer.json"; outside=root/"outside.json"
   tokenizer=ByteBPETokenizer.train(["fixture fixture"],270,1)
   tokenizer.save(target)
   outside.write_bytes(target.read_bytes())
   target.unlink()
   try:
    target.symlink_to(outside)
   except (OSError, NotImplementedError):
    self.skipTest("symlink creation is not supported")
   with self.assertRaises(OSError):
    ByteBPETokenizer.load(target)
   target.unlink()
   tokenizer.save(target)
   real_open=safe_files.os.open
   swapped={"done":False}
   def racing_open(path,*args,**kwargs):
    if path=="tokenizer.json" and kwargs.get("dir_fd") is not None and not swapped["done"]:
     swapped["done"]=True
     target.unlink()
     target.symlink_to(outside)
    return real_open(path,*args,**kwargs)
   with patch.object(safe_files.os,"open",side_effect=racing_open):
    with self.assertRaises(OSError):
     ByteBPETokenizer.load(target)
   self.assertTrue(swapped["done"])
   self.assertGreater(outside.stat().st_size,0)

if __name__=="__main__": unittest.main()
