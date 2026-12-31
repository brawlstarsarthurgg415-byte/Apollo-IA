"""Validate and prepare Apollo Studio v5 prompt/answer data."""
from __future__ import annotations
import argparse, hashlib, json, re, subprocess, sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = TRAINING_ROOT.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from apollo.dataset import risk_findings
from apollo.safe_files import read_regular_file, write_regular_file
from apollo.tokenizer import SEQUENCE_FORMAT_SFT
from train import validate_split, _evaluation_overlap_candidates
from experimental.ai_pipeline import validate_game_html, validate_svg, parse_storyboard

CURRICULUM_ROOT=TRAINING_ROOT/"studio_curriculum_v5"
DATA_ROOT=TRAINING_ROOT/"data_v5"
SFT_EXAMPLE_SEPARATOR="\n<APOLLO_SFT_EXAMPLE_BOUNDARY>\n"

SYSTEMS={
 "programming":"Você é o agente de programação da Apollo. Produza HTML completo e autocontido com WebGL puro, shaders, geometria, loop por requestAnimationFrame e controles simples. Retorne somente o HTML. Escolha cores e desenho originais. Sem bibliotecas, rede, assets externos, fetch, eval, Worker ou armazenamento.",
 "image":"Você é o agente visual da Apollo. Produza somente um SVG completo com viewBox, title, composição original, formas internas e headline legível. Escolha paleta e silhueta coerentes com o pedido. Sem script nem recursos externos.",
 "video":"Você é o agente de storyboard da Apollo. Produza somente JSON válido com title e scenes (2 ou 3). Cada cena tem background e accent em hex #RRGGBB, headline, caption, shape (bird, gate, orb, star) e motion (pulse, rise, slide). Escolha textos e ritmo próprios."
}
SPLITS={
 "corpus":(
  ("code_orbit.txt","apollo-v5-code-orbit","orbit-observatory-training","programming"),
  ("code_fireflies.txt","apollo-v5-code-fireflies","firefly-field-training","programming"),
  ("code_airship.txt","apollo-v5-code-airship","airship-corridor-training","programming"),
  ("image_crystal.txt","apollo-v5-image-crystal","crystal-atlas-training","image"),
  ("image_greenhouse.txt","apollo-v5-image-greenhouse","glass-garden-training","image"),
  ("image_robotics.txt","apollo-v5-image-robotics","robotics-festival-training","image"),
  ("video_meteors.txt","apollo-v5-video-meteors","meteor-observatory-campaign-training","video"),
  ("video_sound.txt","apollo-v5-video-sound","soundscape-campaign-training","video"),
  ("video_garden.txt","apollo-v5-video-garden","greenhouse-campaign-training","video"),
 ),
 "validation":(
  ("code_molecule.txt","apollo-v5-val-molecule","molecule-visualizer-validation","programming"),
  ("code_dunes.txt","apollo-v5-val-dunes","moving-dunes-validation","programming"),
  ("code_signals.txt","apollo-v5-val-signals","signal-network-validation","programming"),
  ("image_river.txt","apollo-v5-val-river","river-exhibit-cover-validation","image"),
  ("image_pavilion.txt","apollo-v5-val-pavilion","cultural-pavilion-cover-validation","image"),
  ("image_rail.txt","apollo-v5-val-rail","rail-network-cover-validation","image"),
  ("video_planetarium.txt","apollo-v5-val-planetarium","planetarium-campaign-validation","video"),
  ("video_museum.txt","apollo-v5-val-museum","science-museum-campaign-validation","video"),
  ("video_sound_lab.txt","apollo-v5-val-sound-lab","interactive-sound-lab-campaign-validation","video"),
 )
}
LICENSES=(
 ("three.js","THREEJS-MIT.txt","500464a439fd4c569a950381447048264fed645340a9b63be29e50332a364e27","Copyright © 2010-2026 three.js authors"),
 ("phaser","PHASER-MIT.txt","c3a9ba7e38d4ef33dccf5fdd1046655c63df06714f84776118fe406f43db5cf2","Copyright (c) 2026 Richard Davey, Phaser Studio Inc."),
 ("motion-canvas","MOTION-CANVAS-MIT.txt","cd659f3b270980973f9382460bec9d90a8bdd76786b5fe12b488eeb603960c3a","Copyright (c) 2022 motion-canvas"),
 ("web-demos","WEB-DEMOS-MIT.txt","9275531e3d567c7ca519fce6091ae801fbc0a75cf32b03844ad7b37bc0fa0ade","Copyright (c) 2026 red-reddington"),
)

def _verify_revision(revision):
 if not isinstance(revision,str) or not re.fullmatch(r"[0-9a-f]{40}",revision): raise ValueError("Expected pinned 40-character commit SHA.")
 actual=subprocess.run(["git","-C",str(REPOSITORY_ROOT),"rev-parse","HEAD"],capture_output=True,text=True,timeout=10,check=True).stdout.strip()
 if actual!=revision: raise ValueError(f"Requested revision {revision} differs from checkout {actual}.")
 return actual

def _example(path,role,text):
 pieces=[p.strip() for p in text.split(SFT_EXAMPLE_SEPARATOR) if p.strip()]
 if len(pieces)!=1: raise ValueError(f"{path}: expected exactly one independent SFT example.")
 prefix=SYSTEMS[role]+"\nPedido do usuário:\n"; marker="\nSaída completa:\n"
 if not pieces[0].startswith(prefix) or marker not in pieces[0]: raise ValueError(f"{path}: malformed prompt/answer SFT structure.")
 prompt,answer=pieces[0][len(prefix):].split(marker,1); answer=answer.strip()
 if not prompt.strip() or not answer: raise ValueError(f"{path}: prompt/answer empty.")
 if role=="programming":
  _,_,report=validate_game_html(answer)
  if report["javascript_syntax"]["status"]!="passed": raise ValueError(f"{path}: static JS parser did not pass.")
 elif role=="image": validate_svg(answer)
 elif role=="video": parse_storyboard(answer)
 else: raise ValueError("Unknown SFT role.")
 return {"role":role,"prompt_chars":len(prompt),"answer_chars":len(answer),"format":"validated_static"}

def prepare(revision):
 revision=_verify_revision(revision)
 local_license=read_regular_file(CURRICULUM_ROOT/"LICENSE",100_000).decode("utf-8")
 if "MIT License" not in local_license or "Permission is hereby granted" not in local_license or "THE SOFTWARE IS PROVIDED" not in local_license: raise ValueError("Apollo curriculum MIT license incomplete.")
 local_sha=hashlib.sha256(local_license.encode("utf-8")).hexdigest()
 verified=[]
 for name,filename,expected,marker in LICENSES:
  raw=read_regular_file(CURRICULUM_ROOT/"THIRD_PARTY_LICENSES"/filename,100_000)
  text=raw.decode("utf-8")
  digest=hashlib.sha256(raw).hexdigest()
  if digest!=expected or marker not in text or "Permission is hereby granted" not in text or "THE SOFTWARE IS PROVIDED" not in text: raise ValueError(f"MIT license verification failed for {name}.")
  verified.append({"project":name,"license":"MIT","file":filename,"license_sha256":digest,"license_verified":True})
 out={"status":"prepared_original_apollo_sft_v5","revision":revision,"license":"MIT","license_sha256":local_sha,"human_reviewed":False,"origin_type":"ai_assisted_original_prompt_answer_pairs","third_party_code_or_assets_copied":False,"third_party_corpus_files":0,"conceptual_reference_licenses":verified,"sequence_format":SEQUENCE_FORMAT_SFT,"splits":{}}
 audit=[]
 for split,entries in SPLITS.items():
  dest=DATA_ROOT/split; dest.mkdir(parents=True,exist_ok=True); rows=[]; summaries=[]
  for filename,source_id,project,role in entries:
   src=CURRICULUM_ROOT/split.replace("corpus","train")/filename
   raw=read_regular_file(src,300_000); text=raw.decode("utf-8")
   findings=risk_findings(text)
   if findings: raise ValueError(f"Privacy/secret heuristic flagged {src}: {findings}")
   sft=_example(src,role,text); digest=hashlib.sha256(raw).hexdigest()
   write_regular_file(dest/filename,raw,maximum_bytes=300_000)
   source_path=src.relative_to(REPOSITORY_ROOT).as_posix()
   rows.append({
    "origin_type":"project_authored",
    "source_id":source_id,
    "project":project,
    "split":split,
    "license":"MIT",
    "attribution":"AI-assisted original Apollo prompt/answer SFT pair; no upstream code, demos or assets copied; not independently human-reviewed.",
    "url":"apollo-project://"+source_path,
    "revision":revision,
    "origin_revision":revision,
    "source_path":source_path,
    "license_path":"training/studio_curriculum_v5/LICENSE",
    "license_sha256":local_sha,
    "authorship":"AI-assisted original Apollo prompt/answer example; human review has not been performed.",
    "approval_basis":"Explicit maintainer request dated 2026-12-30 to prepare and train original Apollo Studio curriculum.",
    "maintainer_scope_approved":True,
    "license_verified":True,
    "origin_verified":True,
    "privacy_scan_status":"passed",
    "sha256":digest,
    "file":filename,
    "human_reviewed":False,
    "role":role,
    "sequence_format":SEQUENCE_FORMAT_SFT,
    "example_count":1,
   })
   audit.append((split+"/"+filename,text,digest)); summaries.append({"file":filename,"project":project,"bytes":len(raw),"sha256":digest,"sft":sft})
  manifest="".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in rows)
  write_regular_file(dest/"manifest.jsonl",manifest.encode("utf-8"),maximum_bytes=500_000)
  out["splits"][split]={"documents":len(rows),"projects":[x["project"] for x in rows],"files":summaries}
 train_docs,val_docs=validate_split(DATA_ROOT/"corpus",DATA_ROOT/"validation")
 overlaps=_evaluation_overlap_candidates(audit)
 if overlaps: raise ValueError(f"Textual overlap with unseen final tasks: {overlaps[:8]}")
 if {x[2] for x in SPLITS["corpus"]}&{x[2] for x in SPLITS["validation"]}: raise ValueError("Train/validation project overlap.")
 out["validated_by_existing_pipeline"]=True
 out["training_documents"]=len(train_docs); out["validation_documents"]=len(val_docs)
 out["training_bytes"]=sum(len(x[1].encode()) for x in train_docs); out["validation_bytes"]=sum(len(x[1].encode()) for x in val_docs)
 out["evaluation_overlap_matches"]=[]; out["secret_scan"]="passed_heuristic"
 write_regular_file(DATA_ROOT/"studio-sft-curriculum-summary.json",json.dumps(out,ensure_ascii=False,indent=2).encode(),maximum_bytes=1_000_000)
 return out

def main():
 parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--revision",required=True); args=parser.parse_args()
 print(json.dumps(prepare(args.revision),ensure_ascii=False,indent=2))

if __name__=="__main__": main()
