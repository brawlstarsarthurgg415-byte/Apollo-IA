import json
import shutil
import tempfile
import threading
import unittest
import urllib.request
import xml.etree.ElementTree as ET
from http.server import ThreadingHTTPServer
from pathlib import Path
from experimental.project_generator import generate_project, parse_brief
from experimental.studio_server import make_handler

class StudioGeneratorTests(unittest.TestCase):
    def test_prompt_changes_title_theme_and_difficulty(self):
        cfg=parse_brief("Título: Voo Cósmico\nTema espaço neon e dificuldade difícil.")
        self.assertEqual(cfg["title"],"Voo Cósmico")
        self.assertEqual(cfg["theme"]["name"],"Espaço neon")
        self.assertEqual(cfg["difficulty"],"desafiador")
        self.assertEqual(cfg["speed"],5.8)

    def test_pipeline_creates_playable_game_cover_archive_and_video(self):
        with tempfile.TemporaryDirectory() as temp:
            result=generate_project("Flappy Bird 3D jogável, tema oceano.",temp)
            project=Path(result["project_dir"])
            self.assertTrue((project/"index.html").is_file())
            source=(project/"game.js").read_text()
            self.assertIn("webgl",source.lower())
            self.assertIn("pointerdown",source)
            self.assertIn("keydown",source)
            ET.parse(project/"cover.svg")
            self.assertTrue((Path(temp)/result["files"]["archive"]).is_file())
            self.assertEqual(result["provenance"]["apollo_model"],"not_used_no_trained_checkpoint_required")
            if shutil.which("ffmpeg"):
                self.assertEqual(result["video_status"],"generated_with_local_ffmpeg")
                video=project/"ad.mp4"
                self.assertEqual(video.read_bytes()[4:8],b"ftyp")
                self.assertGreater(video.stat().st_size,1024)
            else:
                self.assertEqual(result["video_status"],"unavailable_missing_ffmpeg")

    def test_title_is_html_escaped_and_cannot_escape_output_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            result=generate_project("Título: <script>alert(1)</script>",temp)
            project=Path(result["project_dir"])
            source=(project/"index.html").read_text()
            self.assertNotIn("<script>alert(1)</script>",source)
            self.assertEqual(project.parent,Path(temp).resolve())

class StudioServerTests(unittest.TestCase):
    def test_local_http_flow_generates_and_serves_cover(self):
        with tempfile.TemporaryDirectory() as temp:
            server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(Path(temp)))
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            base=f"http://127.0.0.1:{server.server_port}"
            try:
                with urllib.request.urlopen(base+"/api/health") as response:health=json.loads(response.read())
                self.assertTrue(health["local_only"])
                self.assertFalse(health["external_inference_api"])
                request=urllib.request.Request(base+"/api/generate",data=json.dumps({"prompt":"Flappy 3D tema floresta"}).encode(),headers={"Content-Type":"application/json"},method="POST")
                with urllib.request.urlopen(request,timeout=60) as response:payload=json.loads(response.read())
                self.assertIn("game",payload["files"])
                self.assertIn("cover",payload["files"])
                self.assertEqual(payload["provenance"]["apollo_model"],"not_used_no_trained_checkpoint_required")
                with urllib.request.urlopen(base+payload["files"]["cover"]) as response:self.assertIn(b"<svg",response.read()[:200])
            finally:
                server.shutdown();server.server_close();thread.join(timeout=3)

if __name__=="__main__":unittest.main()
