"""python3 -m unittest discover tests   (no downloads; the whisperx check is skipped where whisperx is not installed)"""
import os, re, sys, tempfile, unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import model_pins as mp

CONFIG = """version: 3.1.0
pipeline:
  name: pyannote.audio.pipelines.SpeakerDiarization
  params:
    clustering: AgglomerativeClustering
    embedding: %s
    segmentation: pyannote/segmentation-3.0
params:
  segmentation: {min_duration_off: 0.0}
"""


class Pins(unittest.TestCase):
    def setUp(self):
        self.dir, self.calls = tempfile.TemporaryDirectory(), []
        self.addCleanup(self.dir.cleanup)
        self.files = {}

        def fake(repo_id, revision, token=None, allow_patterns=None):
            self.calls.append((repo_id, revision, token))
            path = os.path.join(self.dir.name, repo_id)
            os.makedirs(path, exist_ok=True)
            for name, text in self.files.get(repo_id, {}).items():
                with open(os.path.join(path, name), "w") as f:
                    f.write(text)
            return path
        p = mock.patch.object(mp, "snapshot_download", fake)
        p.start()
        self.addCleanup(p.stop)

    def test_every_pin_is_a_commit(self):
        for repo, rev in mp.PINS.items():
            self.assertRegex(rev, r"^[0-9a-f]{40}$", repo)

    def test_unpinned_model_is_refused(self):
        with self.assertRaises(ValueError):
            mp.pinned("someone/else")
        self.assertEqual(self.calls, [])

    def test_diarization_loads_only_pinned_folders(self):
        self.files[mp.DIARIZATION] = {"config.yaml": CONFIG % "pyannote/wespeaker-voxceleb-resnet34-LM"}
        params = mp.diarization_config("t")["pipeline"]["params"]
        for path in (params["segmentation"], params["embedding"], params["plda"]["checkpoint"]):
            self.assertTrue(os.path.isdir(path), path)
        self.assertEqual({(r, v) for r, v, _ in self.calls}, {(r, mp.PINS[r]) for r in (
            mp.DIARIZATION, mp.PLDA, "pyannote/segmentation-3.0", "pyannote/wespeaker-voxceleb-resnet34-LM")})
        self.assertEqual({t for _, _, t in self.calls}, {"t"})

    def test_diarization_config_naming_an_unknown_model_is_refused(self):
        self.files[mp.DIARIZATION] = {"config.yaml": CONFIG % "someone/else"}
        with self.assertRaises(ValueError):
            mp.diarization_config("t")

    def test_no_model_is_loaded_by_name_outside_the_pins(self):
        for folder in ("src", "builder"):
            for name in os.listdir(os.path.join(ROOT, folder)):
                if name == "model_pins.py" or not name.endswith((".py", ".sh")):
                    continue
                with open(os.path.join(ROOT, folder, name)) as f:
                    text = f.read()
                self.assertIsNone(re.search(r"snapshot_download|resolve/main|from_pretrained\(\s*[\"']|source=\s*[\"']", text), name)

    def test_alignment_models(self):
        try:
            from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF
        except ImportError:
            self.skipTest("whisperx not installed")
        self.assertEqual(set(DEFAULT_ALIGN_MODELS_HF.values()) - set(mp.PINS), set())
        self.assertIsNone(mp.align_model("en"))
        self.assertIsNone(mp.align_model("xx"))
        self.assertTrue(os.path.isdir(mp.align_model("ja")))


if __name__ == "__main__":
    unittest.main()
