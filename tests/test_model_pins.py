"""python3 -m unittest discover tests   (no downloads; needs only pyyaml and huggingface_hub, the rest is faked)"""
import ast, os, re, sys, tempfile, types, unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import model_pins as mp
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

JA = "jonatasgrosman/wav2vec2-large-xlsr-53-japanese"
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


def function(file, name, **names):
    """One function of a worker file, run with fake globals: the file itself needs a GPU image to import."""
    with open(os.path.join(ROOT, "src", file)) as f:
        node = next(n for n in ast.parse(f.read()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], []), file, "exec"), names)
    return names[name]


class Pins(unittest.TestCase):
    def setUp(self):
        self.dir, self.calls = tempfile.TemporaryDirectory(), []
        self.addCleanup(self.dir.cleanup)
        self.files = {}

        self.offline = False

        def fake(repo, name, revision, token=None):
            self.calls.append((repo, revision, token))
            path = os.path.join(self.dir.name, repo, name)
            if self.offline:
                raise LocalEntryNotFoundError("offline")
            if name in self.files.get(repo, {}).get("absent", ()):
                raise EntryNotFoundError(name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(self.files.get(repo, {}).get(name, ""))
            return path
        align = types.ModuleType("whisperx.alignment")
        align.DEFAULT_ALIGN_MODELS_TORCH, align.DEFAULT_ALIGN_MODELS_HF = {"en": "X"}, {"ja": JA, "en": JA}
        for p in (mock.patch.object(mp, "hf_hub_download", fake), mock.patch.object(mp, "try_to_load_from_cache", lambda *a, **k: None),
                  mock.patch.dict(sys.modules, {"whisperx": types.ModuleType("whisperx"), "whisperx.alignment": align})):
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
                self.assertIsNone(re.search(r"snapshot_download|hf_hub_download|resolve/main|from_pretrained\(\s*[\"']|source=\s*[\"']", text), name)

    def test_file_lists(self):  # what the loaders read, written out: a file dropped from a list fails here
        self.assertEqual(mp.FILES, {
            "speechbrain/spkrec-ecapa-voxceleb": ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt", "label_encoder.txt"),
            "pyannote/embedding": ("pytorch_model.bin",),
            "pyannote/speaker-diarization-3.1": ("config.yaml",),
            "pyannote/segmentation-3.0": ("pytorch_model.bin",),
            "pyannote/wespeaker-voxceleb-resnet34-LM": ("pytorch_model.bin",),
            "pyannote/speaker-diarization-community-1": ("plda/xvec_transform.npz", "plda/plda.npz")})
        folder = mp.align_model("ja")
        self.assertEqual(set(os.listdir(folder)), {"config.json", "preprocessor_config.json", "vocab.json", "tokenizer_config.json",
                                                   "special_tokens_map.json", "added_tokens.json", "model.safetensors"})

    def test_folder_is_the_root_of_the_repo(self):
        for repo, names in mp.FILES.items():
            for name in names:
                self.assertTrue(os.path.isfile(os.path.join(mp.pinned(repo), name)), (repo, name))

    def test_alignment_folder_has_weights(self):
        for absent, weights in ((("model.safetensors", "added_tokens.json"), "pytorch_model.bin"), (("pytorch_model.bin",), "model.safetensors")):
            self.files[JA] = {"absent": absent}
            path = mp.align_model("ja")
            for name in (*mp.ALIGN_FILES, weights):
                self.assertTrue(os.path.isfile(os.path.join(path, name)), name)
            self.dir.cleanup()
        self.assertEqual({(r, v) for r, v, _ in self.calls}, {(JA, mp.PINS[JA])})

    def test_alignment_that_whisperx_decides(self):
        for language in ("en", "xx", None):
            self.assertIsNone(mp.align_model(language))
        self.assertEqual(self.calls, [])

    def test_unreachable_hub_is_an_error_not_an_absent_file(self):
        self.offline = True
        with self.assertRaises(LocalEntryNotFoundError):
            mp.has(JA, "added_tokens.json")

    def test_file_known_to_be_absent_is_not_asked_for_again(self):
        with mock.patch.object(mp, "try_to_load_from_cache", lambda *a, **k: mp._CACHED_NO_EXIST):
            self.assertFalse(mp.has(JA, "added_tokens.json"))
        self.assertEqual(self.calls, [])

    def test_every_whisperx_language_is_pinned(self):
        try:
            with mock.patch.dict(sys.modules):
                del sys.modules["whisperx"], sys.modules["whisperx.alignment"]
                from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF
        except ImportError:
            self.skipTest("whisperx not installed")
        self.assertEqual(set(DEFAULT_ALIGN_MODELS_HF.values()) - set(mp.PINS), set())

    # the worker passes the pinned folders on
    def worker(self, **more):
        return {"time": mock.MagicMock(), "gc": mock.MagicMock(), "torch": mock.MagicMock(), "device": "cpu", "model_pins": mp, **more}

    def test_predict_align(self):
        w = mock.MagicMock()
        w.load_align_model.return_value = (None, None)
        function("predict.py", "align", **self.worker(whisperx=w))(None, {"language": "ja", "segments": []}, False)
        self.assertEqual(w.load_align_model.call_args.kwargs["model_name"], os.path.join(self.dir.name, JA))

    def test_predict_diarize(self):
        self.files[mp.DIARIZATION] = {"config.yaml": CONFIG % "pyannote/wespeaker-voxceleb-resnet34-LM"}
        d = types.ModuleType("whisperx.diarize")
        d.DiarizationPipeline = mock.MagicMock()
        with mock.patch.dict(sys.modules, {"whisperx.diarize": d}):
            function("predict.py", "diarize", **self.worker(whisperx=mock.MagicMock()))(None, {}, False, "t", 1, 2)
        self.assertEqual(d.DiarizationPipeline.call_args.kwargs["model_name"], mp.diarization_config("t"))

    def test_ecapa(self):
        c = types.ModuleType("speechbrain.inference.classifiers")
        c.EncoderClassifier = mock.MagicMock()
        fakes = {"speechbrain": types.ModuleType("speechbrain"), "speechbrain.inference": types.ModuleType("speechbrain.inference"), c.__name__: c}
        with mock.patch.dict(sys.modules, fakes):
            function("speaker_processing.py", "_get_ecapa", pinned=mp.pinned, device="cpu", _ECAPA=None)()
        path = os.path.join(self.dir.name, "speechbrain/spkrec-ecapa-voxceleb")
        kw = c.EncoderClassifier.from_hparams.call_args.kwargs
        self.assertEqual((kw["source"], kw["overrides"]), (path, {"pretrained_path": path}))

    def test_speaker_embedding(self):
        path = os.path.join(self.dir.name, "pyannote/embedding")
        for file, name in (("speaker_processing.py", "_get_embed_model"), ("speaker_profiles.py", "_get_embed")):
            p, o = types.ModuleType("pyannote.audio"), types.SimpleNamespace(getenv=lambda *a: "t", environ={"HF_TOKEN": "t"})
            p.Model, p.Inference = mock.MagicMock(), mock.MagicMock()
            with mock.patch.dict(sys.modules, {"pyannote": types.ModuleType("pyannote"), "pyannote.audio": p}):
                function(file, name, pinned=mp.pinned, os=o, DEVICE="cpu", _DEVICE="cpu", _EMBED_MODEL=None, _EMBED=None)()
            self.assertEqual(p.Model.from_pretrained.call_args, mock.call(path), file)


if __name__ == "__main__":
    unittest.main()
