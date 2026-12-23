"""Every Hugging Face model this worker loads, at one fixed commit.

Used by the image build (builder/download_models.sh) and at run time, so both read the same files. A model that is not
listed is refused. To move a model to a newer version, change its commit here and rebuild.

Not covered, because whisperx gives no way to choose a version: the torchaudio alignment models for en, fr, de, es and it
(download.pytorch.org) and the NLTK "punkt_tab" data.
"""
import os

import yaml
from huggingface_hub import _CACHED_NO_EXIST, hf_hub_download, try_to_load_from_cache
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

DIARIZATION = "pyannote/speaker-diarization-3.1"
PLDA = "pyannote/speaker-diarization-community-1"

PINS = {
    # speech to text (builder/download_models.sh)
    "Systran/faster-whisper-large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    # speaker recognition
    "speechbrain/spkrec-ecapa-voxceleb": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
    "pyannote/embedding": "4db4899737a38b2d618bbd74350915aa10293cb2",
    # diarization: 3.1 is a config that names segmentation-3.0 and wespeaker; pyannote.audio 4 also takes its PLDA from community-1
    "pyannote/speaker-diarization-3.1": "84fd25912480287da0247647c3d2b4853cb3ee5d",
    "pyannote/segmentation-3.0": "e66f3d3b9eb0873085418a7b813d3b369bf160bb",
    "pyannote/wespeaker-voxceleb-resnet34-LM": "837717ddb9ff5507820346191109dc79c958d614",
    "pyannote/speaker-diarization-community-1": "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
    # word alignment: whisperx's default for each language (whisperx.alignment.DEFAULT_ALIGN_MODELS_HF)
    "jonatasgrosman/wav2vec2-large-xlsr-53-japanese": "cf031e020336460d15a417eba710bbc5bb43be9a",
    "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn": "99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd",
    "jonatasgrosman/wav2vec2-large-xlsr-53-dutch": "46f221381d200f7bef268309b3f02023ccf11fcc",
    "Yehor/wav2vec2-xls-r-300m-uk-with-small-lm": "e3ced4def0d70be3aab0f2db598a59961fe9ab3b",
    "jonatasgrosman/wav2vec2-large-xlsr-53-portuguese": "634ac655299bcdc46c83bc01da9bab52d2987e4f",
    "jonatasgrosman/wav2vec2-large-xlsr-53-arabic": "af46c2d8531b8dcbb5e23b952f739b372c2e5d2d",
    "comodoro/wav2vec2-xls-r-300m-cs-250": "73e2b9004f35d3ca79316a624e7edc3cdaa45d40",
    "jonatasgrosman/wav2vec2-large-xlsr-53-russian": "2329100508896c6d9b157019803ab5601e6f3406",
    "jonatasgrosman/wav2vec2-large-xlsr-53-polish": "6b1cea36bd8bc5f65ec8081667cd9c0207d51970",
    "jonatasgrosman/wav2vec2-large-xlsr-53-hungarian": "2bd0786e71cad097c4e6ce9b3e45b40c74ad8f37",
    "jonatasgrosman/wav2vec2-large-xlsr-53-finnish": "a497f86c265cffe9f5d6f0162bc7862dc3e11c00",
    "jonatasgrosman/wav2vec2-large-xlsr-53-persian": "234714078a1398a9db88194c5a40fefe6f376dc1",
    "jonatasgrosman/wav2vec2-large-xlsr-53-greek": "489b34fb35fc5876af6193d419772cb9d6d1d531",
    "mpoyraz/wav2vec2-xls-r-300m-cv7-turkish": "708639f50559d7970f462e13ec64d3f059ca89f6",
    "saattrupdan/wav2vec2-xls-r-300m-ftspeech": "7a60985d596e7a9e26b01a0707fe59daac6ffe84",
    "imvladikon/wav2vec2-xls-r-300m-hebrew": "b2e683004903f1b11bee2c6092a7c323ed858d82",
    "nguyenvulebinh/wav2vec2-base-vi-vlsp2020": "50a30dadb3ec98a0d4cdb1eb1ea315aff538f7c2",
    "kresnik/wav2vec2-large-xlsr-korean": "629c9a3501c10ba128bf3fa1eebb12af3be03f61",
    "kingabzpro/wav2vec2-large-xls-r-300m-Urdu": "18a6595fc0cc4d9c63fc8d0407b5596f09c49edb",
    "anuragshas/wav2vec2-large-xlsr-53-telugu": "102b87629072c9e8562f43a1864fb3ede8df11fa",
    "theainerd/Wav2Vec2-large-xlsr-hindi": "3020b7d543a987afd986f1a5a241d47c588fe865",
    "softcatala/wav2vec2-large-xlsr-catala": "4e8ceed125344298e04a2a5d9ce1645f7fc3d4b9",
    "gvs/wav2vec2-large-xlsr-malayalam": "b073beb93616a83d26933e1aa98d9299a5f4af23",
    "NbAiLab/nb-wav2vec2-1b-bokmaal-v2": "58a6eb5d7927c378f5d2785bc865756c9ae273ae",
    "NbAiLab/nb-wav2vec2-1b-nynorsk": "37107327f6af742c008042d8cfdba4276de18f82",
    "comodoro/wav2vec2-xls-r-300m-sk-cv8": "caba6c9c8800778823ce75d96bed9ee2eb56ea3a",
    "anton-l/wav2vec2-large-xlsr-53-slovenian": "9801c0c603f87bd0f2ad0504ba16966f2984571e",
    "classla/wav2vec2-xls-r-parlaspeech-hr": "a6075e0c9e0c49a533dc61876b1eafc6bc78de92",
    "gigant/romanian-wav2vec2": "79cf603aac59501d02bfeb37f615efc3ac4ce1b3",
    "stefan-it/wav2vec2-large-xlsr-53-basque": "ac4e27d2d376a5ed919b381ec99d7a86b37c0a6b",
    "ifrz/wav2vec2-large-xlsr-galician": "70b3bfad73c9cec3b2c638c655bc6dc7ceef2c9e",
    "xsway/wav2vec2-large-xlsr-georgian": "b29b81945f5fa2e35fbb05da5256815d8cc71e20",
    "jimregan/wav2vec2-large-xlsr-latvian-cv": "ca99957784deb8ffadf4b782db3e96dde797d164",
    "Khalsuu/filipino-wav2vec2-l-xls-r-300m-official": "06e33a5630c543cffb68a011fef6eea64dcc09d8",
    "KBLab/wav2vec2-large-voxrex-swedish": "ca70e31c06a2617bf7fe3b4fb5d387d2b19b2983",
}


# The files each of these models is loaded from. All are needed.
FILES = {
    "speechbrain/spkrec-ecapa-voxceleb": ("hyperparams.yaml", "embedding_model.ckpt", "mean_var_norm_emb.ckpt", "classifier.ckpt", "label_encoder.txt"),
    "pyannote/embedding": ("pytorch_model.bin",),
    DIARIZATION: ("config.yaml",),
    "pyannote/segmentation-3.0": ("pytorch_model.bin",),
    "pyannote/wespeaker-voxceleb-resnet34-LM": ("pytorch_model.bin",),
    PLDA: ("plda/xvec_transform.npz", "plda/plda.npz"),
}
ALIGN_FILES = ("config.json", "preprocessor_config.json", "vocab.json")
ALIGN_OPTIONAL = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")  # not in every repo


def pinned(repo, token=None, files=None):
    """Local folder holding `files` (default: FILES[repo]) of `repo` at its pinned commit. A missing file is downloaded, or raises.
    File by file, not snapshot_download: that asks the hub first even when all is cached, with no timeout, and returns
    a half-downloaded folder as if it were complete. A cached file at a fixed commit needs no network."""
    if repo not in PINS:
        raise ValueError(f"{repo} has no pinned commit in model_pins.py")
    for name in files or FILES[repo]:
        path = hf_hub_download(repo, name, revision=PINS[repo], token=token or None)
    return path[:-len(name) - 1]


def has(repo, name):
    """Fetch a file that the repo may not have. False only if the hub said so (remembered in the cache); unreachable raises."""
    if try_to_load_from_cache(repo, name, revision=PINS[repo]) is _CACHED_NO_EXIST:
        return False
    try:
        hf_hub_download(repo, name, revision=PINS[repo])
        return True
    except LocalEntryNotFoundError:  # a subclass of the next one, but it means "could not ask"
        raise
    except EntryNotFoundError:
        return False


def align_model(language):
    """Pinned folder of whisperx's alignment model for `language`, or None to let whisperx decide
    (a torchaudio model, or a language it does not support)."""
    from whisperx.alignment import DEFAULT_ALIGN_MODELS_HF, DEFAULT_ALIGN_MODELS_TORCH
    if language in DEFAULT_ALIGN_MODELS_TORCH or language not in DEFAULT_ALIGN_MODELS_HF:
        return None
    repo = DEFAULT_ALIGN_MODELS_HF[language]
    path = pinned(repo, files=ALIGN_FILES)
    for name in ALIGN_OPTIONAL:
        has(repo, name)
    if not has(repo, "model.safetensors"):  # older repos only have the pickle file
        pinned(repo, files=("pytorch_model.bin",))
    return path


def diarization_config(token=None):
    """The diarization pipeline config with every model it names replaced by its pinned folder.
    Pinning the pipeline alone is not enough: the models it names would still come from their latest version."""
    with open(os.path.join(pinned(DIARIZATION, token), "config.yaml")) as f:
        config = yaml.safe_load(f)
    params = config["pipeline"]["params"]
    for part in ("segmentation", "embedding"):
        params[part] = pinned(params[part], token)
    params["plda"] = {"checkpoint": pinned(PLDA, token), "subfolder": "plda"}
    return config


def download_all(token=None):
    """Image build: fetch what the worker needs at start. Alignment models are fetched when a language is first used."""
    pinned("speechbrain/spkrec-ecapa-voxceleb")
    if token:
        pinned("pyannote/embedding", token)
        diarization_config(token)
    else:
        print("WARNING: HF_TOKEN not set, skipping pyannote models download")
