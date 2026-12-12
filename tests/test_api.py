import base64
import importlib
import io
import json
import math
import struct
import sys
import threading
import time
import types
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_app(monkeypatch):
    monkeypatch.setenv("VIENEU_PRELOAD", "false")
    monkeypatch.setenv("TTS_API_KEY", "")
    module = importlib.import_module("app")
    module.custom_voices.clear()
    module.server_phoneme_dict.clear()
    module.engine = module.FakeEngine(sample_rate=module.SAMPLE_RATE)
    return module


def test_health_reports_default_voice_and_voices(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["sample_rate"] == 48000
    assert body["native_sample_rate"] == 48000
    assert body["mode"] == "v3turbo"
    assert body["backend"] == "auto"
    assert body["precision"] == "fp32"
    assert body["max_batch_size"] == 32
    assert body["max_streams"] == 16
    assert body["default_voice"] == "Thục Đoan (Nữ - Miền Nam)"
    assert body["loaded"] is True
    assert "Thục Đoan" in body["voices"]


def test_openai_speech_returns_wav_for_default_voice(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "vieneu-v2-turbo",
            "input": "Xin chào, tôi là Xiaozhi.",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")
    assert response.content[8:12] == b"WAVE"


def test_index_stream_tts_returns_raw_pcm_by_default(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.post("/tts", json={"text": "Xin chào", "character": "Thục Đoan"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert len(response.content) > 0
    assert not response.content.startswith(b"RIFF")
    assert len(response.content) % 2 == 0


def test_benchmark_returns_latency_and_resource_metrics(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "BENCHMARK_DIR", tmp_path)
    monkeypatch.setattr(module, "BENCHMARK_LATEST_PATH", tmp_path / "latest.json")
    client = TestClient(module.app)

    response = client.post("/benchmark", json={"text": "Xin chào benchmark"})

    assert response.status_code == 200
    body = response.json()
    assert body["cases"][0]["total_latency_ms"] >= 0
    assert body["cases"][0]["synthesis_ms"] >= 0
    assert body["cases"][0]["chars_per_sec"] > 0
    assert math.isfinite(body["cases"][0]["realtime_factor"])
    assert body["resources"]["ram_mb_peak"] >= body["resources"]["ram_mb_start"]
    assert (tmp_path / "latest.json").exists()


def test_benchmark_still_returns_when_latest_file_is_not_writable(monkeypatch, tmp_path):
    module = load_app(monkeypatch)

    class DenyingPath:
        def write_text(self, *_args, **_kwargs):
            raise PermissionError("permission denied")

    monkeypatch.setattr(module, "BENCHMARK_DIR", tmp_path)
    monkeypatch.setattr(module, "BENCHMARK_LATEST_PATH", DenyingPath())
    client = TestClient(module.app)

    response = client.post("/benchmark", json={"text": "Xin chào benchmark"})

    assert response.status_code == 200
    body = response.json()
    assert body["cases"][0]["total_latency_ms"] >= 0
    assert "permission denied" in body["benchmark_write_error"]


def test_invalid_voice_is_rejected(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.post("/tts", json={"text": "Xin chào", "character": "khong-co"})

    assert response.status_code == 400
    assert "voice" in response.json()["detail"].lower()


def test_real_engine_uses_vieneu_turbo_constructor(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    captured = {}

    class FakeVieneuClient:
        pass

    def fake_vieneu(**kwargs):
        captured.update(kwargs)
        return FakeVieneuClient()

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=fake_vieneu))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))

    engine = module.VieNeuEngine()

    assert isinstance(engine.tts, FakeVieneuClient)
    assert captured["mode"] == "v3turbo"
    assert captured["backbone_repo"] == "pnnbao-ump/VieNeu-TTS-v3-Turbo"
    assert captured["device"] == "cpu"


def test_real_engine_resolves_requested_voice_to_sdk_preset(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    preset_voice = {"codes": [0.1] * 128, "text": ""}
    captured = {}

    class FakeVieneuClient:
        def list_preset_voices(self):
            return [
                ("Bích Ngọc (Nữ - Miền Bắc)", "Bích Ngọc (Nữ - Miền Bắc)"),
                ("Thục Đoan (Nữ - Miền Nam)", "Thục Đoan (Nữ - Miền Nam)"),
            ]

        def get_preset_voice(self, voice_name=None):
            captured["preset_name"] = voice_name
            return preset_voice

        def infer(self, **kwargs):
            captured["infer_voice"] = kwargs["voice"]
            return module.pcm_to_wav(b"\0\0" * 100)

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))

    engine = module.VieNeuEngine()
    engine.synthesize_pcm(
        "Xin chào",
        {
            "id": "thuc_doan",
            "name": "Thục Đoan",
            "label": "Thục Đoan (Nữ - Miền Nam)",
            "aliases": ["Thuc Doan"],
        },
        1.0,
    )

    assert captured["preset_name"] == "Thục Đoan (Nữ - Miền Nam)"
    assert captured["infer_voice"] is preset_voice


def test_default_model_dir_is_project_local(monkeypatch):
    monkeypatch.delenv("VIENEU_MODEL_DIR", raising=False)
    module = importlib.reload(importlib.import_module("app"))

    assert Path(module.MODEL_DIR) == module.DEFAULT_MODEL_DIR
    assert Path(module.MODEL_DIR).is_absolute()
    assert Path(module.MODEL_DIR).name == "models"
    assert Path(module.MODEL_DIR) != Path("/models")


def test_synthesis_requests_are_serialized(monkeypatch):
    module = load_app(monkeypatch)

    class ConcurrentDetectingEngine(module.FakeEngine):
        def __init__(self):
            super().__init__(sample_rate=module.SAMPLE_RATE)
            self.active = 0
            self.max_active = 0
            self.lock = threading.Lock()

        def synthesize_pcm(self, text, voice, speed):
            with self.lock:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            time.sleep(0.05)
            try:
                return super().synthesize_pcm(text, voice, speed)
            finally:
                with self.lock:
                    self.active -= 1

    detecting_engine = ConcurrentDetectingEngine()
    module.engine = detecting_engine
    client = TestClient(module.app, raise_server_exceptions=False)

    def request_tts():
        return client.post("/tts", json={"text": "Xin chào", "character": "Thục Đoan"})

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(lambda _: request_tts(), range(2)))

    assert [response.status_code for response in responses] == [200, 200]
    assert detecting_engine.max_active == 1

def test_openai_speech_supports_ref_audio_clone(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    ref_wav = tmp_path / "ref.wav"
    ref_wav.write_bytes(module.pcm_to_wav(b"\x00" * 480))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "vieneu-v3-turbo",
            "input": "Thử nghiệm clone với file mẫu",
            "ref_audio": str(ref_wav),
            "response_format": "wav",
        },
    )
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content.startswith(b"RIFF")


def test_models_endpoint_reports_capabilities_and_emotion_tags(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.get("/v1/models")

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    model = body["data"][0]
    assert model["sample_rate"] == 48000
    assert 48000 in model["sample_rates"]
    assert 24000 in model["sample_rates"]
    assert "sse" in model["stream_formats"]
    tags = {entry["tag"] for entry in model["emotion_tags"]}
    assert tags == {"[cười]", "[thở dài]", "[hắng giọng]"}
    assert model["capabilities"]["streaming"] is True
    assert model["capabilities"]["batching"] is True
    assert model["capabilities"]["phoneme_dict"] is True


def test_openai_speech_streaming_wav_and_pcm(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    wav_resp = client.post(
        "/v1/audio/speech",
        json={
            "input": "Thử nghiệm streaming âm thanh WAV thời gian thực.",
            "response_format": "wav",
            "stream": True,
            "stream_format": "audio",
        },
    )
    assert wav_resp.status_code == 200
    assert wav_resp.headers["content-type"].startswith("audio/wav")
    assert wav_resp.headers["x-sample-rate"] == "48000"
    assert wav_resp.content.startswith(b"RIFF")
    assert struct.unpack_from("<I", wav_resp.content, 4)[0] == 0xFFFFFFFF
    assert len(wav_resp.content) > 44

    pcm_resp = client.post(
        "/v1/audio/speech",
        json={
            "input": "Thử nghiệm streaming PCM.",
            "response_format": "pcm",
            "stream": True,
            "sample_rate": 24000,
        },
    )
    assert pcm_resp.status_code == 200
    assert pcm_resp.headers["content-type"].startswith("audio/pcm")
    assert pcm_resp.headers["x-sample-rate"] == "24000"
    assert len(pcm_resp.content) > 0
    assert len(pcm_resp.content) % 2 == 0


def test_openai_speech_streaming_sse(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "Phát streaming qua SSE.",
            "response_format": "pcm",
            "stream": True,
            "stream_format": "sse",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    deltas = [ev for ev in events if ev["type"] == "speech.audio.delta"]
    done = [ev for ev in events if ev["type"] == "speech.audio.done"]
    assert len(deltas) >= 2
    assert len(done) == 1
    assert done[0]["usage"]["sample_rate"] == 48000
    assert done[0]["usage"]["output_samples"] > 0


def test_tts_streaming_pcm_and_ref_audio(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")

    response = client.post(
        "/tts",
        json={
            "text": "Xin chào từ endpoint tts streaming",
            "ref_audio_base64": ref_b64,
            "format": "pcm",
            "stream": True,
            "sample_rate": 24000,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/pcm")
    assert response.headers["x-sample-rate"] == "24000"
    assert len(response.content) > 0
    assert len(response.content) % 2 == 0


def test_openai_speech_forwards_advanced_params_phoneme_dict_and_sample_rate(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    captured = {}

    class FakeVieneuClient:
        sample_rate = 48000

        def list_preset_voices(self):
            return [("Thục Đoan (Nữ - Miền Nam)", "Thục Đoan")]

        def get_preset_voice(self, voice_name=None):
            return {"name": voice_name}

        def infer(
            self,
            text,
            voice=None,
            denoise=True,
            use_ref_codes=True,
            temperature=0.8,
            top_k=25,
            top_p=0.95,
            repetition_penalty=1.2,
            repetition_window=50,
            max_chars=256,
            apply_watermark=True,
            phoneme_dict=None,
        ):
            captured.update(
                {
                    "text": text,
                    "voice": voice,
                    "denoise": denoise,
                    "use_ref_codes": use_ref_codes,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "repetition_window": repetition_window,
                    "max_chars": max_chars,
                    "apply_watermark": apply_watermark,
                    "phoneme_dict": phoneme_dict,
                }
            )
            return module.np.zeros(4800, dtype=module.np.float32)

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    module.engine = module.VieNeuEngine()
    client = TestClient(module.app)

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào [cười].\n\nHôm nay trời đẹp.",
            "voice": "Thục Đoan",
            "speed": 1.25,
            "sample_rate": 24000,
            "temperature": 0.9,
            "top_k": 30,
            "top_p": 0.92,
            "repetition_penalty": 1.15,
            "repetition_window": 40,
            "max_chars": 200,
            "denoise": False,
            "use_ref_codes": False,
            "apply_watermark": False,
            "phoneme_dict": {"chánh": "tʃˈeɜɲ"},
        },
    )

    assert response.status_code == 200
    assert response.headers["x-sample-rate"] == "24000"
    assert response.headers["x-vieneu-ignored"] == "speed"
    assert captured["text"] == "Xin chào [cười].\n\nHôm nay trời đẹp."
    assert captured["temperature"] == 0.9
    assert captured["top_k"] == 30
    assert captured["top_p"] == 0.92
    assert captured["repetition_penalty"] == 1.15
    assert captured["repetition_window"] == 40
    assert captured["max_chars"] == 200
    assert captured["denoise"] is False
    assert captured["use_ref_codes"] is False
    assert captured["apply_watermark"] is False
    assert captured["phoneme_dict"] == {"chánh": "tʃˈeɜɲ"}

    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.getnchannels() == 1
        assert wav.getnframes() == 2400


def test_validate_text_preserves_paragraph_newlines(monkeypatch):
    module = load_app(monkeypatch)
    cleaned = module.validate_text("  Xin   chào [cười]  \r\n\r\n\r\n  Đoạn   hai.  ")
    assert cleaned == "Xin chào [cười]\n\nĐoạn hai."


def test_batch_speech_endpoint_uses_infer_batch(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    captured = {}

    class FakeVieneuClient:
        sample_rate = 48000

        def list_preset_voices(self):
            return [("Thục Đoan (Nữ - Miền Nam)", "Thục Đoan")]

        def get_preset_voice(self, voice_name=None):
            return {"name": voice_name}

        def infer_batch(self, texts, voice=None, batch_size=None, **_kwargs):
            captured["texts"] = texts
            captured["batch_size"] = batch_size
            return [module.np.zeros(2400, dtype=module.np.float32) for _ in texts]

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    module.engine = module.VieNeuEngine()
    client = TestClient(module.app)

    response = client.post(
        "/v1/audio/speech/batch",
        json={
            "inputs": ["Câu một", "Câu hai"],
            "voice": "Thục Đoan",
            "batch_size": 8,
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert captured["texts"] == ["Câu một", "Câu hai"]
    assert captured["batch_size"] == 8
    assert body["count"] == 2
    assert body["sample_rate"] == 48000
    for item in body["items"]:
        raw = base64.b64decode(item["audio_base64"])
        assert raw.startswith(b"RIFF")


def test_conversation_endpoint_stitches_multi_speaker_turns(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    response = client.post(
        "/v1/audio/conversation",
        json={
            "turns": [
                {"voice": "Thục Đoan", "text": "Xin chào bạn! [cười]"},
                {"voice": "Minh Đức", "text": "Chào bạn, hôm nay thế nào?", "pause_ms": 200},
                {"voice": "Thục Đoan", "text": "Mình rất khỏe."},
            ],
            "default_pause_ms": 300,
            "response_format": "wav",
            "sample_rate": 48000,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-turn-count"] == "3"
    assert response.headers["x-sample-rate"] == "48000"
    with wave.open(io.BytesIO(response.content), "rb") as wav:
        assert wav.getframerate() == 48000
        # 3 turns (each >= 0.25s = 12000 frames) + 300ms + 200ms pauses = >= 60000 frames
        assert wav.getnframes() >= 55000


def test_voice_enrollment_lifecycle_and_preset_protection(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")

    # Reject built-in preset name
    conflict = client.post(
        "/v1/voices",
        json={"name": "Thục Đoan", "ref_audio_base64": ref_b64},
    )
    assert conflict.status_code == 409

    # Enroll custom voice
    created = client.post(
        "/v1/voices",
        json={
            "name": "GiongTest",
            "description": "Giong doc thu nghiem",
            "ref_audio_base64": ref_b64,
            "denoise": True,
        },
    )
    assert created.status_code == 201
    assert created.json()["source"] == "custom"

    # Appears in GET /v1/voices and works for synthesis
    listed = client.get("/v1/voices").json()["data"]
    assert any(v["name"] == "GiongTest" and v["source"] == "custom" for v in listed)

    synth = client.post("/v1/audio/speech", json={"input": "Thử giọng mới", "voice": "GiongTest"})
    assert synth.status_code == 200

    # Built-in preset cannot be deleted
    del_preset = client.delete("/v1/voices/Thục Đoan")
    assert del_preset.status_code == 400

    # Custom voice can be deleted
    deleted = client.delete("/v1/voices/GiongTest")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert not any(v["name"] == "GiongTest" for v in client.get("/v1/voices").json()["data"])


def test_denoise_endpoint_returns_wav(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    raw_wav = module.pcm_to_wav(b"\x10\x00" * 1000, 48000)
    ref_b64 = base64.b64encode(raw_wav).decode("ascii")

    response = client.post("/v1/audio/denoise", json={"ref_audio_base64": ref_b64})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.headers["x-sample-rate"] == "44100"
    assert response.content.startswith(b"RIFF")


def test_phoneme_dict_endpoints_and_merge(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    captured = {}

    class FakeVieneuClient:
        sample_rate = 48000

        def list_preset_voices(self):
            return [("Thục Đoan (Nữ - Miền Nam)", "Thục Đoan")]

        def get_preset_voice(self, voice_name=None):
            return {"name": voice_name}

        def infer(self, text, voice=None, phoneme_dict=None, **_kwargs):
            captured["phoneme_dict"] = phoneme_dict
            return module.np.zeros(2400, dtype=module.np.float32)

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    module.engine = module.VieNeuEngine()
    client = TestClient(module.app)

    put_resp = client.put(
        "/v1/phoneme-dict",
        json={"entries": {"VieNeu": "viˈiːnuː", "chánh": "server_ipa"}},
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["count"] == 2

    get_resp = client.get("/v1/phoneme-dict")
    assert get_resp.status_code == 200
    assert get_resp.json()["entries"]["VieNeu"] == "viˈiːnuː"

    speech_resp = client.post(
        "/v1/audio/speech",
        json={
            "input": "Xin chào VieNeu",
            "voice": "Thục Đoan",
            "phoneme_dict": {"chánh": "request_ipa"},
        },
    )
    assert speech_resp.status_code == 200
    assert captured["phoneme_dict"] == {"VieNeu": "viˈiːnuː", "chánh": "request_ipa"}


def test_real_engine_constructor_forwards_env_options(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    captured = {}

    class FakeVieneuClient:
        sample_rate = 48000

    def fake_vieneu(**kwargs):
        captured.update(kwargs)
        return FakeVieneuClient()

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=fake_vieneu))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(module, "BACKEND", "onnx")
    monkeypatch.setattr(module, "PRECISION", "int8")
    monkeypatch.setattr(module, "MAX_BATCH_SIZE", 16)
    monkeypatch.setattr(module, "MAX_STREAMS", 8)
    monkeypatch.setattr(module, "BABBLE_RETRIES", 3)

    engine = module.VieNeuEngine()

    assert engine.native_sample_rate == 48000
    assert captured["backend"] == "onnx"
    assert captured["precision"] == "int8"
    assert captured["max_batch_size"] == 16
    assert captured["max_streams"] == 8
    assert captured["babble_retries"] == 3


def test_webui_root_and_static_assets_served(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "text/html" in root_resp.headers["content-type"]
    assert "VieNeu TTS Studio" in root_resp.text
    assert "/static/app.js" in root_resp.text

    for asset in (
        "/static/styles.css",
        "/static/api.js",
        "/static/audio.js",
        "/static/state.js",
        "/static/app.js",
        "/static/ui/speech.js",
        "/static/ui/conversation.js",
        "/static/ui/batch.js",
        "/static/ui/voices.js",
        "/static/ui/system.js",
    ):
        asset_resp = client.get(asset)
        assert asset_resp.status_code == 200
        assert len(asset_resp.content) > 0


def test_audio_to_pcm_normalizes_int16_numpy_arrays(monkeypatch, tmp_path):
    module = load_app(monkeypatch)

    class FakeVieneuClient:
        sample_rate = 48000

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    engine = module.VieNeuEngine()

    pcm = engine._audio_to_pcm(module.np.array([16384, -16384], dtype=module.np.int16), 48000)
    samples = module.np.frombuffer(pcm, dtype="<i2")
    assert 16000 <= samples[0] <= 16500
    assert -16500 <= samples[1] <= -16000


def test_voice_description_allows_punctuation_and_middle_dot(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")

    resp = client.post(
        "/v1/voices",
        json={
            "name": "GiongMienNam",
            "description": "Nam · Miền Nam · Tự nhiên",
            "ref_audio_base64": ref_b64,
            "persist": False,
        },
    )
    assert resp.status_code == 201
    assert resp.json()["description"] == "Nam · Miền Nam · Tự nhiên"


def test_multipart_missing_returns_501_not_500(monkeypatch):
    module = load_app(monkeypatch)

    async def fake_form(self):
        raise AssertionError('The `python-multipart` library must be installed to use "form".')

    monkeypatch.setattr(module.Request, "form", fake_form)
    client = TestClient(module.app)

    resp = client.post(
        "/v1/voices",
        headers={"content-type": "multipart/form-data; boundary=test"},
        content=b"--test--\r\n",
    )
    assert resp.status_code == 501


def test_custom_voices_persist_and_reload_metadata(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    meta_target = tmp_path / "custom_voices.json"
    monkeypatch.setattr(module, "CUSTOM_VOICES_PATH", str(meta_target))
    client = TestClient(module.app)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")

    resp = client.post(
        "/v1/voices",
        json={
            "name": "GiongLuuLai",
            "description": "Kể chuyện",
            "ref_audio_base64": ref_b64,
            "persist": True,
        },
    )
    assert resp.status_code == 201
    assert meta_target.with_suffix(".meta.json").is_file()

    reloaded = module._load_initial_custom_voices()
    assert "GiongLuuLai" in reloaded
    assert reloaded["GiongLuuLai"]["description"] == "Kể chuyện"


def test_ref_audio_allowlist_blocks_outside_path(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_wav = tmp_path / "outside.wav"
    outside_wav.write_bytes(module.pcm_to_wav(b"\x00\x00" * 480, 48000))
    monkeypatch.setattr(module, "ALLOWED_REF_DIR", str(allowed_dir))
    client = TestClient(module.app)

    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Thử allowlist", "ref_audio": str(outside_wav)},
    )
    assert resp.status_code == 403


def test_float32_to_pcm16_large_array_matches_reference(monkeypatch):
    module = load_app(monkeypatch)
    rng = module.np.linspace(-1.2, 1.2, 150000, dtype=module.np.float32)
    expected = (module.np.clip(rng, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    actual = module.float32_to_pcm16(rng)
    assert actual == expected


def test_pcm_to_wav_header_and_data_accuracy(monkeypatch):
    module = load_app(monkeypatch)
    pcm = b"\x01\x02\x03\x04\x05"  # odd byte length should trim to 4
    wav_bytes = module.pcm_to_wav(pcm, sample_rate=24000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 24000
        assert w.readframes(w.getnframes()) == b"\x01\x02\x03\x04"


def test_audio_to_pcm_int16_fast_path_exact_bytes(monkeypatch, tmp_path):
    module = load_app(monkeypatch)

    class FakeVieneuClient:
        sample_rate = 48000

    monkeypatch.setitem(sys.modules, "vieneu", types.SimpleNamespace(Vieneu=lambda **_kwargs: FakeVieneuClient()))
    monkeypatch.setattr(module, "MODEL_DIR", str(tmp_path / "models"))
    engine = module.VieNeuEngine()

    arr = module.np.array([0, 16384, -16384, 32767, -32768], dtype=module.np.int16)
    pcm = engine._audio_to_pcm(arr, 48000)
    assert pcm == arr.astype("<i2").tobytes()


def test_clear_rocm_execstack_reads_only_header(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    so_path = site_dir / "libdummy.so"

    # Craft minimal 4096+ byte ELF header with 1 PT_GNU_STACK phdr at offset 64 having PF_X (flag 1)
    header = bytearray(64 + 56)
    header[0:4] = b"\x7fELF"
    struct.pack_into("<Q", header, 32, 64)  # e_phoff
    struct.pack_into("<HH", header, 54, 56, 1)  # e_phentsize, e_phnum
    struct.pack_into("<II", header, 64, 0x6474E551, 7)  # PT_GNU_STACK, PF_R|PF_W|PF_X
    so_path.write_bytes(bytes(header) + b"\x00" * 8192)

    monkeypatch.setenv("VIENEU_CLEAR_EXECSTACK", "true")
    monkeypatch.setattr(sys, "path", [str(site_dir)])
    module._clear_rocm_execstack()

    patched = so_path.read_bytes()
    _ptype, pflags = struct.unpack("<II", patched[64:72])
    assert pflags == 6  # PF_X cleared


def test_oversized_base64_rejected_pre_decode(monkeypatch):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "MAX_UPLOAD_BYTES", 64)
    big_b64 = base64.b64encode(b"\x00" * 100).decode("ascii")

    def fail_b64decode(*_args, **_kwargs):
        raise AssertionError("base64.b64decode should not be called for oversized payloads")

    monkeypatch.setattr(module.base64, "b64decode", fail_b64decode)
    client = TestClient(module.app)
    resp = client.post(
        "/v1/audio/speech",
        json={"input": "Xin chào", "ref_audio_base64": big_b64},
    )
    assert resp.status_code == 413


def test_batch_and_conversation_enforce_total_chars_and_clamp_batch_size(monkeypatch):
    module = load_app(monkeypatch)
    captured = {}

    class CapturingEngine(module.FakeEngine):
        def synthesize_batch(self, texts, voice=None, ref_audio=None, options=None):
            captured["batch_size"] = options.batch_size
            return super().synthesize_batch(texts, voice=voice, ref_audio=ref_audio, options=options)

    module.engine = CapturingEngine(sample_rate=48000)
    monkeypatch.setattr(module, "MAX_BATCH_SIZE", 8)
    monkeypatch.setattr(module, "MAX_BATCH_TOTAL_CHARS", 40)
    client = TestClient(module.app)

    # Batch size should clamp to MAX_BATCH_SIZE=8
    ok_resp = client.post(
        "/v1/audio/speech/batch",
        json={"inputs": ["Xin chào", "Tạm biệt"], "batch_size": 64},
    )
    assert ok_resp.status_code == 200
    assert captured["batch_size"] == 8

    # Exceeding MAX_BATCH_TOTAL_CHARS should return 413
    too_big_batch = client.post(
        "/v1/audio/speech/batch",
        json={"inputs": ["a" * 25, "b" * 25]},
    )
    assert too_big_batch.status_code == 413

    too_big_conv = client.post(
        "/v1/audio/conversation",
        json={"turns": [{"text": "a" * 25}, {"text": "b" * 25}]},
    )
    assert too_big_conv.status_code == 413


def test_conversation_deduplicates_clone_clips_and_preserves_wav_length(monkeypatch):
    module = load_app(monkeypatch)
    client = TestClient(module.app)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")

    resp = client.post(
        "/v1/audio/conversation",
        json={
            "turns": [
                {"text": "Xin chào lượt một", "ref_audio_base64": ref_b64, "pause_ms": 200},
                {"text": "Xin chào lượt hai", "ref_audio_base64": ref_b64, "pause_ms": 0},
            ],
            "response_format": "wav",
            "sample_rate": 48000,
        },
    )
    assert resp.status_code == 200
    with wave.open(io.BytesIO(resp.content), "rb") as w:
        assert w.getframerate() == 48000
        # 2 turns (>= 0.25s each = 24000 frames) + 200ms pause (9600 frames) = >= 33600 frames
        assert w.getnframes() >= 33600


def test_streaming_concurrent_abort_does_not_leak_semaphore_or_streams(monkeypatch):
    module = load_app(monkeypatch)

    class SlowStreamEngine(module.FakeEngine):
        def synthesize_stream(self, text, voice=None, ref_audio=None, options=None):
            for _ in range(5):
                time.sleep(0.03)
                yield b"\x00\x00" * 4800

    module.engine = SlowStreamEngine(sample_rate=48000)
    sem_before = module.stream_semaphore._value
    streams_before = module.active_streams

    gen, cleanup = module._stream_chunks_with_guard(
        "kiểm tra abort", None, None, None, module.InferenceOptions()
    )
    first_chunk = next(gen)
    assert len(first_chunk) > 0

    def pull_next():
        try:
            next(gen)
        except Exception:
            pass

    th = threading.Thread(target=pull_next)
    th.start()
    time.sleep(0.01)
    cleanup()  # Must not raise ValueError: generator already executing
    th.join(timeout=2.0)

    assert module.active_streams == streams_before
    assert module.stream_semaphore._value == sem_before


def test_admission_control_returns_429_and_health_reports_memory(monkeypatch):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "MAX_PENDING_REQUESTS", 1)
    monkeypatch.setattr(module, "pending_semaphore", threading.BoundedSemaphore(1))
    client = TestClient(module.app)

    assert module.pending_semaphore.acquire(blocking=False)
    try:
        resp = client.post("/tts", json={"text": "Xin chào"})
        assert resp.status_code == 429
        assert resp.headers.get("retry-after") == "1"
    finally:
        module.pending_semaphore.release()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["max_pending_requests"] == 1
    assert body["pending_requests"] == 0
    assert isinstance(body["total_requests"], int)
    assert isinstance(body["memory_trims"], int)
    assert body["memory_rss_mb"] is None or body["memory_rss_mb"] > 0


def test_benchmark_cold_start_closes_previous_engine(monkeypatch, tmp_path):
    module = load_app(monkeypatch)
    closed = {"count": 0}

    class ClosingEngine(module.FakeEngine):
        def close(self):
            closed["count"] += 1

    module.engine = ClosingEngine(sample_rate=48000)
    monkeypatch.setattr(module, "USE_FAKE_ENGINE", True)
    monkeypatch.setattr(module, "BENCHMARK_DIR", tmp_path)
    monkeypatch.setattr(module, "BENCHMARK_LATEST_PATH", tmp_path / "latest.json")
    client = TestClient(module.app)

    resp = client.post("/benchmark", json={"text": "Cold start check", "cold_start": True})
    assert resp.status_code == 200
    assert closed["count"] == 1
    assert resp.json()["resources"]["ram_mb_peak"] >= resp.json()["resources"]["ram_mb_start"]


def test_phoneme_dict_and_custom_voices_caps(monkeypatch):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "MAX_PHONEME_DICT_ENTRIES", 2)
    monkeypatch.setattr(module, "MAX_CUSTOM_VOICES", 1)
    client = TestClient(module.app)

    dict_resp = client.put("/v1/phoneme-dict", json={"entries": {"a": "a", "b": "b", "c": "c"}})
    assert dict_resp.status_code == 413

    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")
    r1 = client.post("/v1/voices", json={"name": "VoiceOne", "ref_audio_base64": ref_b64, "persist": False})
    assert r1.status_code == 201
    r2 = client.post("/v1/voices", json={"name": "VoiceTwo", "ref_audio_base64": ref_b64, "persist": False})
    assert r2.status_code == 429


def test_streaming_pre_iteration_abort_cleans_streams_and_temp_file(monkeypatch):
    module = load_app(monkeypatch)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")
    sem_before = module.stream_semaphore._value
    streams_before = module.active_streams

    created_temps = []
    orig_ntf = module.tempfile.NamedTemporaryFile

    def spy_ntf(*args, **kwargs):
        f = orig_ntf(*args, **kwargs)
        created_temps.append(Path(f.name))
        return f

    monkeypatch.setattr(module.tempfile, "NamedTemporaryFile", spy_ntf)
    gen, cleanup = module._stream_chunks_with_guard(
        "abort before start", None, None, ref_b64, module.InferenceOptions()
    )
    assert len(created_temps) == 1
    assert created_temps[0].exists()
    assert module.active_streams == streams_before + 1

    cleanup()
    assert not created_temps[0].exists()
    assert module.active_streams == streams_before
    assert module.stream_semaphore._value == sem_before
    assert list(gen) == []
    assert module.active_streams == streams_before
    assert module.stream_semaphore._value == sem_before


def test_streaming_concurrent_abort_keeps_temp_file_until_worker_finishes(monkeypatch):
    module = load_app(monkeypatch)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")
    sem_before = module.stream_semaphore._value
    streams_before = module.active_streams
    observed = {"temp_existed_after_step": False}

    class TempCheckingEngine(module.FakeEngine):
        def synthesize_stream(self, text, voice=None, ref_audio=None, options=None):
            yield b"\x00\x00" * 4800
            time.sleep(0.05)
            observed["temp_existed_after_step"] = bool(ref_audio and Path(ref_audio).exists())
            yield b"\x00\x00" * 4800

    module.engine = TempCheckingEngine(sample_rate=48000)
    gen, cleanup = module._stream_chunks_with_guard(
        "concurrent temp check", None, None, ref_b64, module.InferenceOptions()
    )
    _first = next(gen)

    def pull_second():
        try:
            next(gen)
        except Exception:
            pass

    th = threading.Thread(target=pull_second)
    th.start()
    time.sleep(0.01)
    cleanup()  # Must defer releasing temp_ref_path / semaphore while step is executing
    th.join(timeout=2.0)

    assert observed["temp_existed_after_step"] is True
    assert module.active_streams == streams_before
    assert module.stream_semaphore._value == sem_before


def test_idle_unload_watchdog_respects_active_streams_and_pending_requests(monkeypatch):
    module = load_app(monkeypatch)
    closed = {"count": 0}

    class TrackedEngine(module.FakeEngine):
        def close(self):
            closed["count"] += 1

    module.engine = TrackedEngine(sample_rate=48000)
    monkeypatch.setattr(module, "IDLE_UNLOAD_SECONDS", 10)
    monkeypatch.setattr(module, "_last_activity_ts", time.monotonic() - 20.0)

    # Busy active stream blocks unload
    with module.active_streams_lock:
        module.active_streams = 1
    try:
        assert module._try_idle_unload() is False
        assert module.engine is not None
    finally:
        with module.active_streams_lock:
            module.active_streams = 0

    # Busy pending request blocks unload
    with module.pending_lock:
        module.pending_requests = 1
    try:
        assert module._try_idle_unload() is False
        assert module.engine is not None
    finally:
        with module.pending_lock:
            module.pending_requests = 0

    # Idle with 0 active/pending unloads and closes engine
    assert module._try_idle_unload() is True
    assert module.engine is None
    assert closed["count"] == 1


def test_resource_sampler_stop_captures_final_gpu_sample(monkeypatch):
    module = load_app(monkeypatch)
    calls = {"n": 0}

    def fake_gpu():
        calls["n"] += 1
        return {"name": "TestGPU", "util": 10.0 * calls["n"], "vram": 500.0 + calls["n"]}

    monkeypatch.setattr(module, "sample_gpu_metrics", fake_gpu)
    sampler = module.ResourceSampler()
    sampler.start()
    metrics = sampler.stop()

    assert calls["n"] >= 2
    assert metrics["gpu_name"] == "TestGPU"
    assert metrics["vram_mb_start"] == 501.0
    assert metrics["vram_mb_end"] >= 502.0
    assert metrics["gpu_util_max"] >= 20.0


def test_conversation_rejects_oversized_base64_before_hashing_or_decoding(monkeypatch):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "MAX_UPLOAD_BYTES", 64)
    big_b64 = base64.b64encode(b"\x00" * 100).decode("ascii")

    def fail_sha256(*_args, **_kwargs):
        raise AssertionError("hashlib.sha256 should not be called for oversized payloads")

    monkeypatch.setattr(module.hashlib, "sha256", fail_sha256)
    client = TestClient(module.app)
    resp = client.post(
        "/v1/audio/conversation",
        json={"turns": [{"text": "Xin chào", "ref_audio_base64": big_b64}]},
    )
    assert resp.status_code == 413


def test_batch_speech_reclaims_memory_even_when_engine_raises(monkeypatch):
    module = load_app(monkeypatch)

    class FailingEngine(module.FakeEngine):
        def synthesize_batch(self, texts, voice=None, ref_audio=None, options=None):
            raise RuntimeError("boom")

    module.engine = FailingEngine(sample_rate=48000)
    trims_before = module.memory_trims
    client = TestClient(module.app, raise_server_exceptions=False)
    resp = client.post("/v1/audio/speech/batch", json={"inputs": ["Xin chào"]})
    assert resp.status_code == 500
    assert module.memory_trims > trims_before


def test_health_and_models_work_when_engine_is_unloaded(monkeypatch):
    module = load_app(monkeypatch)
    module.engine = None
    client = TestClient(module.app)

    h = client.get("/health")
    m = client.get("/v1/models")
    assert h.status_code == 200
    assert h.json()["loaded"] is False
    assert m.status_code == 200
    assert m.json()["data"][0]["native_sample_rate"] == 48000


def test_create_voice_rolls_back_on_concurrent_cap_race(monkeypatch):
    module = load_app(monkeypatch)
    monkeypatch.setattr(module, "MAX_CUSTOM_VOICES", 1)
    ref_b64 = base64.b64encode(module.pcm_to_wav(b"\x00\x00" * 480, 48000)).decode("ascii")
    deleted = []

    class RacingEngine(module.FakeEngine):
        def enroll_voice(self, name, ref_audio, denoise=True, description="", persist=True):
            # Simulate another concurrent request filling custom_voices while enrollment runs
            module.custom_voices["OtherVoice"] = {"id": "OtherVoice", "name": "OtherVoice", "source": "custom"}
            return super().enroll_voice(name, ref_audio, denoise=denoise, description=description, persist=persist)

        def delete_voice(self, name, persist=True):
            deleted.append(name)
            return super().delete_voice(name, persist=persist)

    module.engine = RacingEngine(sample_rate=48000)
    client = TestClient(module.app)
    resp = client.post("/v1/voices", json={"name": "LateVoice", "ref_audio_base64": ref_b64, "persist": False})
    assert resp.status_code == 429
    assert "LateVoice" not in module.custom_voices
    assert deleted == ["LateVoice"]
