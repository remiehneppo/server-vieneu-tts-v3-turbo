#!/usr/bin/env python3
import argparse
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional


DEFAULT_BASE_URL = "http://127.0.0.1:8004"
DEFAULT_TEXT = "Xin chào, đây là bài kiểm tra dịch vụ VieNeu TTS."
DEFAULT_VOICE = "Thục Đoan (Nữ - Miền Nam)"


def service_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}{path}"


def fetch_health(base_url: str, timeout: int) -> dict:
    url = service_url(base_url, "/health")
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Health check failed: HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Health check failed: {exc.reason}") from exc


def synthesize(
    base_url: str,
    text: str,
    voice: str,
    output_format: str,
    api_key: str,
    timeout: int,
    speed: float = 1.0,
    stream: Optional[bool] = None,
    stream_format: Optional[str] = None,
    sample_rate: Optional[int] = None,
    temperature: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    ref_audio: Optional[str] = None,
    denoise: Optional[bool] = None,
) -> tuple[bytes, str]:
    payload: dict[str, object] = {
        "model": "vieneu-v3-turbo",
        "input": text,
        "voice": voice,
        "response_format": output_format,
        "speed": speed,
    }
    if stream is not None:
        payload["stream"] = stream
    if stream_format is not None:
        payload["stream_format"] = stream_format
    if sample_rate is not None:
        payload["sample_rate"] = sample_rate
    if temperature is not None:
        payload["temperature"] = temperature
    if top_k is not None:
        payload["top_k"] = top_k
    if top_p is not None:
        payload["top_p"] = top_p
    if ref_audio is not None:
        payload["ref_audio"] = ref_audio
    if denoise is not None:
        payload["denoise"] = denoise
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        service_url(base_url, "/v1/audio/speech"),
        data=data,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            return response.read(), content_type
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"TTS request failed: HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"TTS request failed: {exc.reason}") from exc


def validate_audio(audio: bytes, output_format: str, stream_format: Optional[str] = None) -> None:
    if not audio:
        raise SystemExit("TTS response was empty")
    if stream_format == "sse":
        text = audio.decode("utf-8", errors="replace")
        if "data:" not in text or "speech.audio.done" not in text:
            raise SystemExit("TTS SSE response is missing expected event frames")
        return
    if output_format == "wav" and not audio.startswith(b"RIFF"):
        raise SystemExit("TTS response is not a valid WAV file")
    if output_format == "pcm" and len(audio) % 2 != 0:
        raise SystemExit("TTS response is not valid 16-bit PCM: odd byte count")


def write_audio(path: Path, audio: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio)


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test VieNeu TTS service and write audio output.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Service base URL.")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Text to synthesize.")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Voice name or alias.")
    parser.add_argument("--format", choices=["wav", "pcm"], default="wav", help="Audio response format.")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed.")
    parser.add_argument("--stream", action="store_true", help="Enable streaming response.")
    parser.add_argument("--stream-format", choices=["audio", "sse"], default=None, help="Streaming format.")
    parser.add_argument("--sample-rate", type=int, default=None, help="Output sample rate (e.g. 24000, 48000).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (0.0-2.0).")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling (1-1024).")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p nucleus sampling (0.0-1.0].")
    parser.add_argument("--ref-audio", default=None, help="Path to reference audio clip for instant cloning.")
    parser.add_argument("--no-denoise", action="store_true", help="Disable automatic reference audio denoising.")
    parser.add_argument("--api-key", default="", help="Bearer token for services protected by TTS_API_KEY.")
    parser.add_argument("--timeout", type=int, default=120, help="HTTP timeout in seconds.")
    parser.add_argument("--output", default="", help="Output audio path.")
    args = parser.parse_args()

    output = Path(args.output or f"tmp/tts-test.{args.format}")
    health = fetch_health(args.base_url, args.timeout)
    audio, content_type = synthesize(
        base_url=args.base_url,
        text=args.text,
        voice=args.voice,
        output_format=args.format,
        api_key=args.api_key,
        timeout=args.timeout,
        speed=args.speed,
        stream=True if args.stream else None,
        stream_format=args.stream_format,
        sample_rate=args.sample_rate,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        ref_audio=args.ref_audio,
        denoise=False if args.no_denoise else None,
    )
    validate_audio(audio, args.format, stream_format=args.stream_format)
    write_audio(output, audio)

    print(f"Service: {args.base_url}")
    print(f"Health: {health.get('status', 'unknown')}")
    print(f"Voice: {args.voice}")
    print(f"Format: {args.format}")
    print(f"Content-Type: {content_type or 'unknown'}")
    print(f"Bytes: {len(audio)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
