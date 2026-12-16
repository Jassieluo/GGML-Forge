"""Opt-in real-model HTTP test; does not connect to QQ or alter source voices.

python test_speech_cache.py <forge-server.exe> <model.json> <voices/doubao> [device]
"""
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetErrorMode(0x8003)  # No interactive missing-DLL/crash dialogs.
    executable, model, source = map(lambda x: Path(x).resolve(), sys.argv[1:4])
    device = sys.argv[4] if len(sys.argv) > 4 else "cpu"
    with tempfile.TemporaryDirectory(prefix="speech-cache-", dir=executable.parent.parent) as temporary:
        root = Path(temporary)
        voice = root / "voices" / "test"
        (voice / "audios").mkdir(parents=True)
        original = json.loads((source / "config.json").read_text(encoding="utf-8"))
        chosen = list(original["emotions"].items())[:2]
        config = {"name": "test", "lang": original["lang"], "emotions": {}}
        for name, (emotion, entry) in zip(("happy", "calm"), chosen):
            shutil.copyfile(source / "audios" / entry["audio"], voice / "audios" / (name + ".wav"))
            config["emotions"][name] = {"audio": name + ".wav", "text": entry["text"]}
        (voice / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        base = f"http://127.0.0.1:{port}"

        def request(path, body=None):
            data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
            req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=180) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                return error.code, error.read()

        @contextlib.contextmanager
        def server(run):
            log_path = root / f"server-{run}.log"
            with log_path.open("wb") as log:
                process = subprocess.Popen([str(executable), "--port", str(port), "--tts-model", str(model),
                    "--device", device, "--threads", "4", "--tts-voices", str(root / "voices"),
                    "--tts-voice-cache", "1", "--tts-max-pending", "1", "--tts-reference-on-demand"], cwd=executable.parent,
                    stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                try:
                    deadline = time.monotonic() + 90
                    while True:
                        if process.poll() is not None:
                            raise RuntimeError(f"server exit {process.returncode}: " +
                                log_path.read_text(encoding="utf-8", errors="replace")[-6000:])
                        try:
                            if request("/health")[0] == 200:
                                break
                        except OSError:
                            pass
                        if time.monotonic() > deadline:
                            raise TimeoutError("server startup timed out")
                        time.sleep(0.1)
                    yield log_path
                finally:
                    process.terminate()
                    process.wait(timeout=10)

        def prepare(name):
            status, body = request("/forge/v1/audio/voices/prepare", {"voice": "test/" + name})
            assert status == 200, (status, body)

        def features():
            return sorted((root / "voices" / ".cache").rglob("*.features.bin"))

        with server(1) as log:
            status, models_body = request("/v1/models")
            served = json.loads(models_body)["data"]
            assert status == 200 and len(served) == 1 and served[0]["category"] == "tts", "unexpected category model loaded"
            status, body = request("/forge/v1/audio/voices")
            assert status == 200 and len(json.loads(body)["voices"]) == 2
            for invalid in ({"input": "hello", "speed": "fast"}, {"input": "hello", "voice": 1},
                            {"input": "hello", "voice": "missing"},
                            {"input": "hello", "voice": "test/happy", "reference_audio": "bad"}):
                assert request("/v1/audio/speech", invalid)[0] == 400
            began = time.monotonic()
            prepare("happy")
            cold_seconds = time.monotonic() - began
            first = features()[0]
            stamp = first.stat().st_mtime_ns
            began = time.monotonic()
            prepare("happy")
            warm_seconds = time.monotonic() - began
            assert first.stat().st_mtime_ns == stamp, "memory hit rewrote features"
            prepare("calm")
            prepare("happy")  # Cache capacity 1 forces a disk reload.
            assert first.stat().st_mtime_ns == stamp, "eviction lost reusable features"
            assert len(features()) == 2
            print("PASS: preparation, memory reuse, bounded-cache eviction and disk reuse", flush=True)
            print(f"Reference preparation on {device}: cold {cold_seconds:.3f}s, memory hit {warm_seconds:.3f}s", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                speech = executor.submit(request, "/v1/audio/speech", {"input": "你好。", "language": "zh", "voice": "test/happy"})
                rejected = False
                while not speech.done():
                    status, _ = request("/forge/v1/audio/voices/prepare", {"voice": "test/happy"})
                    if status == 429:
                        rejected = True
                        break
                    time.sleep(0.01)
                status, audio = speech.result()
                assert status == 200 and audio[:4] == b"RIFF" and len(audio) > 44, (status, audio[:100])
                assert rejected, "pending limit did not reject concurrent work"
            print("PASS: PCM WAV synthesis and queue admission", flush=True)
        with server(2) as log:
            prepare("happy")
            assert first.stat().st_mtime_ns == stamp, "restart re-encoded reference"
            status, audio = request("/v1/audio/speech", {"input": "你好。", "language": "zh", "voice": "test/happy"})
            assert status == 200 and audio[:4] == b"RIFF", "warm synthesis failed"
        assert "[GPT-SoVITS Reference Encoder] Loaded" not in log.read_text(encoding="utf-8", errors="replace"), "warm reference loaded extraction-only weights"
        print("PASS: persistent features survive server restart", flush=True)
        first.write_bytes(b"invalid cache")
        with server(3):
            prepare("happy")
            assert first.stat().st_size > 64, "invalid cache was not regenerated"
        print("PASS: corrupt features regenerated from original reference", flush=True)
        config["emotions"]["happy"]["text"] += "！"
        (voice / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        with server(4):
            prepare("happy")
            assert len(features()) == 3, "changed reference transcript reused stale features"
        print("PASS: changed reference transcript uses a new cache key", flush=True)


if __name__ == "__main__":
    main()
