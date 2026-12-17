import os
import shutil
import subprocess
import time
import wave
import numpy as np
import settings

MODEL_TEMPLATE = "hf://gradium/phonon-40m-{lang}"
QUANT = ""

def choose_language():
    default = settings.LANGUAGES[0]
    lang = input(f"Language {'/'.join(settings.LANGUAGES)} ({default}): ").strip().lower() or default
    while lang not in settings.LANGUAGES:
        lang = input("Unsupported language, try again: ").strip().lower()
    return lang

class Synthesizer:
    def __init__(self):
        self.lang = choose_language()
        self.tts = None

    def voice_options(self):
        return [(group, name) for group, names in settings.VOICES[self.lang].items() for name in names]

    def voice_at(self, start, offset):
        names = [name for _, name in self.voice_options()]
        return names[(names.index(start) + offset) % len(names)]

    def choose_voice(self, label="Voice", default=settings.VOICE_DEFAULT):
        options = self.voice_options()
        names = {name.lower(): name for _, name in options}
        for number, (group, name) in enumerate(options, 1):
            print(f"{number:2d}. {name} ({group})")
        default = min(default, len(options))
        while True:
            answer = input(f"{label} number/name ({default}): ").strip().lower() or str(default)
            if answer.isdigit() and 1 <= int(answer) <= len(options):
                return options[int(answer) - 1][1]
            if answer in names:
                return names[answer]
            print(f"Unsupported voice: {answer}")

    def load_model(self):
        import ptts
        kwargs = {"lang": self.lang}
        if QUANT:
            kwargs["quant"] = QUANT
        self.tts = ptts.TTS(MODEL_TEMPLATE.format(lang=self.lang), **kwargs)

    def synthesize(self, text, voice):
        start = time.perf_counter()
        samples = np.asarray(self.tts.synth(text, voice=voice), dtype=np.float32).reshape(-1)
        elapsed = time.perf_counter() - start
        duration = samples.size / settings.SAMPLE_RATE
        print(f"{duration:.2f}s audio in {elapsed:.3f}s {duration / elapsed:.1f}x")
        return samples

    def synthesize_lines(self, texts, voice, gap_seconds):
        gap = silence(gap_seconds)
        pieces = []
        for i, text in enumerate(texts, 1):
            print(f"[{i}/{len(texts)}] {text}")
            if pieces:
                pieces.append(gap)
            pieces.append(self.synthesize(text, voice))
        return pieces

def silence(seconds):
    return np.zeros(int(seconds * settings.SAMPLE_RATE), dtype=np.float32)

def write_wav(path, samples):
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(settings.SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())

def convert_to_mp3(wav_path, mp3_path):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found, install it with: sudo apt install ffmpeg")
    command = ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", settings.MP3_BITRATE, mp3_path]
    subprocess.run(command, check=True)
    os.remove(wav_path)
    print(f"Converted to {mp3_path} ({os.path.getsize(mp3_path) / 1024:.0f} KiB)")

def save_audio(samples, wav_path, mp3_path):
    write_wav(wav_path, samples)
    print(f"Synthesized {samples.size / settings.SAMPLE_RATE:.2f} s of audio")
    convert_to_mp3(wav_path, mp3_path)

def write_log(sentences, mp3_file, lang, voice):
    preview = " ".join(" ".join(sentences).split()[:settings.LOG_WORDS])
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(settings.LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(f"{stamp}\t{os.path.basename(mp3_file)}\t{lang}\t{voice}\t{preview}\n")
