import numpy as np
import utils
import settings

def load_sentences(path):
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle]
    segments = [[]]
    for line in lines:
        if line.startswith("#"):
            continue
        if line:
            segments[-1].append(line)
        elif segments[-1]:
            segments.append([])
    return [segment for segment in segments if segment]

def output_paths(index, total):
    suffix = "" if total == 1 else f"_{index:0{max(2, len(str(total)))}d}"
    return f"output{suffix}.wav", f"output{suffix}.mp3"

def ask_voice_per_segment():
    answer = input("Different voice per segment y/N: ").strip().lower()
    return answer.startswith("y")

class Phonon:
    def __init__(self, segments):
        self.segments = segments
        self.synthesizer = utils.Synthesizer()
        self.voice = self.synthesizer.choose_voice()
        self.voice_per_segment = ask_voice_per_segment()
        self.synthesizer.load_model()

    def segment_voice(self, index):
        if self.voice_per_segment:
            return self.synthesizer.voice_at(self.voice, index - 1)
        return self.voice

    def process_segment(self, sentences, wav_file, mp3_file, voice):
        pieces = self.synthesizer.synthesize_lines(sentences, voice, settings.GAP_SECONDS)
        utils.save_audio(np.concatenate(pieces), wav_file, mp3_file)
        utils.write_log(sentences, mp3_file, self.synthesizer.lang, voice)

    def run(self):
        for index, sentences in enumerate(self.segments, 1):
            voice = self.segment_voice(index)
            print(f"Segment {index}/{len(self.segments)} ({voice})")
            wav_file, mp3_file = output_paths(index, len(self.segments))
            self.process_segment(sentences, wav_file, mp3_file, voice)

def main():
    segments = load_sentences(settings.INPUT_FILE)
    if not segments:
        raise SystemExit(f"No sentences found in {settings.INPUT_FILE}")
    Phonon(segments).run()

if __name__ == "__main__":
    print("This requires exporting the Hugging Face token.")
    main()
