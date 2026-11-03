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

class Phonon:
    def __init__(self):
        self.synthesizer = utils.Synthesizer()
        self.voice = self.synthesizer.choose_voice()
        self.segments = load_sentences(settings.INPUT_FILE)
        self.synthesizer.load_model()

    def process_segment(self, sentences, wav_file, mp3_file):
        gap = utils.silence(settings.GAP_SECONDS)
        all_samples = []
        for i, text in enumerate(sentences, 1):
            print(f"[{i}/{len(sentences)}] {text}")
            all_samples.extend([self.synthesizer.synthesize(text, self.voice), gap])
        utils.save_audio(np.concatenate(all_samples), wav_file, mp3_file)
        utils.write_log(sentences, mp3_file, self.synthesizer.lang, self.voice)

    def run(self):
        for index, sentences in enumerate(self.segments, 1):
            print(f"Segment {index}/{len(self.segments)}")
            wav_file, mp3_file = output_paths(index, len(self.segments))
            self.process_segment(sentences, wav_file, mp3_file)

def main():
    Phonon().run()

if __name__ == "__main__":
    print("This requires exporting the Hugging Face token.")
    main()
