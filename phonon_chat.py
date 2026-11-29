import numpy as np
import pysbd
import utils
import settings

USER_LABEL = "User:"
ASSISTANT_LABEL = "Assistant:"
STRIP_TABLE = str.maketrans("", "", "*`")
TURN_MARK = "\0"

def clean_line(line):
    line = line.translate(STRIP_TABLE).strip()
    marks, _, rest = line.partition(" ")
    if marks and set(marks) == {"#"}:
        return rest.strip()
    return line

def load_turns(path):
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line.rstrip() for line in handle]
    text = "\n\n" + "\n".join(lines)
    for label in (USER_LABEL, ASSISTANT_LABEL):
        text = text.replace(f"\n\n{label}\n", f"{TURN_MARK}{label}\n")
    turns = []
    for block in text.split(TURN_MARK):
        label, _, content = block.strip().partition("\n")
        if not label:
            continue
        if label not in (USER_LABEL, ASSISTANT_LABEL):
            raise ValueError(f"Unexpected speaker label: {label!r}")
        spoken = [line for line in map(clean_line, content.splitlines()) if line]
        if spoken:
            turns.append((label, spoken))
    return turns

class PhononChat:
    def __init__(self, turns):
        self.turns = turns
        self.synthesizer = utils.Synthesizer()
        self.voices = self.choose_voices()
        self.synthesizer.load_model()
        self.segmenter = self.load_segmenter()

    def choose_voices(self):
        return {
            USER_LABEL: self.synthesizer.choose_voice("User voice", settings.USER_VOICE_DEFAULT),
            ASSISTANT_LABEL: self.synthesizer.choose_voice("Assistant voice", settings.ASSISTANT_VOICE_DEFAULT),
        }

    def load_segmenter(self):
        return pysbd.Segmenter(language=self.synthesizer.lang, clean=False)

    def split_line(self, line):
        if len(line) <= settings.MAX_CHARS:
            return [line]
        chunks, buffer = [], ""
        for sentence in self.segmenter.segment(line):
            sentence = sentence.strip()
            if buffer and len(buffer) + len(sentence) + 1 > settings.MAX_CHARS:
                chunks.append(buffer)
                buffer = sentence
            else:
                buffer = f"{buffer} {sentence}".strip()
        if buffer:
            chunks.append(buffer)
        return chunks

    def synthesize_turn(self, label, lines):
        voice = self.voices[label]
        chunks = [chunk for line in lines for chunk in self.split_line(line)]
        gap = utils.silence(settings.LINE_GAP_SECONDS)
        pieces = []
        for i, chunk in enumerate(chunks, 1):
            print(f"[{i}/{len(chunks)}] {chunk}")
            if pieces:
                pieces.append(gap)
            pieces.append(self.synthesizer.synthesize(chunk, voice))
        return pieces

    def build_audio(self):
        gap = utils.silence(settings.TURN_GAP_SECONDS)
        pieces = []
        for number, (label, lines) in enumerate(self.turns, 1):
            print(f"Turn {number}/{len(self.turns)} {label}")
            if pieces:
                pieces.append(gap)
            pieces.extend(self.synthesize_turn(label, lines))
        return np.concatenate(pieces)

    def run(self):
        utils.save_audio(self.build_audio(), settings.OUTPUT_FILE, settings.MP3_FILE)
        sentences = [line for _, lines in self.turns for line in lines]
        voices = f"{self.voices[USER_LABEL]}/{self.voices[ASSISTANT_LABEL]}"
        utils.write_log(sentences, settings.MP3_FILE, self.synthesizer.lang, voices)

def main():
    turns = load_turns(settings.INPUT_FILE)
    if not turns:
        raise SystemExit(f"No turns found in {settings.INPUT_FILE}")
    PhononChat(turns).run()

if __name__ == "__main__":
    print("This requires exporting the Hugging Face token!")
    main()
