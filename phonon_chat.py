import numpy as np
import pysbd
import utils
import settings

USER_LABEL = "User:"
ASSISTANT_LABEL = "Assistant:"
USER_VOICE = ""
ASSISTANT_VOICE = ""
STRIP_TABLE = str.maketrans("", "", "*`")
segmenter = None

def clean_line(line):
    line = line.translate(STRIP_TABLE).strip()
    marks, _, rest = line.partition(" ")
    if marks and set(marks) == {"#"}:
        return rest.strip()
    return line

def load_turns(path):
    with open(path, "r", encoding="utf-8") as handle:
        lines = [line.rstrip() for line in handle]
    turns = []
    for block in ("\n" + "\n".join(lines) + "\n").split("\n---\n"):
        label, _, content = block.strip().partition("\n")
        if not label:
            continue
        if label not in (USER_LABEL, ASSISTANT_LABEL):
            raise ValueError(f"Unexpected speaker label: {label!r}")
        spoken = [line for line in map(clean_line, content.splitlines()) if line]
        if spoken:
            turns.append((label, spoken))
    return turns

def choose_voices():
    global USER_VOICE, ASSISTANT_VOICE
    USER_VOICE = utils.choose_voice("User voice", 1)
    ASSISTANT_VOICE = utils.choose_voice("Assistant voice", 8)

def load_segmenter():
    global segmenter
    segmenter = pysbd.Segmenter(language=utils.LANG, clean=False)

def split_line(line):
    if len(line) <= settings.MAX_CHARS:
        return [line]
    chunks, buffer = [], ""
    for sentence in segmenter.segment(line):
        sentence = sentence.strip()
        if buffer and len(buffer) + len(sentence) + 1 > settings.MAX_CHARS:
            chunks.append(buffer)
            buffer = sentence
        else:
            buffer = f"{buffer} {sentence}".strip()
    if buffer:
        chunks.append(buffer)
    return chunks

def synthesize_turn(label, lines):
    voice = USER_VOICE if label == USER_LABEL else ASSISTANT_VOICE
    chunks = [chunk for line in lines for chunk in split_line(line)]
    gap = utils.silence(settings.LINE_GAP_SECONDS)
    pieces = []
    for i, chunk in enumerate(chunks, 1):
        print(f"[{i}/{len(chunks)}] {chunk}")
        if pieces:
            pieces.append(gap)
        pieces.append(utils.synthesize(chunk, voice))
    return pieces

def build_audio(turns):
    gap = utils.silence(settings.TURN_GAP_SECONDS)
    pieces = []
    for number, (label, lines) in enumerate(turns, 1):
        print(f"Turn {number}/{len(turns)} {label}")
        if pieces:
            pieces.append(gap)
        pieces.extend(synthesize_turn(label, lines))
    return np.concatenate(pieces)

def main():
    turns = load_turns(settings.INPUT_FILE)
    if not turns:
        raise SystemExit(f"No turns found in {settings.INPUT_FILE}")
    utils.choose_language()
    choose_voices()
    utils.load_model()
    load_segmenter()
    utils.save_audio(build_audio(turns), settings.OUTPUT_FILE, settings.MP3_FILE)
    sentences = [line for _, lines in turns for line in lines]
    utils.write_log(sentences, settings.MP3_FILE, utils.LANG, f"{USER_VOICE}/{ASSISTANT_VOICE}")

if __name__ == "__main__":
    print("This requires exporting the Hugging Face token!")
    main()
