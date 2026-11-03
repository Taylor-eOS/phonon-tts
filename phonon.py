import numpy as np
import utils
import settings

OUTPUT_FILE = ""
MP3_FILE = ""
VOICE = ""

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

def set_output_paths(index, total):
    global OUTPUT_FILE, MP3_FILE
    suffix = "" if total == 1 else f"_{index:0{max(2, len(str(total)))}d}"
    OUTPUT_FILE = f"output{suffix}.wav"
    MP3_FILE = f"output{suffix}.mp3"

def process_segment(sentences):
    gap = utils.silence(settings.GAP_SECONDS)
    all_samples = []
    for i, text in enumerate(sentences, 1):
        print(f"[{i}/{len(sentences)}] {text}")
        all_samples.extend([utils.synthesize(text, VOICE), gap])
    utils.save_audio(np.concatenate(all_samples), OUTPUT_FILE, MP3_FILE)
    utils.write_log(sentences, MP3_FILE, utils.LANG, VOICE)

def main():
    global VOICE
    utils.choose_language()
    VOICE = utils.choose_voice()
    segments = load_sentences(settings.INPUT_FILE)
    utils.load_model()
    for index, sentences in enumerate(segments, 1):
        print(f"Segment {index}/{len(segments)}")
        set_output_paths(index, len(segments))
        process_segment(sentences)

if __name__ == "__main__":
    print("This requires exporting the Hugging Face token.")
    main()
