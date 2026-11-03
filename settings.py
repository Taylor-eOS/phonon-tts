VOICES = {
    "de": {
        "Female": ["Nele", "Jette", "Annika", "Jule", "Lotta", "Josefine", "Svea"],
        "Male": ["Anton", "Mirko", "Mats", "Henrik", "Leon", "Mika"],
    },
    "en": {
        "US Female": ["Harper", "Everly", "Delia", "Zoey", "Juniper", "Hadley"],
        "US Male": ["Preston", "Russell", "Trevor", "Easton", "Micah", "Miles"],
        "UK Female": ["Pippa", "Bryony", "Imogen", "Elodie-Rose", "Lottie", "Maeve", "Freya"],
        "UK Male": ["Teddy", "Toby", "Spencer", "Edwin", "Hugh", "Alfie"],
    },
    "es": {
        "Female": ["Marcos", "Borja", "Iker", "Nuno", "Izan", "Guillermo"],
        "Male": ["Noa", "Lucía-Sol", "Candela", "Celia", "Alba", "Alicia", "Nerea"],
    },
}
INPUT_FILE = "input.txt"
OUTPUT_FILE = "chat.wav"
MP3_FILE = "chat.mp3"
LOG_FILE = "speaker.log"
LANGUAGES = ("en", "de", "es")
SAMPLE_RATE = 24000
MP3_BITRATE = "128k" #128k 160k 192k
VOICE_DEFAULT = 1
USER_VOICE_DEFAULT = 8
ASSISTANT_VOICE_DEFAULT = 1
GAP_SECONDS = 1.6
LOG_WORDS = 15
MAX_CHARS = 500
LINE_GAP_SECONDS = 0.3
TURN_GAP_SECONDS = 0.8
