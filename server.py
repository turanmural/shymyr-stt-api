from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# Shymyr STT — pure speech-to-text WebSocket service.
#
# This is the LLM-free variant of the Shymyr STT proxy. It streams microphone
# audio to Yandex SpeechKit v3 and returns recognized text. All LLM-based
# rewriting/"colloquial" correction has been removed — the only text cleanup is
# deterministic, rule-based post-processing (punctuation, casing, Kazakh letter
# repair) that runs locally with zero external calls.
#
# Protocol and configuration are documented in README.md (English).
# ─────────────────────────────────────────────────────────────────────────────

import asyncio
import base64
import json
import os
import queue
import re
import signal
import sys
import threading
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import grpc
import websockets

ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "generated"
sys.path.insert(0, str(GENERATED))

import yandex.cloud.ai.stt.v3.stt_pb2 as stt_pb2
import yandex.cloud.ai.stt.v3.stt_service_pb2_grpc as stt_service_pb2_grpc


HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8789"))
YANDEX_API_KEY = os.getenv("YANDEX_SPEECHKIT_API_KEY", "")
YANDEX_ENDPOINT = os.getenv("YANDEX_SPEECHKIT_ENDPOINT", "stt.api.ml.yandexcloud.kz:443")
LANGUAGE_CODE = os.getenv("YANDEX_SPEECHKIT_LANGUAGE", "kk-KZ")
SAMPLE_RATE = int(os.getenv("YANDEX_SPEECHKIT_SAMPLE_RATE", "16000"))
RECOGNITION_MODEL = os.getenv("YANDEX_SPEECHKIT_MODEL", "general")
MAX_PAUSE_BETWEEN_WORDS_HINT_MS = int(os.getenv("YANDEX_EOU_MAX_PAUSE_MS", "2400"))
EOU_SENSITIVITY = os.getenv("YANDEX_EOU_SENSITIVITY", "default")
ENABLE_POSTPROCESS = os.getenv("STT_ENABLE_POSTPROCESS", "1") != "0"
TEXT_MODE = os.getenv("STT_TEXT_MODE", "auto")
PUNCTUATION_LEVEL = os.getenv("STT_PUNCTUATION_LEVEL", "light")
TRUECASE_NAMES = os.getenv("STT_TRUECASE_NAMES", "1") != "0"
# Only deterministic engines remain: "yandex_like" (recommended) or "legacy".
POSTPROCESS_ENGINE = os.getenv("STT_POSTPROCESS_ENGINE", "yandex_like")


def load_dotenv():
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()
YANDEX_API_KEY = os.getenv("YANDEX_SPEECHKIT_API_KEY", YANDEX_API_KEY)
YANDEX_ENDPOINT = os.getenv("YANDEX_SPEECHKIT_ENDPOINT", YANDEX_ENDPOINT)
LANGUAGE_CODE = os.getenv("YANDEX_SPEECHKIT_LANGUAGE", LANGUAGE_CODE)
SAMPLE_RATE = int(os.getenv("YANDEX_SPEECHKIT_SAMPLE_RATE", str(SAMPLE_RATE)))
RECOGNITION_MODEL = os.getenv("YANDEX_SPEECHKIT_MODEL", RECOGNITION_MODEL)
MAX_PAUSE_BETWEEN_WORDS_HINT_MS = int(os.getenv("YANDEX_EOU_MAX_PAUSE_MS", str(MAX_PAUSE_BETWEEN_WORDS_HINT_MS)))
EOU_SENSITIVITY = os.getenv("YANDEX_EOU_SENSITIVITY", EOU_SENSITIVITY)
ENABLE_POSTPROCESS = os.getenv("STT_ENABLE_POSTPROCESS", "1") != "0"
TEXT_MODE = os.getenv("STT_TEXT_MODE", TEXT_MODE)
PUNCTUATION_LEVEL = os.getenv("STT_PUNCTUATION_LEVEL", PUNCTUATION_LEVEL)
TRUECASE_NAMES = os.getenv("STT_TRUECASE_NAMES", "1") != "0"
POSTPROCESS_ENGINE = os.getenv("STT_POSTPROCESS_ENGINE", POSTPROCESS_ENGINE)
HOST = os.getenv("HOST", HOST)
PORT = int(os.getenv("PORT", str(PORT)))

# ── STT usage analytics ──────────────────────────────────────────────────────
# Each completed dictation is optionally reported to a backend so per-user STT
# usage can be tracked. Best-effort: a failed report never affects recognition.
# Disabled unless both SHYMYR_STT_INTERNAL_SECRET and a user_id are present.
STT_ANALYTICS_URL = os.getenv("SHYMYR_BACKEND_URL", "http://backend:8787").rstrip("/") + "/internal/stt-usage"
STT_ANALYTICS_SECRET = os.getenv("SHYMYR_STT_INTERNAL_SECRET", "")
STT_ANALYTICS_TIMEOUT_SEC = float(os.getenv("SHYMYR_STT_ANALYTICS_TIMEOUT_SEC", "4"))


def report_stt_usage(user_id: str, chars: int, audio_ms: int) -> None:
    """Fire-and-forget POST of one STT session's usage to the backend.

    Runs on a daemon thread so it never blocks the websocket. Silently swallows
    all errors — analytics must never break transcription. Skips when
    unconfigured or there's nothing to attribute.
    """
    if not STT_ANALYTICS_SECRET or not user_id:
        return
    if chars <= 0 and audio_ms <= 0:
        return
    try:
        payload = json.dumps({"userId": user_id, "chars": int(chars), "audioMs": int(audio_ms)}).encode("utf-8")
        request = urllib.request.Request(
            STT_ANALYTICS_URL,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json", "x-stt-secret": STT_ANALYTICS_SECRET},
        )
        with urllib.request.urlopen(request, timeout=STT_ANALYTICS_TIMEOUT_SEC) as response:
            response.read()
    except Exception as exc:  # noqa: BLE001
        print(f"[STT-ANALYTICS] report failed: {exc}", flush=True)


KAZAKH_WORD_CORRECTIONS = {
    "аита": "айта",
    "аитам": "айтам",
    "аитасын": "айтасың",
    "аитшы": "айтшы",
    "алем": "әлем",
    "ангиме": "әңгіме",
    "асер": "әсер",
    "асерлі": "әсерлі",
    "баримиз": "бәріміз",
    "бари": "бәрі",
    "бир": "бір",
    "бугин": "бүгін",
    "бурын": "бұрын",
    "бул": "бұл",
    "был": "бұл",
    "гарыш": "ғарыш",
    "гасыр": "ғасыр",
    "гана": "ғана",
    "дауысты": "дауысты",
    "дурыс": "дұрыс",
    "жагдай": "жағдай",
    "жаксы": "жақсы",
    "жаксын": "жақсың",
    "жане": "және",
    "жаналык": "жаңалық",
    "жаны": "жаңы",
    "жумыста": "жұмыста",
    "жумыс": "жұмыс",
    "жур": "жүр",
    "журек": "жүрек",
    "журмін": "жүрмін",
    "журсын": "жүрсің",
    "жоқпа": "жоқ па",
    "казак": "қазақ",
    "казакстан": "қазақстан",
    "казакша": "қазақша",
    "казир": "қазір",
    "калай": "қалай",
    "калайсын": "қалайсың",
    "калайсыз": "қалайсыз",
    "каида": "қайда",
    "каидан": "қайдан",
    "каита": "қайта",
    "кандай": "қандай",
    "канша": "қанша",
    "карай": "қарай",
    "карап": "қарап",
    "каржы": "қаржы",
    "катты": "қатты",
    "кашан": "қашан",
    "кенес": "кеңес",
    "коп": "көп",
    "кор": "көр",
    "кордім": "көрдім",
    "корем": "көрем",
    "корсет": "көрсет",
    "куй": "күй",
    "кун": "күн",
    "кунде": "күнде",
    "куни": "күні",
    "кушти": "күшті",
    "кушты": "күшті",
    "маган": "маған",
    "манызды": "маңызды",
    "матин": "мәтін",
    "миндет": "міндет",
    "мумкин": "мүмкін",
    "неге": "неге",
    "омир": "өмір",
    "оте": "өте",
    "оз": "өз",
    "озим": "өзім",
    "озин": "өзің",
    "озиниз": "өзіңіз",
    "истеп": "істеп",
    "ойын": "ойын",
    "онер": "өнер",
    "оркен": "өркен",
    "рахмет": "рақмет",
    "салем": "сәлем",
    "саламатсыз": "сәлеметсіз",
    "салеметсиз": "сәлеметсіз",
    "сойле": "сөйле",
    "сойлем": "сөйлем",
    "соз": "сөз",
    "создик": "сөздік",
    "сонгы": "соңғы",
    "сурак": "сұрақ",
    "сура": "сұра",
    "суй": "сүй",
    "танертен": "таңертең",
    "танымады": "танымады",
    "тисти": "тиісті",
    "тусин": "түсін",
    "тусіндім": "түсіндім",
    "тында": "тыңда",
    "тур": "тұр",
    "турмын": "тұрмын",
    "турсын": "тұрсың",
    "улкен": "үлкен",
    "умытпа": "ұмытпа",
    "ушин": "үшін",
    "уй": "үй",
    "шыгар": "шығар",
    "шындык": "шындық",
    "ыстык": "ыстық",
    "эрине": "әрине",
}

PHRASE_CORRECTIONS = (
    (re.compile(r"\bсәлем\s+қалайсың\b", re.IGNORECASE), "сәлем, қалайсың"),
    (re.compile(r"\bсәлеметсіз\s+бе\b", re.IGNORECASE), "сәлеметсіз бе"),
    (re.compile(r"\bқалай\s+сын\b", re.IGNORECASE), "қалайсың"),
    (re.compile(r"\bқалай\s+сыз\b", re.IGNORECASE), "қалайсыз"),
    (re.compile(r"\bжоқ\s+па\b", re.IGNORECASE), "жоқ па"),
    (re.compile(r"\bбар\s+ма\b", re.IGNORECASE), "бар ма"),
    (re.compile(r"\bкерек\s+пе\b", re.IGNORECASE), "керек пе"),
    (re.compile(r"\bбола\s+ма\b", re.IGNORECASE), "бола ма"),
)

QUESTION_WORDS = {
    "кім",
    "не",
    "неге",
    "қалай",
    "қалайсың",
    "қалайсыз",
    "қандай",
    "қайда",
    "қайдан",
    "қашан",
    "қанша",
    "қайсы",
    "қайсысы",
}

QUESTION_PARTICLES = {"ма", "ме", "ба", "бе", "па", "пе", "ше"}
QUESTION_SUFFIX_PHRASES = {
    "ғой ма",
    "солай ма",
    "дұрыс па",
    "керек пе",
    "бола ма",
    "бар ма",
    "жоқ па",
}
TERMINAL_PUNCTUATION = ".!?"
COMMA_OPENERS = {
    "алло",
    "сәлем",
    "рақмет",
    "рахмет",
    "иә",
    "жоқ",
    "жақсы",
    "жарайды",
}
NORMAL_CONNECTIVES = {
    "бірақ",
    "алайда",
    "дегенмен",
    "сондықтан",
    "өйткені",
    "себебі",
}
AGGRESSIVE_CONNECTIVES = NORMAL_CONNECTIVES | {"сосын", "ал", "тағы"}
SOFT_SENTENCE_STARTERS = {
    "енді",
    "сосын",
    "кейін",
    "сондықтан",
    "бірақ",
    "жалпы",
}
KAZAKH_WORD_RE = r"[A-Za-zА-Яа-яЁёӘәІіҢңҒғҮүҰұҚқӨөҺһ]+"

PROPER_NAME_TRUECASE = {
    "айбек": "Айбек",
    "айдана": "Айдана",
    "айша": "Айша",
    "алихан": "Әлихан",
    "әлихан": "Әлихан",
    "алишер": "Алишер",
    "алмас": "Алмас",
    "амина": "Әмина",
    "әмина": "Әмина",
    "арман": "Арман",
    "аружан": "Аружан",
    "асқар": "Асқар",
    "аскар": "Асқар",
    "аян": "Аян",
    "бекзат": "Бекзат",
    "дамир": "Дамир",
    "данияр": "Данияр",
    "динара": "Динара",
    "дидар": "Дидар",
    "ерлан": "Ерлан",
    "еркебұлан": "Еркебұлан",
    "еркебулан": "Еркебұлан",
    "жансая": "Жансая",
    "жанар": "Жанар",
    "кәусар": "Кәусар",
    "каусар": "Кәусар",
    "мадина": "Мадина",
    "мадияр": "Мадияр",
    "мәди": "Мәди",
    "мади": "Мәди",
    "назерке": "Назерке",
    "нұрбек": "Нұрбек",
    "нурбек": "Нұрбек",
    "нұрлан": "Нұрлан",
    "нурлан": "Нұрлан",
    "нұрсұлтан": "Нұрсұлтан",
    "нурсултан": "Нұрсұлтан",
    "руслан": "Руслан",
    "сабина": "Сабина",
    "самат": "Самат",
    "санжар": "Санжар",
    "сұлтан": "Сұлтан",
    "султан": "Сұлтан",
    "томирис": "Томирис",
    "інжу": "Інжу",
    "инжу": "Інжу",
}

extra_names = os.getenv("STT_EXTRA_PROPER_NAMES", "")
for raw_name in extra_names.split(","):
    name = raw_name.strip()
    if name:
        PROPER_NAME_TRUECASE[name.lower()] = name[:1].upper() + name[1:]

SPOKEN_PUNCTUATION_PATTERNS = (
    (re.compile(r"\s*\b(үтір|запятая)\b\s*", re.IGNORECASE), ", "),
    (re.compile(r"\s*\b(нүкте|точка)\b\s*", re.IGNORECASE), ". "),
    (re.compile(r"\s*\b(сұрақ\s+белгісі|вопросительный\s+знак)\b\s*", re.IGNORECASE), "? "),
    (re.compile(r"\s*\b(леп\s+белгісі|восклицательный\s+знак)\b\s*", re.IGNORECASE), "! "),
    (re.compile(r"\s*\b(қос\s+нүкте|двоеточие)\b\s*", re.IGNORECASE), ": "),
    (re.compile(r"\s*\b(нүктелі\s+үтір|точка\s+с\s+запятой)\b\s*", re.IGNORECASE), "; "),
)

LINE_BREAK_PATTERNS = (
    (re.compile(r"\s*\b(жаңа\s+абзац|келесі\s+абзац|новый\s+абзац)\b\s*", re.IGNORECASE), "\n\n"),
    (re.compile(r"\s*\b(жаңа\s+жол|келесі\s+жол|новая\s+строка|следующая\s+строка)\b\s*", re.IGNORECASE), "\n"),
)

POEM_HINT_WORDS = {
    "өлең",
    "өлеңім",
    "шумақ",
    "шумағы",
    "тақпақ",
    "жыр",
    "қлең",
}


def eou_sensitivity_value(value: str):
    normalized = (value or "").strip().lower()
    if normalized == "high":
        return stt_pb2.DefaultEouClassifier.HIGH
    return stt_pb2.DefaultEouClassifier.DEFAULT


def restore_word_case(original: str, corrected: str) -> str:
    if not original:
        return corrected
    if original.isupper():
        return corrected.upper()
    if original[0].isupper():
        return corrected[:1].upper() + corrected[1:]
    return corrected


def correct_kazakh_letters(text: str) -> str:
    def replace_word(match: re.Match) -> str:
        original = match.group(0)
        corrected = KAZAKH_WORD_CORRECTIONS.get(original.lower())
        if corrected is None:
            return original
        return restore_word_case(original, corrected)

    text = re.sub(KAZAKH_WORD_RE, replace_word, text)
    for pattern, replacement in PHRASE_CORRECTIONS:
        text = pattern.sub(replacement, text)
    return text


def apply_spoken_controls(text: str) -> str:
    for pattern, replacement in LINE_BREAK_PATTERNS:
        text = pattern.sub(replacement, text)
    for pattern, replacement in SPOKEN_PUNCTUATION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def collapse_punctuation(text: str) -> str:
    text = re.sub(r"([,.!?;:])\1+", r"\1", text)
    text = re.sub(r"([!?])\.", r"\1", text)
    text = re.sub(r"\.([!?])", r"\1", text)
    text = re.sub(r",([.!?])", r"\1", text)
    return text


def normalize_spacing(text: str, preserve_newlines: bool = False) -> str:
    if preserve_newlines:
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
    else:
        text = re.sub(r"\s+", " ", text)
    text = text.strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:])(?=[^\s\n])", r"\1 ", text)
    if preserve_newlines:
        text = "\n".join(line.strip() for line in text.splitlines()).strip()
    return collapse_punctuation(text.strip())


YANDEX_WAKEWORD_RE = re.compile(
    r"\s*[сcСC]луш(?:ай|айте)\s*[,]?\s*[яaЯA]ндекс\s*[.,!?]?",
    flags=re.IGNORECASE,
)
ALICE_WAKEWORD_RE = re.compile(
    r"\s*\b(?:привет|эй|hey|hello)\s*[,]?\s*[аaАA]лис[аяеaяе]\s*[.,!?]?",
    flags=re.IGNORECASE,
)


def strip_wakewords(text: str) -> str:
    text = YANDEX_WAKEWORD_RE.sub(" ", text)
    text = ALICE_WAKEWORD_RE.sub(" ", text)
    return text


def apply_voice_text_formatting_fst(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"\b(<unk>|\[unk\]|unk)\b", "", text, flags=re.IGNORECASE)
    text = strip_wakewords(text)
    text = apply_spoken_controls(text)
    text = normalize_spacing(text, preserve_newlines=True)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:])(?=[^\s\n])", r"\1 ", text)
    text = strip_wakewords(text)
    return normalize_spacing(text, preserve_newlines=True)


def looks_like_question(text: str) -> bool:
    normalized = re.sub(r"[^\wәіңғүұқөһӘІҢҒҮҰҚӨҺ\s-]", " ", text.lower())
    words = [word for word in normalized.split() if word]
    if not words:
        return False
    if words[-1] in QUESTION_PARTICLES:
        return True
    if len(words) >= 2 and " ".join(words[-2:]) in QUESTION_SUFFIX_PHRASES:
        return True
    if words[0] in QUESTION_WORDS:
        return True
    if words[0] in COMMA_OPENERS and any(word in {"қалайсың", "қалайсыз"} for word in words[1:3]):
        return True
    if len(words) > 1 and words[0] in {"ал", "енді"} and words[1] in QUESTION_WORDS:
        return True
    return False


def capitalize_sentences(text: str, capitalize_after_newline: bool = True) -> str:
    chars = list(text)
    should_capitalize = True
    for index, char in enumerate(chars):
        if char.isalpha() and should_capitalize:
            chars[index] = char.upper()
            should_capitalize = False
        elif char in ".!?":
            should_capitalize = True
        elif char == "\n" and capitalize_after_newline:
            should_capitalize = True
        elif char.strip():
            should_capitalize = False
    return "".join(chars)


def truecase_proper_names(text: str, enabled: bool = True) -> str:
    if not enabled:
        return text

    def replace_word(match: re.Match) -> str:
        original = match.group(0)
        canonical = PROPER_NAME_TRUECASE.get(original.lower())
        if canonical is None:
            return original
        return canonical

    return re.sub(KAZAKH_WORD_RE, replace_word, text)


def looks_like_poem(text: str) -> bool:
    if "\n" in text:
        return True
    words = re.findall(KAZAKH_WORD_RE, text.lower())
    if any(word in POEM_HINT_WORDS for word in words):
        return True
    return False


def resolve_text_mode(text: str, text_mode: str) -> str:
    mode = normalized_choice(text_mode, {"auto", "message", "note", "poem"}, "auto")
    if mode != "auto":
        return mode
    return "poem" if looks_like_poem(text) else "message"


def format_poem_text(text: str, is_final: bool, truecase_names: bool) -> str:
    lines = [normalize_spacing(line, preserve_newlines=False) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    formatted_lines = []
    for index, line in enumerate(lines):
        line = truecase_proper_names(line, enabled=truecase_names)
        if index == 0:
            line = capitalize_sentences(line, capitalize_after_newline=False)
        if is_final and line.endswith(","):
            line = line[:-1]
        formatted_lines.append(line)
    return "\n".join(formatted_lines)


def apply_yandex_like_commas(text: str, punctuation_level: str) -> str:
    level = normalized_choice(punctuation_level, {"off", "light", "normal", "aggressive"}, "normal")
    if level == "off":
        return text

    opener_pattern = "|".join(re.escape(word) for word in sorted(COMMA_OPENERS, key=len, reverse=True))
    text = re.sub(rf"^({opener_pattern})\s+(?=\S)", r"\1, ", text, flags=re.IGNORECASE)
    text = re.sub(r"^(сәлеметсіз\s+бе)\s+(?=\S)", r"\1, ", text, flags=re.IGNORECASE)

    connectives = NORMAL_CONNECTIVES if level in {"light", "normal"} else AGGRESSIVE_CONNECTIVES
    for connective in sorted(connectives, key=len, reverse=True):
        text = re.sub(rf"\s+\b({re.escape(connective)})\b\s+", r", \1 ", text, flags=re.IGNORECASE)

    return normalize_spacing(text, preserve_newlines=True)


def apply_yandex_like_sentence_boundaries(text: str, punctuation_level: str) -> str:
    level = normalized_choice(punctuation_level, {"off", "light", "normal", "aggressive"}, "normal")
    if level not in {"normal", "aggressive"}:
        return text

    words = re.findall(KAZAKH_WORD_RE, text.lower())
    if len(words) < 16:
        return text

    for starter in SOFT_SENTENCE_STARTERS:
        pattern = rf"(?<![,.!?;:])\s+\b({re.escape(starter)})\b\s+"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match and match.start() > 40:
            return text[: match.start()].rstrip() + ". " + capitalize_sentences(text[match.start() :].lstrip())
    return text


def apply_smart_punctuation(
    text: str,
    is_final: bool,
    text_mode: str = TEXT_MODE,
    punctuation_level: str = PUNCTUATION_LEVEL,
    truecase_names: bool = TRUECASE_NAMES,
) -> str:
    text = normalize_spacing(text, preserve_newlines=True)
    if not text:
        return text

    mode = resolve_text_mode(text, text_mode)
    level = normalized_choice(punctuation_level, {"off", "light", "normal", "aggressive"}, "normal")

    if mode == "poem":
        return format_poem_text(text, is_final=is_final, truecase_names=truecase_names)

    text = truecase_proper_names(text, enabled=truecase_names)

    if level == "off":
        return capitalize_sentences(text)

    text = apply_yandex_like_commas(text, level)
    if is_final:
        text = apply_yandex_like_sentence_boundaries(text, level)

    if is_final and text[-1] not in TERMINAL_PUNCTUATION:
        if looks_like_question(text):
            text += "?"
        elif level in {"normal", "aggressive"}:
            text += "."

    return capitalize_sentences(text)


def apply_yandex_like_postprocess(
    text: str,
    is_final: bool,
    text_mode: str,
    punctuation_level: str,
    truecase_names: bool,
) -> str:
    text = apply_voice_text_formatting_fst(text)
    if not text:
        return text
    text = correct_kazakh_letters(text)
    text = apply_smart_punctuation(
        text,
        is_final=is_final,
        text_mode=text_mode,
        punctuation_level=punctuation_level,
        truecase_names=truecase_names,
    )
    return normalize_spacing(text, preserve_newlines=True)


def postprocess_speech_text(
    text: str,
    is_final: bool,
    text_mode: str = TEXT_MODE,
    punctuation_level: str = PUNCTUATION_LEVEL,
    truecase_names: bool = TRUECASE_NAMES,
    postprocess_engine: str = POSTPROCESS_ENGINE,
) -> str:
    """Deterministic, local-only text cleanup. No network, no LLM.

    Engines:
      - "yandex_like" (default): full FST-style normalization, Kazakh letter
        repair, smart punctuation and casing.
      - "legacy": lighter cleanup (spoken controls + letter repair + smart
        punctuation) kept for backwards compatibility.
    Set STT_ENABLE_POSTPROCESS=0 (or postprocess_engine=off via env) to return
    the raw recognizer text untouched.
    """
    if not ENABLE_POSTPROCESS:
        return text
    engine = normalized_choice(postprocess_engine, {"legacy", "yandex_like"}, "yandex_like")
    if engine == "yandex_like":
        return apply_yandex_like_postprocess(
            text,
            is_final=is_final,
            text_mode=text_mode,
            punctuation_level=punctuation_level,
            truecase_names=truecase_names,
        )

    text = apply_spoken_controls(text)
    text = normalize_spacing(text, preserve_newlines=True)
    if not text:
        return text
    text = correct_kazakh_letters(text)
    return apply_smart_punctuation(
        text,
        is_final=is_final,
        text_mode=text_mode,
        punctuation_level=punctuation_level,
        truecase_names=truecase_names,
    )


def recognition_options(
    sample_rate: int,
    language_code: str,
    model: str,
    max_pause_between_words_hint_ms: int,
    eou_sensitivity: str,
) -> stt_pb2.StreamingOptions:
    return stt_pb2.StreamingOptions(
        recognition_model=stt_pb2.RecognitionModelOptions(
            model=model,
            audio_format=stt_pb2.AudioFormatOptions(
                raw_audio=stt_pb2.RawAudio(
                    audio_encoding=stt_pb2.RawAudio.LINEAR16_PCM,
                    sample_rate_hertz=sample_rate,
                    audio_channel_count=1,
                )
            ),
            text_normalization=stt_pb2.TextNormalizationOptions(
                text_normalization=stt_pb2.TextNormalizationOptions.TEXT_NORMALIZATION_ENABLED,
                profanity_filter=False,
                literature_text=False,
            ),
            language_restriction=stt_pb2.LanguageRestrictionOptions(
                restriction_type=stt_pb2.LanguageRestrictionOptions.WHITELIST,
                language_code=[language_code],
            ),
            audio_processing_type=stt_pb2.RecognitionModelOptions.REAL_TIME,
        ),
        eou_classifier=stt_pb2.EouClassifierOptions(
            default_classifier=stt_pb2.DefaultEouClassifier(
                type=eou_sensitivity_value(eou_sensitivity),
                max_pause_between_words_hint_ms=max_pause_between_words_hint_ms,
            )
        ),
    )


def request_iterator(
    audio_queue: "queue.Queue[bytes | None]",
    sample_rate: int,
    language_code: str,
    model: str,
    max_pause_between_words_hint_ms: int,
    eou_sensitivity: str,
):
    yield stt_pb2.StreamingRequest(
        session_options=recognition_options(
            sample_rate,
            language_code,
            model,
            max_pause_between_words_hint_ms,
            eou_sensitivity,
        )
    )
    while True:
        chunk = audio_queue.get()
        if chunk is None:
            break
        if chunk:
            yield stt_pb2.StreamingRequest(chunk=stt_pb2.AudioChunk(data=chunk))


def best_text(alternatives):
    if not alternatives:
        return ""
    return alternatives[0].text or ""


async def send_json(websocket, payload):
    await websocket.send(json.dumps(payload, ensure_ascii=False))


def websocket_query(websocket):
    path = getattr(websocket, "path", "") or ""
    request = getattr(websocket, "request", None)
    if request is not None:
        path = getattr(request, "path", path) or path
    return parse_qs(urlparse(path).query)


def first_query_value(query, key, default):
    value = query.get(key, [default])[0]
    return value if value not in (None, "") else default


def normalized_choice(value: str, allowed: set[str], fallback: str) -> str:
    normalized = (value or "").strip().lower()
    return normalized if normalized in allowed else fallback


def enqueue_audio(audio_queue: "queue.Queue[bytes | None]", chunk: bytes | None):
    try:
        audio_queue.put_nowait(chunk)
    except queue.Full:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            pass
        audio_queue.put_nowait(chunk)


async def handle_client(websocket):
    if not YANDEX_API_KEY:
        await send_json(websocket, {"type": "error", "error": "YANDEX_SPEECHKIT_API_KEY is not configured"})
        return

    query = websocket_query(websocket)
    loop = asyncio.get_running_loop()
    audio_queue: "queue.Queue[bytes | None]" = queue.Queue(maxsize=320)
    closed = threading.Event()
    sample_rate = int(first_query_value(query, "sample_rate", SAMPLE_RATE))
    language_code = first_query_value(query, "language_code", LANGUAGE_CODE)
    model = first_query_value(query, "model", RECOGNITION_MODEL)
    max_pause_between_words_hint_ms = int(
        first_query_value(query, "max_pause_between_words_hint_ms", MAX_PAUSE_BETWEEN_WORDS_HINT_MS)
    )
    eou_sensitivity = first_query_value(query, "eou_sensitivity", EOU_SENSITIVITY)
    text_mode = normalized_choice(first_query_value(query, "text_mode", TEXT_MODE), {"auto", "message", "note", "poem"}, TEXT_MODE)
    punctuation_level = normalized_choice(
        first_query_value(query, "punctuation_level", PUNCTUATION_LEVEL),
        {"off", "light", "normal", "aggressive"},
        PUNCTUATION_LEVEL,
    )
    truecase_names = first_query_value(query, "truecase_names", "1" if TRUECASE_NAMES else "0") != "0"
    postprocess_engine = normalized_choice(
        first_query_value(query, "postprocess_engine", POSTPROCESS_ENGINE),
        {"legacy", "yandex_like"},
        POSTPROCESS_ENGINE,
    )
    # Who is dictating — used only for usage analytics (attribution). Empty for
    # anonymous clients; such sessions are not attributed to any user.
    user_id = first_query_value(query, "user_id", "").strip()[:80]
    # Usage counters for analytics: total PCM bytes received (→ audio seconds)
    # and the final recognized char count (set by emit_single_committed below).
    total_audio_bytes = 0
    session_stats = {"chars": 0}
    print(
        f"[SESSION] new client: lang={language_code} engine={postprocess_engine} "
        f"text_mode={text_mode} pl={punctuation_level} user={user_id or '-'}",
        flush=True,
    )

    async def emit(payload):
        if closed.is_set():
            return
        try:
            await send_json(websocket, payload)
        except websockets.exceptions.ConnectionClosed:
            closed.set()

    def recognize_worker():
        try:
            credentials = grpc.ssl_channel_credentials()
            channel = grpc.secure_channel(YANDEX_ENDPOINT, credentials)
            stub = stt_service_pb2_grpc.RecognizerStub(channel)
            responses = stub.RecognizeStreaming(
                request_iterator(
                    audio_queue,
                    sample_rate,
                    language_code,
                    model,
                    max_pause_between_words_hint_ms,
                    eou_sensitivity,
                ),
                metadata=(("authorization", f"Api-Key {YANDEX_API_KEY}"),),
            )
            asyncio.run_coroutine_threadsafe(
                emit(
                    {
                        "type": "session_started",
                        "language_code": language_code,
                        "model": model,
                        "max_pause_between_words_hint_ms": max_pause_between_words_hint_ms,
                        "eou_sensitivity": eou_sensitivity,
                        "postprocess": ENABLE_POSTPROCESS,
                        "text_mode": text_mode,
                        "punctuation_level": punctuation_level,
                        "truecase_names": truecase_names,
                        "postprocess_engine": postprocess_engine,
                    }
                ),
                loop,
            )
            accumulated_segments: list[str] = []
            refinement_full_text: str | None = None

            def emit_single_committed():
                if refinement_full_text:
                    full_text = refinement_full_text
                elif accumulated_segments:
                    full_text = " ".join(accumulated_segments)
                else:
                    return
                full_text = strip_wakewords(full_text).strip()
                if not full_text:
                    return
                processed_text = postprocess_speech_text(
                    full_text,
                    is_final=True,
                    text_mode=text_mode,
                    punctuation_level=punctuation_level,
                    truecase_names=truecase_names,
                    postprocess_engine=postprocess_engine,
                )
                if not processed_text:
                    return
                processed_text = strip_wakewords(processed_text).strip()
                if not processed_text:
                    return
                session_stats["chars"] = len(processed_text)
                asyncio.run_coroutine_threadsafe(
                    emit({"type": "committed", "text": processed_text}),
                    loop,
                )

            for response in responses:
                event_type = response.WhichOneof("Event")
                if event_type == "partial":
                    text = best_text(response.partial.alternatives)
                    text = strip_wakewords(text).strip()
                    if text:
                        processed = postprocess_speech_text(
                            text,
                            is_final=False,
                            text_mode=text_mode,
                            punctuation_level="light" if punctuation_level != "off" else "off",
                            truecase_names=truecase_names,
                            postprocess_engine=postprocess_engine,
                        )
                        processed = strip_wakewords(processed).strip()
                        if processed:
                            asyncio.run_coroutine_threadsafe(
                                emit({"type": "partial", "text": processed}),
                                loop,
                            )
                elif event_type == "final":
                    text = best_text(response.final.alternatives)
                    text = strip_wakewords(text).strip()
                    if text:
                        accumulated_segments.append(text)
                elif event_type == "final_refinement":
                    text = best_text(response.final_refinement.normalized_text.alternatives)
                    text = strip_wakewords(text).strip()
                    if text:
                        refinement_full_text = text
            emit_single_committed()
        except Exception as exc:
            asyncio.run_coroutine_threadsafe(emit({"type": "error", "error": str(exc)}), loop)
        finally:
            future = asyncio.run_coroutine_threadsafe(emit({"type": "closed"}), loop)
            try:
                future.result(timeout=2)
            except Exception:
                pass
            closed.set()

    worker = threading.Thread(target=recognize_worker, daemon=True)
    worker.start()

    wait_for_final = False
    try:
        async for raw_message in websocket:
            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError:
                continue

            message_type = message.get("type")
            if message_type == "commit":
                wait_for_final = True
                enqueue_audio(audio_queue, None)
                break
            if message_type == "cancel":
                print("[SESSION] client sent cancel — closing cleanly", flush=True)
                wait_for_final = False
                enqueue_audio(audio_queue, None)
                break
            if message_type != "audio":
                continue

            sample_rate = int(message.get("sample_rate") or sample_rate)
            encoded = message.get("audio_base_64") or ""
            if not encoded:
                continue
            try:
                chunk = base64.b64decode(encoded)
            except Exception:
                continue
            total_audio_bytes += len(chunk)
            enqueue_audio(audio_queue, chunk)
    except (ConnectionResetError, websockets.exceptions.ConnectionClosed) as exc:
        print(f"[SESSION] client disconnected ({type(exc).__name__})", flush=True)
    finally:
        enqueue_audio(audio_queue, None)
        if wait_for_final:
            await asyncio.to_thread(worker.join, 20)
        closed.set()
        # STT usage analytics — best-effort, off the event loop. 16-bit mono PCM,
        # so seconds = bytes / 2 / sample_rate. Reports even cancelled sessions
        # (audio was still consumed); the backend ignores empty attributions.
        if user_id and (total_audio_bytes > 0 or session_stats["chars"] > 0):
            audio_ms = int((total_audio_bytes / 2) / max(1, sample_rate) * 1000)
            threading.Thread(
                target=report_stt_usage,
                args=(user_id, session_stats["chars"], audio_ms),
                daemon=True,
            ).start()


async def main():
    async with websockets.serve(handle_client, HOST, PORT, max_size=2 * 1024 * 1024):
        print(f"Shymyr STT (pure) listening on ws://{HOST}:{PORT}", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        signal.raise_signal(signal.SIGTERM)
