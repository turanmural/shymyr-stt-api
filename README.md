# Shymyr STT API

Real-time **speech-to-text** over a WebSocket. Streams raw microphone audio to
Yandex SpeechKit v3 and streams back recognized text (partial + final).

This is the **pure STT** build: there is **no LLM** anywhere in the pipeline.
The only text cleanup is deterministic, local, rule-based post-processing
(punctuation, casing, Kazakh letter repair) — it makes zero external calls and
can be turned off entirely.

- **Transport:** WebSocket (client streams audio, server streams text)
- **Audio in:** 16-bit mono PCM (LINEAR16), base64-encoded per chunk
- **Text out:** JSON events (`partial`, `committed`, …)
- **Default language:** `kk-KZ` (Kazakh), configurable per connection
- **Default port:** `8789`

---

## 0. Quick start — hosted endpoint

A ready-to-use hosted instance is available for integration partners. No setup,
no API key on your side — just open a WebSocket and stream audio:

```
wss://api.shymyr-ai.kz/stt-stream
```

Example:

```
wss://api.shymyr-ai.kz/stt-stream?language_code=kk-KZ&sample_rate=16000&punctuation_level=normal
```

Send 16 kHz mono PCM16 audio chunks and read back `partial` / `committed` text
events (full protocol in §2). This is the fastest way to test on a device.

> Prefer to run it yourself? See §5 to self-host with your own Yandex
> SpeechKit key. The hosted endpoint is intended for evaluation and partner
> integration; contact us for production rate limits and an access key.

---

## 1. Endpoint

```
ws://<host>:8789/            (direct)
wss://<host>/<path>          (behind a TLS reverse proxy)
```

Recognition parameters are passed as **query-string** values on the WebSocket
URL. Everything is optional except a configured `YANDEX_SPEECHKIT_API_KEY` on
the server.

```
ws://localhost:8789/?language_code=kk-KZ&sample_rate=16000&punctuation_level=normal
```

### Query parameters

| Param                            | Type   | Default       | Description |
|----------------------------------|--------|---------------|-------------|
| `language_code`                  | string | `kk-KZ`       | BCP-47 language (e.g. `kk-KZ`, `ru-RU`, `en-US`). |
| `sample_rate`                    | int    | `16000`       | Input PCM sample rate in Hz. Must match your audio. |
| `model`                          | string | `general`     | Yandex recognition model. |
| `max_pause_between_words_hint_ms`| int    | `2400`        | End-of-utterance pause hint (ms). |
| `eou_sensitivity`                | enum   | `default`     | `default` or `high`. Higher = commits sooner. |
| `postprocess_engine`             | enum   | `yandex_like` | `yandex_like` or `legacy`. |
| `text_mode`                      | enum   | `auto`        | `auto`, `message`, `note`, `poem`. `poem` preserves line breaks. |
| `punctuation_level`              | enum   | `light`       | `off`, `light`, `normal`, `aggressive`. |
| `truecase_names`                 | bool   | `1`           | `1`/`0` — capitalize known proper names. |
| `user_id`                        | string | *(empty)*     | Optional opaque id, used only for usage analytics attribution. |

> To get the **raw recognizer output** with no cleanup, either set
> `punctuation_level=off` (keeps casing/letter repair) or set the server env
> `STT_ENABLE_POSTPROCESS=0` (returns text exactly as Yandex produced it).

---

## 2. Protocol

The client opens the socket, streams audio messages, then sends `commit` to
finish. The server replies with a `session_started` event, then zero or more
`partial` events, then exactly one `committed` event with the final text, then
`closed`.

### 2.1 Client → Server messages (JSON text frames)

**Audio chunk** — send continuously as you capture audio:

```json
{ "type": "audio", "audio_base_64": "<base64 PCM16 mono>", "sample_rate": 16000 }
```

**Commit** — you are done speaking; flush and return the final transcript:

```json
{ "type": "commit" }
```

**Cancel** — abandon the session, no final transcript needed:

```json
{ "type": "cancel" }
```

`sample_rate` on an `audio` message is optional; if omitted the query-string /
default value is used. Keep it consistent for the whole session.

### 2.2 Server → Client events (JSON text frames)

| `type`            | Payload                        | Meaning |
|-------------------|--------------------------------|---------|
| `session_started` | echoes the resolved settings   | Recognition stream is open. |
| `partial`         | `{ "text": "..." }`            | Interim hypothesis, will change. |
| `committed`       | `{ "text": "..." }`            | Final, post-processed transcript. Emitted once. |
| `closed`          | *(none)*                       | Server is closing the socket. |
| `error`           | `{ "error": "..." }`           | Something failed (e.g. missing API key). |

`session_started` example:

```json
{
  "type": "session_started",
  "language_code": "kk-KZ",
  "model": "general",
  "max_pause_between_words_hint_ms": 2400,
  "eou_sensitivity": "default",
  "postprocess": true,
  "text_mode": "auto",
  "punctuation_level": "light",
  "truecase_names": true,
  "postprocess_engine": "yandex_like"
}
```

### 2.3 Typical event sequence

```
→ (connect)
← session_started
→ audio, audio, audio, …
← partial "сәлем"
← partial "сәлем қалай"
→ commit
← committed "Сәлем, қалайсың?"
← closed
```

---

## 3. Audio format

- **Encoding:** LINEAR16 (signed 16-bit little-endian PCM)
- **Channels:** mono (1)
- **Sample rate:** 16000 Hz recommended (must equal `sample_rate`)
- **Chunking:** ~40–200 ms per chunk works well (e.g. 3200 bytes = 100 ms @ 16 kHz)

Convert a WAV file to the right raw PCM with ffmpeg:

```bash
ffmpeg -i input.wav -ac 1 -ar 16000 -f s16le -acodec pcm_s16le output.pcm
```

---

## 4. Client examples

### 4.1 Python

```python
import asyncio, base64, json, websockets

URI = "ws://localhost:8789/?language_code=kk-KZ&punctuation_level=normal"

async def transcribe(pcm_path: str):
    async with websockets.connect(URI, max_size=2 * 1024 * 1024) as ws:
        async def sender():
            with open(pcm_path, "rb") as f:
                while chunk := f.read(3200):           # 100 ms @ 16 kHz mono
                    await ws.send(json.dumps({
                        "type": "audio",
                        "audio_base_64": base64.b64encode(chunk).decode(),
                        "sample_rate": 16000,
                    }))
                    await asyncio.sleep(0.1)            # pace ~ realtime
            await ws.send(json.dumps({"type": "commit"}))

        send_task = asyncio.create_task(sender())
        async for raw in ws:
            evt = json.loads(raw)
            if evt["type"] == "partial":
                print("…", evt["text"])
            elif evt["type"] == "committed":
                print("FINAL:", evt["text"])
            elif evt["type"] in ("closed", "error"):
                break
        await send_task

asyncio.run(transcribe("output.pcm"))
```

### 4.2 Browser / JavaScript (live microphone)

```js
const ws = new WebSocket(
  "wss://your-host/stt/?language_code=kk-KZ&punctuation_level=normal"
);

ws.onmessage = (e) => {
  const msg = JSON.parse(e.data);
  if (msg.type === "partial")   showInterim(msg.text);
  if (msg.type === "committed") showFinal(msg.text);
};

// Feed 16 kHz mono PCM16 chunks from the Web Audio API / AudioWorklet:
function sendChunk(pcmInt16 /* Int16Array */) {
  const bytes = new Uint8Array(pcmInt16.buffer);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  ws.send(JSON.stringify({
    type: "audio",
    audio_base_64: btoa(bin),
    sample_rate: 16000,
  }));
}

function finish() { ws.send(JSON.stringify({ type: "commit" })); }
```

---

## 5. Run it

### Local (Python 3.10+)

```bash
cd stt-api
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then set YANDEX_SPEECHKIT_API_KEY
python server.py            # → ws://0.0.0.0:8789
```

### Docker

```bash
docker build -t shymyr-stt-api .
docker run --rm -p 8789:8789 --env-file .env shymyr-stt-api
```

### Behind TLS (recommended for production)

Terminate TLS at a reverse proxy (Caddy/Nginx) and proxy a public path to
`127.0.0.1:8789`. Example Caddy snippet:

```
your-host {
  handle_path /stt/* {
    reverse_proxy 127.0.0.1:8789
  }
}
```

Clients then connect to `wss://your-host/stt/?...`.

---

## 6. Configuration (env)

All recognition defaults can be set via environment (see `.env.example`) and
overridden per-connection via query string.

| Env var                         | Default                          | Notes |
|---------------------------------|----------------------------------|-------|
| `YANDEX_SPEECHKIT_API_KEY`      | *(required)*                     | Yandex SpeechKit API key. |
| `YANDEX_SPEECHKIT_ENDPOINT`     | `stt.api.ml.yandexcloud.kz:443`  | gRPC endpoint. |
| `YANDEX_SPEECHKIT_LANGUAGE`     | `kk-KZ`                          | Default language. |
| `YANDEX_SPEECHKIT_SAMPLE_RATE`  | `16000`                          | Default sample rate. |
| `YANDEX_SPEECHKIT_MODEL`        | `general`                        | Default model. |
| `YANDEX_EOU_MAX_PAUSE_MS`       | `2400`                           | End-of-utterance pause hint. |
| `YANDEX_EOU_SENSITIVITY`        | `default`                        | `default` or `high`. |
| `STT_ENABLE_POSTPROCESS`        | `1`                              | `0` = return raw recognizer text. |
| `STT_POSTPROCESS_ENGINE`        | `yandex_like`                    | `yandex_like` or `legacy`. |
| `STT_TEXT_MODE`                 | `auto`                           | `auto`/`message`/`note`/`poem`. |
| `STT_PUNCTUATION_LEVEL`         | `light`                          | `off`/`light`/`normal`/`aggressive`. |
| `STT_TRUECASE_NAMES`            | `1`                              | Capitalize known proper names. |
| `STT_EXTRA_PROPER_NAMES`        | *(empty)*                        | Comma-separated extra names to truecase. |
| `HOST` / `PORT`                 | `0.0.0.0` / `8789`               | Bind address. |
| `SHYMYR_STT_INTERNAL_SECRET`    | *(empty)*                        | If set + `user_id` given, POST usage to backend. |

---

## 7. Notes & limits

- **One transcript per connection.** The socket handles a single dictation
  turn: connect → stream → `commit` → `committed` → `closed`. Open a new socket
  for the next utterance.
- **Max frame size:** 2 MB per WebSocket message.
- **No LLM.** Post-processing is pure rules and runs locally; it never sends
  your audio or text to any third-party model. Recognition itself is performed
  by Yandex SpeechKit.
- **Errors** arrive as `{ "type": "error", "error": "<message>" }`. A missing
  `YANDEX_SPEECHKIT_API_KEY` is reported immediately on connect.
