# Live meeting notes

Aavaaz captures a meeting from Chrome or Brave on the desktop and writes shared notes and a transcript while the call runs. It captures the active tab, so use the meeting's web client: Google Meet, Dialpad, Teams, or Zoom in the browser.

One person, the organizer, runs the browser extension. Everyone else reads the notes through an attendee link.

## Quick start

With `uv` and Ollama installed, from the repository root:

```bash
python3 scripts/run_meetings.py
```

It stops with install instructions if `uv` or Ollama is missing, or if Fedora's Ollama lacks `ollama-vulkan`. It installs Aavaaz into `.venv-meetings`, starts Ollama on the discrete GPU unless Ollama is already running, pulls the notes model, warns if the model isn't on the GPU, starts the service, and prints a sign-in link. Ctrl+C stops everything it started. `--organizer NAME` sets who owns the meetings, `local-organizer` by default. `--language en` (or your language code) fixes the transcript language, which Whisper otherwise guesses from the first seconds of each meeting. Then [load the extension](#5-load-the-extension) and [pair it](#6-pair-the-extension). The steps below do the same by hand.

To try it alone, open a YouTube video of someone talking, play it, and [start notes](#7-take-notes) in that tab.

## 1. Install

From the repository root:

```bash
uv venv --python 3.13 .venv-meetings
uv pip install --python .venv-meetings/bin/python -e '.[whisper,sdk]'
```

The `whisper` extra includes the CUDA 12 libraries for an NVIDIA GPU, and Aavaaz loads them itself, so `LD_LIBRARY_PATH` needs no changes. On a machine without an NVIDIA GPU, install `.[whisper-cpu,sdk]` instead.

## 2. Set up the notes model

The notes model is any OpenAI-compatible chat-completions endpoint that supports JSON object output. These steps use [Ollama](https://docs.ollama.com/linux) with Qwen3 4B:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Ollama has to run on the GPU. On the CPU a long notes request can exceed the 300 second timeout, and the notes page then shows "Notes generation failed". After the first notes request, check:

```bash
ollama ps
```

`PROCESSOR` must show `100% GPU`. Fedora's `ollama` package ships only CPU backends. Add the Vulkan backend, which works with the NVIDIA driver:

```bash
sudo dnf install ollama-vulkan
```

Then stop the running `ollama serve` and start it again. On a laptop that also has an integrated GPU, limit Ollama to the NVIDIA card, which is Vulkan device `1` when `vulkaninfo --summary` lists it second:

```bash
GGML_VK_VISIBLE_DEVICES=1 ollama serve
```

Its startup log names the card it uses in the `inference compute` line.

The `CONTEXT` column in `ollama ps` is the model's context window in tokens. Each notes request sends up to `AAVAAZ_MEETINGS_LLM_INPUT_CHARS` characters of transcript, 48,000 by default, which is about 12,000 tokens. Ollama silently drops input that doesn't fit, so with a 4096-token context set it to `12000`. Longer meetings then go out in several requests.

## 3. Start Aavaaz

```bash
export AAVAAZ_MEETINGS_LLM_URL=http://127.0.0.1:11434/v1
export AAVAAZ_MEETINGS_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
export AAVAAZ_MEETINGS_LLM_INPUT_CHARS=12000
export AAVAAZ_MEETINGS_REFRESH_SECONDS=10
.venv-meetings/bin/aavaaz meetings
```

This serves the notes at `http://localhost:8002` and starts a transcription server on `127.0.0.1:9090` with Whisper `small`. Choose another model with `--model`. `tiny` is faster but often mishears words. Whisper guesses the language from the first seconds of each meeting and keeps it, so set `--language en` (or your language code) if your meetings are in one language. Ctrl+C stops both. Port 9090 must be free, so stop any `aavaaz serve` you already have running.

## 4. Sign in

In a second terminal, in the same directory and with the same `AAVAAZ_MEETINGS_*` exports:

```bash
.venv-meetings/bin/aavaaz meetings-sign-in-link alice
```

Open the printed link. It works once within 24 hours, and the sign-in lasts 8 hours. Meetings belong to the name you give, so use the same name every time.

Open the service at the address the link uses, `localhost` by default. On `http://127.0.0.1:8002` every button fails with "Open Aavaaz at http://localhost:8002".

## 5. Load the extension

1. Open `brave://extensions` or `chrome://extensions` and turn on **Developer mode** in the top right.
2. Select **Load unpacked** and pick `aavaaz/meetings/extension` in the repository. On another machine, use **Download browser extension** on the meetings page, unzip the file, and pick the folder that contains `manifest.json`.
3. The extension button is a teal "A" next to the address bar. If you can't see it, pin it from the puzzle-piece menu.

After pulling new code, select the reload arrow on the extension's card.

## 6. Pair the extension

1. On the meetings page, select **Create pairing code**. The code expires after 5 minutes.
2. Select the teal "A", then **Settings**. Enter the Aavaaz address, `http://localhost:8002`, not the meeting link. Paste the code and select **Pair with Aavaaz**.
3. Select **Enable microphone** and allow access.

The pairing lasts 30 days.

## 7. Take notes

1. Join the meeting in a browser tab. In that tab, select the teal "A" and then **Start notes**. While a capture runs, the button shows a red **REC** badge.
2. The notes page opens in a new tab. It shows the summary, decisions, action items and open questions, with the transcript below them. Both update every few seconds while people talk.
3. **Mute notes mic** leaves your microphone out of the notes without muting you in the meeting.
4. To share the notes, select **Create attendee link** on the notes page, copy the link, and paste it into the meeting chat. Anyone with the link can read the notes and the transcript for 30 days. **Revoke attendee links** removes access for everyone who used one.
5. To finish, select **Stop** in the extension, or **Stop meeting** on the notes page. The final recap follows within a minute. Closing the meeting tab also stops the capture cleanly.

**Your meetings** on the home page lists every meeting, newest first, with **Stop** while it's live and **Delete** afterwards. **Open notes** in the extension goes back to the current meeting.

## Limits

| What | Limit |
| --- | --- |
| Capture length | 12 hours with the built-in transcription server. A separate server uses its `--max-connection-time`, 10 minutes by default. |
| Captures at once | 4. A fifth gets "Aavaaz is busy". |
| Draft notes | Every `AAVAAZ_MEETINGS_REFRESH_SECONDS`, 45 by default. |
| Sign-in link | One use, 24 hours. The sign-in lasts 8 hours. |
| Pairing code | 5 minutes. The pairing lasts 30 days. |
| Attendee link | 30 days, or until revoked. |

A capture never restarts itself. Start notes again to begin a new meeting.

A meeting listed as **finished** was stopped. **Ended early** means something else ended it: the capture time limit, a disconnected microphone, a closed connection, or a restart of the service. The notes page shows the reason, and its notes cover the audio received up to then. A capture that ends early before anyone speaks is deleted.

## Run it for a group on an intranet server

Run `aavaaz meetings` on the server behind a reverse proxy that serves HTTPS with your internal certificate and forwards the `/capture` WebSocket. Browsers send the sign-in and attendee cookies only over HTTPS. Then set:

| Setting | Purpose |
| --- | --- |
| `AAVAAZ_MEETINGS_PUBLIC_URL` | The HTTPS address people open. Defaults to `http://localhost:8002`. |
| `AAVAAZ_MEETINGS_DB` | Database path, `aavaaz-meetings.sqlite3` by default. It holds transcripts, notes and access links, so include it in backups and retention policies. Run one meetings process per database. |
| `AAVAAZ_MEETINGS_LLM_KEY` | Notes model API key, if it needs one. It stays on the server. |
| `AAVAAZ_MEETINGS_TRANSCRIBER_URL` | An existing transcription server to use instead of the built-in one. If that server has `AAVAAZ_JWT_SECRET` set, set the same secret for the meetings service. |
| `AAVAAZ_MEETINGS_DASHBOARD_URL` | Dashboard address, for organizers who sign in through the dashboard instead of a link. Build the dashboard with `NEXT_PUBLIC_MEETINGS_URL` set to the meetings address, and configure token checks as in [OIDC provider setup](KEYCLOAK_SSO.md) or with `AAVAAZ_JWT_SECRET`. |

The operator runs `aavaaz meetings-sign-in-link NAME` on the server, with the same environment, and sends each organizer their link. Organizers pair their extension with the HTTPS address.

## Share it over a tailnet

On a Tailscale or Headscale network, other people can reach the service over plain HTTP at your tailnet IP address, because WireGuard encrypts tailnet traffic. Start it on the address that `tailscale ip -4` prints:

```bash
python3 scripts/run_meetings.py --host 100.64.0.110
```

The service then answers only on that address, so open it there on your own machine too and pair your extension with `http://100.64.0.110:8002`. To print a sign-in link for another organizer, in a second terminal:

```bash
export AAVAAZ_MEETINGS_PUBLIC_URL=http://100.64.0.110:8002
export AAVAAZ_MEETINGS_LLM_URL=http://127.0.0.1:11434/v1
export AAVAAZ_MEETINGS_LLM_MODEL=qwen3:4b-instruct-2507-q4_K_M
.venv-meetings/bin/aavaaz meetings-sign-in-link bob
```

They download the extension from the meetings page, load it, and pair it with the same address. Their sign-in lasts 8 hours, then they need a new link.

## Known gaps

- The HTTPS reverse proxy setup above is untested.
- `aavaaz serve` binds its REST and metrics listeners to `0.0.0.0` even when `--host` is set. The fix is merged in [WhisperLive #583](https://github.com/collabora/WhisperLive/pull/583) and reaches Aavaaz with the next whisper-live release and a pin bump in `pyproject.toml`.
- Pairing has no one-click option. Organizers paste a code from the meetings page into the extension every 30 days.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Notes generation failed" | Check `ollama ps`. The model is on the CPU, see step 2. Live notes try again at the next refresh. After the meeting, select **Retry recap** on the notes page. |
| No **Start notes** in the popup | The extension isn't paired, see step 6. |
| Pairing fails | The address field has the meeting link in it. Enter only the Aavaaz address. |
| "The transcription server is not running" | Port 9090 was taken when `aavaaz meetings` started, or the model is still loading. Check the terminal output. |
| Every button fails on the page | You opened `127.0.0.1` instead of `localhost`, see step 4. |
| The notes page asks you to sign in | The 8-hour sign-in expired. Print a new link. |
| The whole transcript is in the wrong language | Whisper guessed it from the first seconds. Start with `--language` and your language code. |
| Transcript words are wrong | Start with a larger `--model`, such as `small` or `medium`. |

To follow the transcript in a terminal instead of the browser:

```bash
watch -n 2 "sqlite3 -readonly aavaaz-meetings.sqlite3 \"select printf('%6.1f  %s', start, text) from segments where meeting=(select id from meetings order by started desc limit 1) order by start\" | tail -40"
```
