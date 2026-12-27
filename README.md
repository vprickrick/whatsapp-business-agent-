# WhatsApp Business Conversational Agent

A self-hosted WhatsApp Business assistant built with FastAPI, Haystack 2.x, Qdrant, OpenAI, and n8n. It routes incoming text and voice messages across a Self-RAG knowledge pipeline, tone-matched casual chat memory, Google Calendar scheduling, and automated follow-ups in English, Arabic, and Turkish.

## Live Demo

<p align="center">
  <img src="assets/whatsapp-demo.png" alt="Live WhatsApp Conversational Agent Demo" width="480" />
</p>
<p align="center">
  <em>Live WhatsApp session showing natural-language Google Calendar booking ("Schedule a meeting in 1 min", "upcoming 5 minutes") with generated event links, tone-matched casual replies ("How are you"), and proactive post-meeting check-ins triggered automatically after scheduled meetings.</em>
</p>

## System Architecture

![n8n Workflow Architecture](assets/n8n-workflow.png)

Incoming Meta WhatsApp webhooks arrive at FastAPI (`GET`/`POST /webhook/whatsapp`) for webhook verification and forwarding into n8n, which runs the three workflows shown above:

1. **Main Router (top):**
   - `WhatsApp Incoming Message` -> `Extract Message` -> `Skip?` filters out delivery receipts and unsupported media types (`Respond 200 OK` on skip).
   - `Is Audio?` sends voice notes through `Transcribe Audio` (`POST /transcribe`, OpenAI Whisper) and `Merge Transcription` before joining the text path.
   - `Classify Intent` (`POST /classify-intent`) -> `Attach Intent to Message` -> `Route by Intent` dispatches each message to one of three backend endpoints:
     - `knowledge_query` -> `RAG Query` (`POST /rag-query`: Self-RAG retrieval gate + Haystack/Qdrant lookup)
     - `scheduling` -> `Schedule Meeting` (`POST /schedule`: entity extraction + Google Calendar FreeBusy & booking)
     - `casual_chat` / fallback -> `Style-Adaptive Response` (`POST /style-response`: tone detection + Qdrant few-shot retrieval)
   - `Extract Reply Text` -> `Send WhatsApp Reply` (Meta Graph API) -> `Log Interaction` (`POST /log-interaction`, updates daily JSON log and per-sender memory) -> `Respond 200 to Meta`.

2. **Proactive Follow-ups (bottom-left):**
   - `Every 10 Minutes` -> `Check Due Follow-ups` (`GET /followups/due`) -> `Any Due?` -> `Split Follow-ups` -> `Send Follow-up` dispatches personalized post-meeting check-ins queued by the scheduler.

3. **Daily Summary (bottom-right):**
   - `Daily at 8 PM` -> `Generate & Send Summary` (`POST /summarize-and-send`) compiles the day's interaction stats and narrative digest and sends it to `ADMIN_PHONE_NUMBER` over WhatsApp.

## Monitoring Dashboard

![Real-Time Monitoring Dashboard](assets/dashboard.png)
*Built-in FastAPI dashboard (`/dashboard`) polling `/api/dashboard-data` every 5 seconds to track service health (`backend`, `n8n`, `qdrant`), daily message volume, latency, intent breakdown, recent interactions, per-sender memory, and color-coded pipeline logs.*

## Key Technical Highlights

- **Self-RAG Retrieval Gate (`src/self_rag.py`, `src/rag_pipeline.py`):** A zero-temperature JSON-mode gate inspects the query and conversation history before querying Qdrant. Follow-ups and general-knowledge questions bypass vector search and take a direct LLM path.
- **Haystack 2.x + Qdrant Knowledge Pipeline (`src/rag_pipeline.py`):** Documents in `data/knowledge_base/` are cleaned, chunked into 200-word windows with 30-word overlap (`DocumentSplitter`), embedded with `text-embedding-3-small` (1536 dimensions), and queried with `top_k=5` into a strict context-only prompt.
- **Tone-Filtered Style Memory (`src/style_memory.py`, `scripts/import_whatsapp_chat.py`):** Casual messages are classified as `formal`, `semi_formal`, or `casual` and matched against Qdrant's `style_memory` collection using a tone metadata filter (falling back to unfiltered cosine search if fewer than 2 tone-matched hits exist). Includes a parser for iOS/Android WhatsApp `.txt` exports.
- **Voice Note Transcription (`src/audio_transcriber.py`):** Downloads WhatsApp audio from Meta's media endpoint and transcribes it via `whisper-1` (`verbose_json`), feeding the text back into intent classification.
- **Google Calendar Scheduling & Follow-ups (`src/scheduler.py`, `src/followups.py`):** Extracts structured date, time, duration, and attendee fields (resolving relative expressions in `TIMEZONE`), checks availability via Google Calendar's FreeBusy API, suggests a +1 hour slot on conflict, and queues a follow-up 30 minutes after the event ends.
- **Stateful Memory, Monitoring & Evaluation (`src/conversation_memory.py`, `src/dashboard.py`, `evaluation/evaluate.py`):** Retains the last 5 user/assistant turns per sender in JSON, serves an auto-refreshing monitoring UI at `/dashboard`, and includes a CLI evaluation script for intent accuracy, RAGAS metrics, and latency.

## Tech Stack

| Layer | Technology |
|-------|------------|
| Backend API & Dashboard | Python 3.11, FastAPI, Uvicorn, Pydantic v2, httpx |
| Workflow Orchestration | n8n (self-hosted, 3 JSON workflows) |
| RAG & Vector Store | Haystack 2.4 (`haystack-ai`, `qdrant-haystack`), Qdrant (`qdrant-client`) |
| LLM, Embeddings & Audio | OpenAI API (`gpt-4o-mini`, `text-embedding-3-small`, `whisper-1`) |
| Messaging & Calendar | Meta WhatsApp Business Cloud API (v19.0), Google Calendar API (OAuth 2.0) |
| Evaluation | RAGAS, Hugging Face `datasets`, pandas |
| Infrastructure | Docker, Docker Compose |

## Local Setup & Quickstart

### Prerequisites

- Docker and Docker Compose (or Python 3.11+ with local Qdrant and n8n instances)
- OpenAI API key
- Meta Developer App with WhatsApp Business Cloud API enabled (System User token and Phone Number ID)
- A public HTTPS tunnel (`cloudflared` or `ngrok`) for Meta webhook delivery
- *(Optional)* Google Cloud OAuth 2.0 Desktop client JSON (`google_credentials.json`) for calendar scheduling

### 1. Configure Environment

```bash
cp .env.example .env
```

Fill in `OPENAI_API_KEY`, `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_VERIFY_TOKEN`, `ADMIN_PHONE_NUMBER`, `N8N_ENCRYPTION_KEY`, `WEBHOOK_URL`, and `TIMEZONE` in `.env`.

### 2. Add Knowledge Base & Style Examples

```bash
mkdir -p data/knowledge_base data/style_examples
```

- Place `.txt` (or `.md` when using the CLI seeder) business/FAQ documents in `data/knowledge_base/`.
- Add `data/style_examples/examples.json` as an array of `{"incoming": "...", "reply": "...", "tone": "casual|semi_formal|formal"}` entries, or import real pairs from an exported WhatsApp chat:

```bash
python -m scripts.import_whatsapp_chat \
  --file path/to/exported_chat.txt \
  --your-name "Your Name" \
  --detect-tones
```

### 3. Authorize Google Calendar (Optional)

Place your OAuth client secrets file at `data/google_credentials.json`, then run the one-time local OAuth flow to write `data/google_token.json`:

```bash
pip install -r requirements.txt
python setup_google_auth.py
```

### 4. Start Services & Index Data

```bash
docker compose up -d --build
```

This starts Qdrant (`:6333`), n8n (`:5678`), and the FastAPI backend (`:8000`). On startup, the backend indexes `data/knowledge_base/*.txt` and `data/style_examples/examples.json` into Qdrant automatically.

To run indexing manually outside container startup (supports `.txt` and `.md`):

```bash
python -m scripts.seed_knowledge_base
python -m scripts.seed_style_memory
```

### 5. Import n8n Workflows & Connect Meta Webhook

1. Open n8n at `http://localhost:5678`, import all three files from `n8n_workflows/`, and activate them. All workflow nodes read `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, and `BACKEND_URL` from container environment variables.
2. Expose port `8000` over HTTPS:
   ```bash
   cloudflared tunnel --url http://localhost:8000
   # or with ngrok:
   ./start_tunnel.sh
   ```
3. In the Meta Developer Dashboard under **WhatsApp -> Configuration**, set:
   - **Callback URL:** `https://<your-tunnel-domain>/webhook/whatsapp`
   - **Verify Token:** the exact value of `WHATSAPP_VERIFY_TOKEN` in `.env`
4. Verify health and open the dashboard:
   ```bash
   curl http://localhost:8000/health
   ```
   Dashboard URL: `http://localhost:8000/dashboard`

### 6. Run Evaluation

```bash
python -m evaluation.evaluate --component all
# Options: all | intent | rag | latency
```

Outputs are written to `evaluation/results/` (`intent_results.csv`, `rag_results.csv`, `evaluation_report.json`).

## Project Structure

```text
.
├── assets/
│   ├── whatsapp-demo.png            # Live WhatsApp conversation screenshot
│   ├── n8n-workflow.png             # Full n8n orchestration canvas
│   └── dashboard.png                # Real-time monitoring dashboard UI
├── evaluation/
│   └── evaluate.py                  # Intent accuracy, RAGAS, and latency benchmarks
├── n8n_workflows/
│   ├── main_workflow.json           # Webhook ingestion, audio branch, intent routing, reply & log
│   ├── followup_workflow.json       # 10-minute polling for due proactive follow-ups
│   └── daily_summary_workflow.json  # Daily 20:00 admin digest trigger
├── scripts/
│   ├── import_whatsapp_chat.py      # iOS/Android WhatsApp export parser for style memory
│   ├── seed_knowledge_base.py       # Manual Qdrant knowledge_base indexer (.txt / .md)
│   └── seed_style_memory.py         # Manual Qdrant style_memory indexer
├── src/
│   ├── api.py                       # FastAPI app, webhook verification/forwarding, inference routes
│   ├── audio_transcriber.py         # Meta media download + OpenAI Whisper transcription
│   ├── config.py                    # Pydantic settings loaded from .env
│   ├── conversation_memory.py       # Per-sender multi-turn JSON history
│   ├── dashboard.py                 # Live HTML monitoring dashboard (/dashboard)
│   ├── followups.py                 # Post-meeting & check-in follow-up scheduler
│   ├── intent_classifier.py         # Zero-temperature JSON intent classifier
│   ├── rag_pipeline.py              # Haystack 2.x indexing/query pipelines + Self-RAG wrapper
│   ├── scheduler.py                 # Entity extraction + Google Calendar FreeBusy/booking
│   ├── self_rag.py                  # Adaptive retrieval gate and tone classifier
│   ├── style_memory.py              # Tone-filtered few-shot retrieval from Qdrant
│   └── summarizer.py                # Daily interaction logger and LLM summary generator
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── setup_google_auth.py             # One-time local Google Calendar OAuth script
├── start_tunnel.sh                  # Optional ngrok tunnel helper
└── .env.example
```

## Potential Improvements

1. **Enforce retrieval similarity thresholds and return raw contexts:** `rag_similarity_threshold` is configured in `src/config.py` but not wired into `QdrantEmbeddingRetriever`, and `evaluation/evaluate.py` currently passes the generated answer as a proxy context to RAGAS. Wiring `score_threshold` and returning the raw retrieved chunks would make grounding checks and RAGAS faithfulness scores exact.
2. **Replace flat JSON storage with PostgreSQL or Redis:** Per-sender memory (`data/conversation_logs/memory/`), daily logs, and `data/followups.json` are read and written synchronously on local disk. Moving state to a transactional store would make the backend safe for concurrent webhooks and multiple Uvicorn workers.
3. **Add Meta webhook signature verification and automated tests:** Validating `X-Hub-Signature-256` with the Meta App Secret on `POST /webhook/whatsapp` and adding a `pytest` suite with mocked OpenAI, Qdrant, and Google Calendar clients would harden the service against spoofed webhooks and regressions.
4. **Make startup knowledge-base indexing idempotent:** `_seed_knowledge_base()` re-runs indexing on every container restart. Hashing document contents or assigning deterministic chunk IDs would prevent duplicate vectors in Qdrant across restarts.
