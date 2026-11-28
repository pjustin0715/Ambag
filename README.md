# Ambag

An AI project secretary for Microsoft Teams that turns English, Tagalog, and colloquial Taglish chats—plus whiteboard and handwritten planning photos—into a live Notion Task List, Project Pulse summary, and 4-state Mermaid dependency flowchart. Zero Azure Bot registrations or tenant admin privileges required.

---

## Features

- **English, Tagalog & Taglish Parsing**: Local NLTK/regex pre-filter (`bot_nlp.py`) drops casual chatter on-device; handles multi-turn replies (`<blockquote>` + `msg_tasks` photo linking), reassignments, prerequisite edits, cancel/delete, and reopen.
- **Whiteboard / Photo OCR + Confirmation Gate**: Multimodal vision extraction filters out stickers, emojis, and GIFs; images below `ocr_threshold` (`0.90`) react `❓` and ask to confirm (`👍` commit, `👎`/`❌` scrap, or reply to patch specific fields while preserving the rest of the draft).
- **DAG Dependencies & BFS Deadline Shifting**: Models prerequisites as a Directed Acyclic Graph, blocks circular dependencies, notifies downstream assignees with real Teams `@mentions` on completion, and runs BFS to shift conflicted downstream deadlines when a prerequisite is delayed or overdue.
- **Live Notion Dashboard & Two-Way Sync**: Auto-provisions an isolated Notion page per newly joined group chat (posting a Data & Privacy Notice and syncing GC renames), maintains a Project Pulse callout + 4-state Mermaid flowchart (`done`, `ready`, `blocked`, `overdue`), and polls Notion every ~10s for manual edits/completions.
- **Conversational Queries & Daily Reminders**: Answers natural status, per-member blocker, and tracker-link questions (`"ano pa gagawin ni Steven?"`, `"what's left?"`, `"link?"`), and sends deduped daily 9:00 AM deadline reminders (`7d`, `tomorrow`, `today`, `past due`).
- **Resilient 4-Tier LLM Fallback**: `Groq (qwen3.8-27b / gpt-oss-20b) -> OpenRouter (openrouter/free) -> Gemini (3.5-flash-lite / 3.8-flash / 4-hydrogen) -> OpenRouter (openai/gpt-4o-mini)` with HTTP retry handling and per-chat error isolation.

---

## Installation & Setup

### 1. Clone & Install Dependencies (Python 3.10+)

```bash
git clone <your-repo-url>
cd ambag

python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Notion Setup

Create one root page in Notion, share it with your Notion integration (`...` top-right -> **Connections** -> select your integration), and copy its page ID into `notion_root_page_id`. Ambag automatically creates an isolated subpage per new Teams group chat containing the inline Task List database, Project Pulse callout, and Mermaid flowchart. *(Optional: `notion_db_id` + `teams_chat_id` still work for single-chat mode.)*

### 3. Configure `.env` & Teams Tokens

Run the interactive setup helper:

```bash
python bot_main.py --setup
```

In Microsoft Teams Web (`https://teams.cloud.microsoft`, `F12` -> **Network**):
- Paste **Copy as cURL** from a `messages` request for `teams_token` (and `teams_chat_id`).
- Paste **Copy as cURL** from an `imgo` image request for `teams_media_token` (needed for photo OCR).
- Enter any missing API keys when prompted.

Reference `.env` keys:

```env
notion=YOUR_NOTION_INTEGRATION_TOKEN
notion_root_page_id=YOUR_NOTION_ROOT_PAGE_ID
groq=YOUR_GROQ_API_KEY
openrouter=YOUR_OPENROUTER_API_KEY
gemini=YOUR_GEMINI_API_KEY
teams_token=YOUR_TEAMS_TOKEN
teams_media_token=YOUR_TEAMS_MEDIA_TOKEN
ocr_threshold=0.90
```

---

## Running & CLI Flags

| Command | Purpose |
|---|---|
| `python bot_main.py` | Start polling Teams chats, two-way Notion sync (~10s), and daily 9:00 AM reminders |
| `python bot_main.py --setup` | Interactive `.env` & Teams DevTools cURL token setup |
| `python bot_main.py --remind` | Run deadline reminders + overdue BFS shifts once (cron-friendly) |
| `python bot_nlp.py` | Run local Taglish/NLP pre-filter & matching self-checks |

---

## Example Chat Messages

| Intent | Example Teams Message | Result |
|---|---|---|
| **Chained Taglish Tasks** | `Ako na sa research bukas, tapos si Jonas sa slides sa Thursday` | Creates both tasks in Notion with dependency arrow & deadlines |
| **Reply Reassignment** | *(reply)* `Ako na pala dito` | Reassigns the quoted task to the sender |
| **Reply Prerequisite Edit** | *(reply)* `After iprepare yung ppt` | Links `prepare ppt` as prerequisite of the quoted task |
| **Complete Task** | `naprint ko na ang paper` *(or reply `Done`)* | Marks done, turns flowchart node green, `@mentions` unblocked member |
| **Cancel / Reopen** | `wag na yung slides` / `di pa pala tapos yung slides` | Archives task or sets `Completed` back to unchecked |
| **Status / Link Query** | `ano pa gagawin ni steven?` / `what's left?` / `link?` | Replies conversationally with remaining tasks & unfinished blockers |
| **Photo OCR + Patch** | *(photo)* -> *(reply)* `Si steven na sa choose topic` | Updates assignee while preserving deadline & other OCR tasks, then syncs |

---

## Project Files

- `bot_main.py` — Polling loop, multi-provider LLM/OCR pipeline, DAG/BFS sync, queries, reminders
- `bot_nlp.py` — HTML/reply cleanup, EN/TL/Taglish pre-filter, tokenization & fuzzy task matching
- `bot_teams.py` — Teams `chatsvc` client (read, send, native `@mentions`, reactions, ASM media download)
- `.env` — API keys & Teams tokens *(gitignored)*
- `chats.json` — Per-chat Notion IDs, cached member MRIs, reply links, and reminder state *(gitignored)*
