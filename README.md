# Ambag

A Microsoft Teams bot for group projects that reads your English, Tagalog, and Taglish chats (plus whiteboard or note photos) and keeps a Notion task list and Mermaid flowchart synced automatically. Works straight from web session tokens, so you don't need Azure Bot registration or tenant admin access.

---

## What it does

- **Understands English, Tagalog, and Taglish:** A local NLTK and regex filter drops casual chatter before any AI API gets called, and handles Teams replies (including replies to photos), reassignments, prerequisite changes, cancellations, and reopenings.
- **Reads whiteboard and handwritten photos:** Ignores stickers, emojis, and GIFs. If the bot isn't sure about handwriting (confidence below `0.90`), it reacts with `❓` and asks you to confirm with `👍`, scrap it with `👎`/`❌`, or reply with just the fixes without wiping the rest of the draft.
- **Tracks dependencies and shifts deadlines:** Models prerequisites as a DAG, blocks circular links, `@mentions` the next person when a prerequisite finishes, and uses BFS to push conflicting downstream deadlines forward if a task gets delayed or goes past due.
- **Syncs two ways with Notion:** Auto-creates a separate Notion page whenever it joins a new group chat, posts a short privacy notice, updates the page title when the chat is renamed, renders a Project Pulse summary with a 4-color Mermaid flowchart (`done`, `ready`, `blocked`, `overdue`), and checks Notion every ~10s for manual edits.
- **Answers status questions and sends daily reminders:** Ask things like `"ano pa gagawin ni steven?"`, `"what's left?"`, or `"link?"` directly in chat. Also sends daily 9:00 AM reminders for tasks due in 7 days, tomorrow, today, or past due (deduped so nobody gets spammed twice in a day).
- **Multi-provider LLM fallback:** Falls back cleanly through `Groq (qwen3.8-27b / gpt-oss-20b) -> OpenRouter (openrouter/free) -> Gemini (3.5-flash-lite / 3.8-flash / 4-hydrogen) -> OpenRouter (openai/gpt-4o-mini)` with HTTP retries and per-chat error isolation.

---

## Setup

### 1. Clone and install (Python 3.10+)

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

### 2. Notion setup

Create a root page in Notion, share it with your Notion integration (`...` top-right -> **Connections** -> select your integration), and copy its page ID into `notion_root_page_id`. Ambag will automatically create a new subpage (Task List DB, Project Pulse callout, and Mermaid flowchart) for every new Teams group chat. *(If you only want a single pre-made database, `notion_db_id` and `teams_chat_id` still work too.)*

### 3. Add `.env` keys and Teams tokens

Run the setup script:

```bash
python bot_main.py --setup
```

In Microsoft Teams Web (`https://teams.cloud.microsoft`, press `F12` -> **Network**):
- Copy a `messages` request as **cURL** and paste it to fill `teams_token` (and `teams_chat_id`).
- Copy an `imgo` image request as **cURL** if you want image OCR (`teams_media_token`).
- Fill in your Notion and LLM API keys when prompted.

Your `.env` should look like this:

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

## Running it

| Command | What it does |
|---|---|
| `python bot_main.py` | Starts polling Teams, two-way Notion sync (~10s), and daily 9:00 AM reminders |
| `python bot_main.py --setup` | Interactive `.env` and Teams cURL token setup |
| `python bot_main.py --remind` | Runs deadline reminders and overdue BFS shifts once (handy for cron) |
| `python bot_nlp.py` | Runs local Taglish and NLP matching self-checks |
| `python benchmark_algos.py` | Runs offline demos and runtime benchmarks for fuzzy matching, DFS, and BFS |

---

## Example messages

| Intent | Example in Teams | What happens |
|---|---|---|
| **Create with deadline** | `do sprint 1 on 2026-09-25` | Creates `sprint 1` due `2026-09-25` |
| **Chained sprint task** | `do sprint 4 after sprint 3 on 2026-10-26` | Creates `sprint 4` due `2026-10-26` linked after `sprint 3` |
| **Chained Taglish tasks** | `Ako na sa research bukas, tapos si Jonas sa slides sa Thursday` | Creates both tasks in Notion with a dependency arrow and deadlines |
| **Reassign via reply** | *(reply)* `Ako na pala dito` | Reassigns the quoted task to you |
| **Edit prerequisite** | *(reply)* `After iprepare yung ppt` | Links `prepare ppt` as a prerequisite of the quoted task |
| **Complete task** | `sprint 3 done` / `naprint ko na ang paper` *(or reply `Done`)* | Checks it off, turns the node green, and `@mentions` whoever is unblocked |
| **Cancel or reopen** | `wag na yung slides` / `di pa pala tapos yung slides` | Archives the task or unchecks `Completed` |
| **Status or link check** | `ano pa gagawin ni steven?` / `what's left?` / `link?` | Replies in chat with open tasks and any unfinished blockers |
| **Fix a photo draft** | *(photo)* -> *(reply)* `Si steven na sa choose topic` | Updates the assignee while keeping the deadline and other OCR tasks, then syncs |

---

## Files

- `bot_main.py`: Polling loop, LLM/OCR pipeline, DAG/BFS Notion sync, queries, and reminders
- `bot_nlp.py`: HTML and reply cleanup, English/Tagalog/Taglish pre-filter, and fuzzy task matching
- `bot_teams.py`: Teams `chatsvc` helper (read, send, native `@mentions`, reactions, and image downloads)
- `benchmark_algos.py`: Offline demos and runtime benchmarks for fuzzy matching, DFS cycle detection, and BFS deadline shifting
- `.env`: API keys and Teams tokens (gitignored)
- `chats.json`: Per-chat Notion IDs, cached member MRIs, reply-to-photo links, and reminder tracking (gitignored)
