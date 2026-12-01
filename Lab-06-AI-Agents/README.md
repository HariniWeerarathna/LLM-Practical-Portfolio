# Lab 6 - AI Agent System with RAG and Desktop Actions

## Laboratory Session

**Laboratory number:** 6<br>
**Title:** Building an AI Agent System

## Objective

The objective of this practical was to build a desktop AI assistant named **Nexora AI** that combines a local LLM with tool calling. The system should understand a user's request, select an appropriate tool, execute it, and present the result through a graphical interface.

The laboratory implementation also demonstrates persistent conversation memory, an advanced university-document RAG pipeline, Google Calendar integration, calculator and system tools, and direct Windows desktop actions.

According to the laboratory instructions, this portfolio implementation includes **Parts A to D only**.

## Laboratory Part Coverage

| Lab-sheet part | Required activity | Implementation and evidence |
|---|---|---|
| Part A | Calculator agent and the exercise's multiple desktop tools | Calculator, date/time, Notepad, file search, file creation, and system-information tools |
| Part B | Conversation memory using SQLite | Session-specific SQLite storage and memory-search tool |
| Part C | Calculator, memory, and RAG agent tools | LangChain agent routing plus advanced university-document RAG |
| Part D | Google Calendar tools | OAuth-authenticated list-today and create-event tools |

The custom Nexora interface is an allowed enhancement of the lab sheet. It adds a Streamlit chat interface and quick-action controls while retaining the required calculator, memory, RAG, and Google Calendar tools.

## Tasks and Implementation

Main application: [`app.py`](./app.py)
Agent and tool orchestration: [`agent.py`](./agent.py)

### 1. Build the Nexora Streamlit interface

The application is implemented with Streamlit. It provides a dark/light theme, a left sidebar, a central chat panel, quick-action cards, conversation history, document upload controls, and a chat input box.

The interface contains four main feature areas:

- **Calculator Agent** for arithmetic operations
- **Smart Memory** for conversation history
- **University RAG** for document-based questions
- **Google Calendar** for viewing and creating events

The `DARK/LIGHT` and `Clear Chat` controls manage the interface theme and active conversation.

**Files and Evidence:** `Screenshots/1 - Nexora Interface.png`

![Nexora AI interface](Screenshots/1%20-%20Nexora%20Interface.png)

### 2. Create the calculator agent

The calculator tool parses the supplied arithmetic expression using Python's `ast` module instead of executing arbitrary code. It permits numbers, parentheses, and addition, subtraction, multiplication, and division. Invalid expressions, excessive complexity, and division by zero are rejected.

The `open_calculator` tool then opens Windows Calculator and displays the expression. Streamlit also provides quick calculation buttons and a custom calculation form.

```python
@tool
def open_calculator(expression: str) -> str:
    value = evaluate_expression(expression)
```

**Files and Evidence:** `Screenshots/2 - Calculator Agent.png`

![Calculator agent](Screenshots/2%20-%20Calculator%20Agent.png)

### 3. Add persistent conversation memory

Conversation messages are stored in a SQLite database outside the application folder using `memory_store.py`. Each message is associated with a unique Streamlit conversation ID and saved with its role:

- `user`
- `assistant`

The memory module supports retrieving recent messages, searching stored text, saving a complete user/assistant turn, and clearing a conversation.

Before answering, `run_agent()` restores the saved messages for the active session. The agent can therefore remember a name or other information shared earlier. The screenshot without memory asks for a name but receives a generic response because no earlier value is available. The memory screenshot demonstrates a remembered name across messages.

The `search_memory` tool searches earlier messages for the active session. A small conversation limit and keyword search keep memory retrieval lightweight.

**Files and Evidence:**

- `Screenshots/3.1 - Conversation without memory.png`
- `Screenshots/3.2 - Conversation with memory.png`
- `Screenshots/3.3 - Memory Search Tool.png`

![Conversation without memory](Screenshots/3.1%20-%20Conversation%20without%20memory.png)

![Conversation with memory](Screenshots/3.2%20-%20Conversation%20with%20memory.png)

![Memory search tool](Screenshots/3.3%20-%20Memory%20Search%20Tool.png)

### 4. Implement university document RAG

The RAG subsystem uses local Ollama models, Ollama embeddings, ChromaDB, TF-IDF, a cross-encoder reranker, and NetworkX knowledge-graph facts.

The ingestion workflow in `ingest.py` accepts PDF, DOCX, and TXT files. It:

1. Validates the file format.
2. Calculates a SHA-256 hash.
3. Saves a unique copy under `data/`.
4. Extracts text.
5. Splits text into 2,500-character chunks with 250-character overlap.
6. Creates stable chunk IDs.
7. Adds embeddings and metadata to ChromaDB.
8. Uses the LLM graph transformer to extract limited entity relationships.

The indexed collection is named `university_knowledge`. Duplicate documents are detected using their file hashes.

The advanced RAG pipeline implements:

| Stage | Function |
|---|---|
| Query expansion | Generates subqueries and a hypothetical document passage using HyDE |
| Dense retrieval | Uses ChromaDB MMR similarity search |
| Lexical retrieval | Uses TF-IDF and reciprocal rank fusion |
| Multi-hop retrieval | Searches for additional module codes found in initial results |
| Reranking | Uses `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Compression | Keeps the most relevant sentences from retrieved documents |
| Knowledge graph | Adds linked entity facts |
| Answer generation | Grounds the response in retrieved context and source filenames/pages |

The screenshot asks for course and degree-programme information. The answer identifies the available Faculty of Computing degrees and also notes when the context does not provide specific details.

**Files and Evidence:** `Screenshots/4 - University RAG.png`

![University RAG response](Screenshots/4%20-%20University%20RAG.png)

### 5. Integrate Google Calendar

`calendar_tools.py` connects the agent to Google Calendar using OAuth credentials and the Google Calendar API.

The tool supports:

- Listing today's events on the primary calendar
- Creating timed events
- Creating all-day events
- Setting a one-hour default duration for timed events without an end
- Reading the timezone from `NEXORA_TIMEZONE`

The default timezone is `Asia/Colombo`. Google OAuth is configured with `credentials.json` for a desktop application. The refresh token is stored locally in `~/.nexora-ai/google-token.json`.

Event date handling is also documented clearly:

- Timed events use ISO datetime values such as `2026-12-03T14:30`.
- All-day events use ISO date values such as `2026-12-03`.
- A timed event with no end time defaults to one hour.
- An all-day event with no end date represents only that date.
- All-day date ranges treat the entered end date as inclusive and add the required exclusive end date when calling Google Calendar.
- The implementation rejects invalid date formats, mismatched all-day/timed values, end times before start times, and end dates earlier than start dates.

The setup procedure is documented in [`GOOGLE_CALENDAR_SETUP.md`](./GOOGLE_CALENDAR_SETUP.md).

**Files and Evidence:**

- `Screenshots/5.1 - Today Calender Event.png`
- `Screenshots/5.2 - Create calender event.png`

![Today's calendar event](Screenshots/5.1%20-%20Today%20Calender%20Event.png)

![Calendar event creation](Screenshots/5.2%20-%20Create%20calender%20event.png)

### 6. Add Windows Notepad actions

The Notepad tool starts `notepad.exe`, activates the application window, and types the supplied text. The Streamlit sidebar also provides an option to save a copy to a chosen directory.

The screenshot demonstrates opening Notepad, entering “Hello Students”, and saving `note.txt` under `D:\MSC AI`.

**Files and Evidence:** `Screenshots/6 - Notepad writing.png`

![Notepad writing](Screenshots/6%20-%20Notepad%20writing.png)

### 7. Add file creation

The `create_file` tool creates a text file at an absolute path or under `D:\MSC AI` for a relative path. It creates missing parent folders and refuses to overwrite an existing file.

The sidebar form separates the file name, save location, and file content. The screenshot creates `test.txt` containing “Hello world”.

**Files and Evidence:** `Screenshots/7 - File creation.png`

![File creation](Screenshots/7%20-%20File%20creation.png)

### 8. Add file search and date/time tools

The file-search tool recursively scans a specified directory and optionally filters by extension. It reports up to 100 matching files to avoid excessive output.

The date/time tool returns the local date, 12-hour time, and weekday from the operating system. The evidence shows PDF search results and the current date/time response.

**Files and Evidence:** `Screenshots/8 - File Search & Date .png`

![File search and date/time](Screenshots/8%20-%20File%20Search%20%26%20Date%20.png)

### 9. Add system-information reporting

The system tool reports the operating system, OS version, machine type, processor, total RAM, and available RAM.

`psutil` is used for memory values. If it is not installed, the tool continues and returns the remaining platform information.

**Files and Evidence:** `Screenshots/9 - System Informations.png`

![System information](Screenshots/9%20-%20System%20Informations.png)

### 10. Implement LLM tool routing

`agent.py` initializes `llama3.2:3b` through Ollama with temperature zero and binds the following tools to the model:

- Calculator
- Date/time
- Notepad
- File search
- File creation
- System information
- University RAG search
- Conversation-memory search
- Google Calendar event listing
- Google Calendar event creation

The system prompt instructs the model to choose the relevant tool, not claim success before receiving a tool result, and preserve source details for RAG answers.

`run_agent()`:

1. Adds the system prompt.
2. Loads recent conversation messages.
3. Adds the current user question.
4. Invokes the model.
5. Executes tool calls and appends `ToolMessage` results.
6. Continues for at most ten tool-processing steps.
7. Saves the final user/assistant turn.

This loop allows the agent to call one or more tools and use their results to generate a natural-language response.

## Repository Files

```text
Lab-06-AI-Agents/
├── README.md
├── app.py                       # Streamlit user interface
├── agent.py                     # Ollama model and tool-routing loop
├── calendar_tools.py            # Google Calendar tools
├── desktop_actions.py           # Shared desktop-action helpers
├── memory_store.py              # SQLite conversation memory
├── ingest.py                    # Document ingestion and knowledge graph
├── rag_pipeline.py              # Advanced RAG implementation
├── GOOGLE_CALENDAR_SETUP.md     # OAuth setup instructions
├── requirements.txt
├── requirements-google-calendar.txt
├── data/
├── chroma_db/
├── Screenshots/
└── rag_env/
```

`credentials.json` is a local OAuth credential file and should not be committed or shared.

## Running the Practical

### 1. Install Ollama and local models

Install Ollama, start it, and pull the models used by the implementation:

```bash
ollama pull llama3.2:3b
ollama pull qwen3-embedding:0.6b
```

The RAG module can select another installed Llama-family model if `llama3.2:3b` is unavailable.

### 2. Create and activate a virtual environment

```bash
python -m venv rag_env
rag_env\Scripts\activate
pip install -r requirements.txt
```

### 3. Add optional Google Calendar support

```bash
pip install -r requirements-google-calendar.txt
```

Follow [`GOOGLE_CALENDAR_SETUP.md`](./GOOGLE_CALENDAR_SETUP.md), place the downloaded desktop OAuth client as `credentials.json`, and approve access on the first calendar request.

### 4. Start the Streamlit application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit. Upload PDF, DOCX, or TXT documents from the sidebar, synchronize or rebuild the index, and start using the chat interface.

## Results and Evidence

The saved screenshots demonstrate all main agent capabilities:

| Feature | Demonstrated result |
|---|---|
| Interface | Nexora AI dashboard with four feature cards |
| Calculator | `250 / 5 = 50` and Windows Calculator display |
| Memory | A name is remembered and returned in a later turn |
| Memory search | Earlier user/assistant messages are retrieved |
| RAG | University courses and degree programmes are answered from documents |
| Calendar | Today's event is listed and an event is created |
| Notepad | Text is typed into Notepad |
| File creation | `test.txt` is created successfully |
| File search | PDF files are found in `D:\MSC AI` |
| Date/time | The current date and time are returned |
| System information | Windows, processor, and RAM values are reported |

## Observations

- The application combines language reasoning with executable tools rather than using the LLM only as a text generator.
- The SQLite memory is session-specific and persists between Streamlit requests.
- Memory search is based on stored text, not embeddings or semantic ranking.
- The RAG pipeline combines dense and lexical retrieval, reranking, compression, and knowledge-graph facts.
- Grounded RAG answers preserve source filenames and page numbers; missing context should be reported instead of invented.
- Calculator validation prevents the model from sending unsafe or unsupported Python expressions.
- Desktop automation requires Windows application focus and may vary with window state or screen configuration.
- Google Calendar access is optional and requires valid OAuth configuration.
- `credentials.json`, OAuth tokens, and the `rag_env` environment contain local or sensitive files and should not be treated as reusable source code.
- The project is a practical agent prototype rather than a production-safety system.

## Learning Outcomes

Through this laboratory, I learned how to:

- Build a multi-tool AI agent with LangChain and Ollama.
- Bind tools to a local chat model and parse tool calls.
- Use a bounded tool-calling loop and handle tool failures.
- Safely evaluate restricted arithmetic expressions.
- Automate Windows Calculator and Notepad.
- Search directories and return system and file information.
- Store and retrieve conversation messages using SQLite.
- Upload, validate, chunk, hash, and index PDF, DOCX, and TXT documents.
- Use ChromaDB embeddings and a cross-encoder reranker.
- Implement HyDE, hybrid retrieval, multi-hop retrieval, contextual compression, and knowledge-graph facts.
- Ground generated answers in source document names and page numbers.
- Configure Google Calendar OAuth and create or list calendar events.
- Build a feature-rich Streamlit interface with chat, forms, sidebar controls, themes, and quick actions.
- Organize a practical AI system into maintainable application, agent, memory, ingestion, RAG, and integration modules.