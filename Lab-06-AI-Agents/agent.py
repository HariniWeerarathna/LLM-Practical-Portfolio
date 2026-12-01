# import subprocess # open windows applications
# import time       # introduce delays during execution  
# import pyautogui  # automate keyboard and mouse actions
# import pygetwindow as gw # find and activate applications windows
# import os         # file and directory operations
# import platform   # system information
# import psutil     # system memory information
# import pyperclip  # read from clipboard (NEW)
# from datetime import datetime # date and time

# from langchain_ollama import ChatOllama
# from langchain_core.tools import tool # langchain tools
# from langchain_core.messages import (
#     SystemMessage,  # provide instructions to the agent
#     HumanMessage,   # user queries
#     ToolMessage     # returns tools execution results
# )
# from langchain_ollama import OllamaEmbeddings
# from langchain_chroma import Chroma


# # Load embedding model
# embeddings = OllamaEmbeddings(
#     model="qwen3-embedding:0.6b"
# )

# # 1. Initialize LLM
# llm = ChatOllama(
#     model="llama3.2:3b",
#     temperature=0
# )


# # 2. Define Tools

# @tool
# def open_calculator(expression: str) -> str:
#     """Open Windows Calculator, enter a mathematical expression, and retrieve the result."""
#     allowed = set("0123456789+-*/(). ")
#     if not expression or not all(c in allowed for c in expression):
#         return "Invalid mathematical expression."

#     print(f"\n[EXECUTING] Opening Windows Calculator for '{expression}'...")
#     subprocess.Popen("calc.exe")
#     time.sleep(2)

#     windows = gw.getWindowsWithTitle("Calculator")
#     if not windows:
#         return "Calculator window not found."

#     window = windows[0]
#     window.restore()
#     window.activate()
#     time.sleep(1)

#     pyautogui.click(window.left + 150, window.top + 100)
#     pyautogui.write(expression, interval=0.1)
#     pyautogui.press("enter")
    
#     time.sleep(0.5) # Wait for calc to compute
#     pyautogui.hotkey("ctrl", "c") # Copy result
#     time.sleep(0.2)
    
#     result = pyperclip.paste()
#     print(f"[SUCCESS] Extracted result: {result}")
    
#     return f"The calculator computed the answer: {result}"


# @tool
# def get_date_time() -> str:
#     """Retrieves the current date and time."""
#     print("\n[EXECUTING] Retrieving date and time...")
#     now = datetime.now()
#     return f"The current date and time is: {now.strftime('%Y-%m-%d %H:%M:%S')}"


# @tool
# def open_notepad_and_write(text: str) -> str:
#     """Opens Windows Notepad and writes user-provided text."""
#     print(f"\n[EXECUTING] Opening Notepad to write text...")
#     subprocess.Popen("notepad.exe")
#     time.sleep(2)

#     windows = gw.getWindowsWithTitle("Notepad")
#     if not windows:
#         windows = gw.getWindowsWithTitle("Untitled - Notepad") # Alternate title
#     if not windows:
#         return "Notepad window not found."

#     window = windows[0]
#     window.restore()
#     window.activate()
#     time.sleep(1)

#     pyautogui.write(text, interval=0.01) # Sped up typing to prevent agent hang
#     print("[SUCCESS] Text written to Notepad.")
#     return f"Successfully opened Notepad and wrote: '{text}'"


# @tool
# def search_files(directory: str, search_term: str) -> str:
#     """Searches for files by name or extension in a specified directory. Example: directory='D:\\MSC AI', search_term='.pdf'"""
#     print(f"\n[EXECUTING] Searching for '{search_term}' in '{directory}'...")
    
#     # Clean up LLM path hallucinations
#     directory = directory.replace('"', '').strip()
    
#     if not os.path.exists(directory):
#         return f"The directory '{directory}' does not exist."

#     found_files = []
#     scan_limit = 5000 # Prevent infinite loops on C:\ 
#     scanned_count = 0
    
#     try:
#         for root, dirs, files in os.walk(directory):
#             for file in files:
#                 scanned_count += 1
#                 if search_term.lower() in file.lower():
#                     found_files.append(os.path.join(root, file))
                
#                 if scanned_count > scan_limit:
#                     return f"Search aborted: Directory too large. Found these files before timeout:\n" + "\n".join(found_files[:10])
        
#         if found_files:
#             result = "\n".join(found_files[:10]) 
#             if len(found_files) > 10:
#                 result += f"\n...and {len(found_files) - 10} more files."
#             return f"Found matching files:\n{result}"
#         else:
#             return f"No files matching '{search_term}' were found in '{directory}'."
#     except Exception as e:
#         return f"Error searching for files: {str(e)}"


# @tool
# def create_text_file(filepath: str, content: str) -> str:
#     """Creates a text file with user-provided content. Example filepath: 'D:\\MSC AI\\test.txt'"""
#     print(f"\n[EXECUTING] Creating file at '{filepath}'...")
    
#     filepath = filepath.replace('"', '').strip()
    
#     try:
#         with open(filepath, 'w', encoding='utf-8') as file:
#             file.write(content)
#         print("[SUCCESS] File created.")
#         return f"Successfully created file '{filepath}' with the provided content."
#     except Exception as e:
#         return f"Failed to create file. Error: {str(e)}"


# @tool
# def get_system_info() -> str:
#     """Retrieves operating system, processor, and memory information."""
#     print("\n[EXECUTING] Retrieving system specifications...")
#     try:
#         total_ram = round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
#         available_ram = round(psutil.virtual_memory().available / (1024.0 ** 3), 2)
        
#         info = (
#             f"OS: {platform.system()} {platform.release()} ({platform.architecture()[0]})\n"
#             f"Processor: {platform.processor()}\n"
#             f"Total Memory: {total_ram} GB\n"
#             f"Available Memory: {available_ram} GB"
#         )
#         return f"System Information:\n{info}"
#     except Exception as e:
#         return f"Failed to retrieve system info. Error: {str(e)}"


# # 3. Register tools
# tools = [
#     open_calculator, 
#     get_date_time, 
#     open_notepad_and_write, 
#     search_files, 
#     create_text_file, 
#     get_system_info
# ]

# tool_map = {tool.name: tool for tool in tools}

# agent = llm.bind_tools(tools)

# # MEMORY FIX: Initialize memory outside the loop
# messages = [
#     SystemMessage(
#         content="""
#         You are a highly capable desktop AI agent. 
#         You have access to several tools to perform tasks on the user's computer.

#         RULES:
#         - If the user asks for a calculation, you MUST call 'open_calculator'. Pass the complete mathematical expression.
#         - If the user asks for the date or time, call 'get_date_time'.
#         - If the user asks to write a note or open notepad, call 'open_notepad_and_write'.
#         - If the user asks to find or search for files (e.g., PDFs), call 'search_files' with the exact directory path. Use double backslashes for paths (e.g. C:\\Users\\Desktop).
#         - If the user asks to create a file, call 'create_text_file'. Ensure the path includes the filename and extension.
#         - If the user asks for computer specifications or system info, call 'get_system_info'.

#         Do not attempt to perform these actions without calling the corresponding tool. Read the result of the tool and answer the user naturally.
#         """
#     )
# ]

# # 4. Agent execution
# def run_agent(question):
#     global messages 
    
#     messages.append(HumanMessage(content=question))

#     while True:
        
#         # MEMORY LIMIT FIX: Keep system prompt and last 6 turns to avoid Ollama crashes
#         if len(messages) > 7:
#             messages = [messages[0]] + messages[-6:]
            
#         response = agent.invoke(messages)
#         messages.append(response)

#         if response.tool_calls:
#             for call in response.tool_calls:
#                 print("\n[TOOL SELECTED]", call["name"])
#                 print("[TOOL ARGUMENTS]", call["args"])

#                 selected_tool = tool_map.get(call["name"])
                
#                 if selected_tool:
#                     result = selected_tool.invoke(call["args"])
#                     print("[TOOL RESULT]", result)
#                 else:
#                     result = f"Error: Tool {call['name']} not found."
#                     print("[TOOL ERROR]", result)

#                 messages.append(
#                     ToolMessage(
#                         content=str(result),
#                         tool_call_id=call["id"]
#                     )
#                 )
#         else:
#             return response.content


# # 5. Chat interface
# print("\n===================================")
# print(" STUDENT AI AGENT (MULTI-TOOL EXPANDED) ")
# print("===================================")

# while True:
#     question = input("\nYou: ")

#     if question.lower() in ["exit", "quit"]:
#         break

#     answer = run_agent(question)
#     print("\nAgent:", answer)







import ast
import math
import os
import platform
import subprocess
import time
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path

import pyautogui
import pygetwindow as gw

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from calendar_tools import create_calendar_event, list_today_calendar_events
from desktop_actions import DEFAULT_SAVE_DIRECTORY
from memory_store import get_recent_messages, save_conversation_turn, search_memories


_active_session_id = ContextVar("active_session_id", default="terminal")


# =========================================================
# 1. INITIALIZE THE LLM
# =========================================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)


# =========================================================
# 2. ADVANCED RAG INITIALIZATION
# =========================================================

rag_chain = None


def load_rag_chain():
    """Load the existing Advanced RAG pipeline only when needed."""
    global rag_chain

    if rag_chain is None:
        from rag_pipeline import get_rag_chain

        print("\n[INITIALIZING] Loading Advanced RAG Pipeline...")

        rag_chain = get_rag_chain(
            model_name="llama3.2:3b",
            use_hyde=True,
            use_multihop=True,
            use_reranker=True,
            use_compression=True,
            top_k=4
        )

        print("[SUCCESS] Advanced RAG Pipeline Ready.")

    return rag_chain


# =========================================================
# 3. CALCULATOR TOOL
# =========================================================

def evaluate_expression(expression: str) -> int | float:
    """Evaluate basic arithmetic without executing arbitrary Python code."""
    if not expression.strip() or len(expression) > 128:
        raise ValueError("Enter a non-empty expression of at most 128 characters.")

    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("The expression is not valid arithmetic.") from error

    if len(list(ast.walk(parsed))) > 64:
        raise ValueError("The expression is too complex.")

    operations = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
    }

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            operand = evaluate(node.operand)
            return operand if isinstance(node.op, ast.UAdd) else -operand
        if isinstance(node, ast.BinOp):
            operation = operations.get(type(node.op))
            if operation is None:
                raise ValueError("Only addition, subtraction, multiplication and division are supported.")
            left = evaluate(node.left)
            right = evaluate(node.right)
            try:
                return operation(left, right)
            except ZeroDivisionError as error:
                raise ValueError("Division by zero is not allowed.") from error
        raise ValueError("Use numbers, parentheses and +, -, * or / operators only.")

    result = evaluate(parsed.body)
    if abs(result) > 1e100 or (
        isinstance(result, float) and not math.isfinite(result)
    ):
        raise ValueError("The result is outside the supported numeric range.")
    return result


@tool
def open_calculator(expression: str) -> str:
    """Calculate an arithmetic expression and show it in Windows Calculator."""
    try:
        value = evaluate_expression(expression)
    except ValueError as error:
        return f"Calculation error: {error}"

    if isinstance(value, float) and value.is_integer():
        answer = str(int(value))
    elif isinstance(value, float):
        answer = format(value, ".12g")
    else:
        answer = str(value)

    try:
        print("\n[EXECUTING] Opening Windows Calculator...")

        subprocess.Popen("calc.exe")
        time.sleep(3)

        windows = gw.getWindowsWithTitle("Calculator")

        if not windows:
            return f"{expression} = {answer}\nWindows Calculator window was not found."

        window = windows[0]
        window.restore()
        window.activate()
        time.sleep(1)

        pyautogui.write(expression, interval=0.1)
        pyautogui.press("enter")

        return f"{expression} = {answer}"

    except Exception as e:
        return f"{expression} = {answer}\nCould not display it in Windows Calculator: {e}"


# =========================================================
# 4. DATE AND TIME TOOL
# =========================================================

@tool
def get_date_time() -> str:
    """Get the computer's current local date and time."""

    now = datetime.now()

    return (
        f"Date: {now.strftime('%Y-%m-%d')}\n"
        f"Time: {now.strftime('%I:%M:%S %p')}\n"
        f"Day: {now.strftime('%A')}"
    )


# =========================================================
# 5. NOTEPAD TOOL
# =========================================================

@tool
def open_notepad_and_write(text: str) -> str:
    """Open Windows Notepad and type the text supplied by the user."""

    try:
        print("\n[EXECUTING] Opening Notepad...")

        subprocess.Popen(["notepad.exe"])
        time.sleep(2)

        windows = gw.getWindowsWithTitle("Notepad")

        if windows:
            windows[0].restore()
            windows[0].activate()
            time.sleep(1)

        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        for index, line in enumerate(lines):
            if line:
                pyautogui.write(line, interval=0.03)
            if index < len(lines) - 1:
                pyautogui.press("enter")

        return "Opened Notepad and entered the supplied text."

    except Exception as e:
        return f"Notepad error: {str(e)}"


# =========================================================
# 6. FILE SEARCH TOOL
# =========================================================

@tool
def search_files(directory: str, extension: str = "") -> str:
    """
    Search recursively for files in a specified directory.
    Optionally filter by extension, such as .pdf or .txt.
    """

    if not os.path.isdir(directory):
        return f"Directory does not exist: {directory}"

    if extension and not extension.startswith("."):
        extension = "." + extension

    matches = []

    try:
        for root, dirs, files in os.walk(directory):
            for filename in files:

                if extension and not filename.lower().endswith(extension.lower()):
                    continue

                matches.append(os.path.join(root, filename))

                if len(matches) >= 100:
                    break

            if len(matches) >= 100:
                break

        if not matches:
            return "No matching files were found."

        result = "\n".join(matches)

        return (
            f"Found {len(matches)} matching file(s):\n"
            f"{result}"
        )

    except Exception as e:
        return f"File search error: {str(e)}"


# =========================================================
# 7. FILE CREATION TOOL
# =========================================================

@tool
def create_file(file_path: str, content: str) -> str:
    """Create a text file; relative paths are saved under D:\\MSI\\AI."""

    try:
        target_path = Path(file_path).expanduser()
        if not target_path.is_absolute():
            target_path = DEFAULT_SAVE_DIRECTORY / target_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        if target_path.exists():
            return (
                "File already exists. No changes were made: "
                f"{target_path}"
            )

        with target_path.open("w", encoding="utf-8") as file:
            file.write(content)

        return f"File successfully created: {target_path}"

    except Exception as e:
        return f"File creation error: {str(e)}"


# =========================================================
# 8. SYSTEM INFORMATION TOOL
# =========================================================

@tool
def get_system_information() -> str:
    """Display operating system, processor and available memory information."""

    information = [
        f"Operating System: {platform.system()}",
        f"OS Version: {platform.version()}",
        f"Machine: {platform.machine()}",
        f"Processor: {platform.processor()}"
    ]

    try:
        import psutil

        memory = psutil.virtual_memory()

        information.append(
            f"Total RAM: {memory.total / (1024 ** 3):.2f} GB"
        )
        information.append(
            f"Available RAM: {memory.available / (1024 ** 3):.2f} GB"
        )

    except ImportError:
        information.append(
            "RAM information unavailable. Install psutil to display it."
        )

    return "\n".join(information)


# =========================================================
# 9. ADVANCED RAG SEARCH TOOL
# =========================================================

@tool
def rag_search(query: str) -> str:
    """
    Search the university knowledge base using the existing Advanced RAG
    pipeline. Use this for questions about university documents,
    academic information, modules, regulations and handbooks.
    """

    try:
        print("\n[EXECUTING] Advanced RAG Search...")

        chain = load_rag_chain()

        response = chain.invoke({"input": query})

        answer = response.get("answer", "No answer generated.")
        documents = response.get("context", [])
        telemetry = response.get("telemetry", {})

        sources = []

        for doc in documents:
            filename = doc.metadata.get("filename", "Unknown")
            page = doc.metadata.get("page")

            if page is not None:
                try:
                    page = int(page) + 1
                    source = f"{filename} (Page {page})"
                except (ValueError, TypeError):
                    source = filename
            else:
                source = filename

            if source not in sources:
                sources.append(source)

        source_text = (
            "\n".join(f"- {source}" for source in sources)
            if sources
            else "No source documents were returned."
        )

        return (
            f"RAG ANSWER:\n{answer}\n\n"
            f"SOURCE DOCUMENTS:\n{source_text}\n\n"
            f"RETRIEVAL INFORMATION:\n"
            f"Candidates retrieved: "
            f"{telemetry.get('candidates_retrieved', 0)}\n"
            f"Final chunks: {telemetry.get('final_chunks', 0)}\n"
            f"Knowledge graph facts: {telemetry.get('graph_facts', 0)}"
        )

    except Exception as e:
        return f"RAG search failed: {str(e)}"


@tool
def search_memory(query: str) -> str:
    """Search information the user shared in earlier conversations."""
    matches = search_memories(_active_session_id.get(), query)
    if not matches:
        return "No earlier conversation matched that search."

    return "\n".join(
        f"{role.capitalize()} previously said: {content}"
        for role, content in matches
    )


# =========================================================
# 10. REGISTER ALL TOOLS
# =========================================================

tools = [
    open_calculator,
    get_date_time,
    open_notepad_and_write,
    search_files,
    create_file,
    get_system_information,
    rag_search,
    search_memory,
    list_today_calendar_events,
    create_calendar_event,
]

tool_map = {
    selected_tool.name: selected_tool
    for selected_tool in tools
}

agent = llm.bind_tools(tools)


# =========================================================
# 11. AGENT EXECUTION
# =========================================================

SYSTEM_PROMPT = """
You are a helpful desktop AI agent.

You can use the tools provided to perform tasks.

IMPORTANT RULES:

1. CALCULATIONS:
   When the user asks for a calculation, use open_calculator.
   Do not calculate the answer yourself.

2. DATE AND TIME:
   When the user asks for the current date or time, use get_date_time.

3. NOTEPAD:
   When the user asks to open Notepad and write text, use
   open_notepad_and_write.

4. FILE SEARCH:
   When the user asks to find files, use search_files.
   Use the directory and extension supplied by the user.

5. FILE CREATION:
   When the user asks to create a file, use create_file.
   Pass the requested path and exact content.

6. SYSTEM INFORMATION:
   When the user asks about computer specifications, use
   get_system_information.

7. UNIVERSITY KNOWLEDGE:
   When the user asks questions about university documents,
   academic information, modules, regulations or handbooks,
   use rag_search.

8. RAG ANSWERS:
   Base university-related answers on the RAG tool output.
   Preserve the source document names and page numbers.
   Do not invent university rules or facts.
   If the RAG tool does not retrieve relevant information,
   clearly say that the available documents do not provide
   enough information.

9. CONVERSATION MEMORY:
   Conversation turns are saved between requests. When asked about
   information the user shared earlier, call search_memory before answering.

10. GOOGLE CALENDAR:
   Use list_today_calendar_events to check today's schedule.
   Use create_calendar_event to add an event. Confirm the requested
   title and date/time with the user if any details are unclear.
   For an all-day event, use YYYY-MM-DD dates without times. If the user
   gives only one date, pass it as the start date and leave the end date empty.
   For date ranges, treat the entered end date as inclusive.
   For timed events without an end time, use the default one-hour duration.

11. TOOL EXECUTION:
   Do not claim that an action was completed unless the
   corresponding tool reports success.

12. GENERAL QUESTIONS:
    Answer normally when no tool is required.
"""


def run_agent(question: str, session_id: str = "terminal") -> str:
    """Send a question to the agent and execute requested tools."""

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for role, content in get_recent_messages(session_id):
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=question))

    # Prevent endless tool-calling loops.
    session_token = _active_session_id.set(session_id)
    try:
        for step in range(10):

            response = agent.invoke(messages)
            messages.append(response)

            if not response.tool_calls:
                answer = response.content or "The agent returned no response."
                save_conversation_turn(session_id, question, answer)
                return answer

            for call in response.tool_calls:

                tool_name = call["name"]
                tool_arguments = call["args"]

                print(f"\n[TOOL SELECTED] {tool_name}")
                print(f"[TOOL ARGUMENTS] {tool_arguments}")

                selected_tool = tool_map.get(tool_name)

                if selected_tool is None:
                   result = f"Unknown tool: {tool_name}"
                else:
                   try:
                       result = selected_tool.invoke(tool_arguments)
                   except Exception as e:
                       result = f"Tool execution error: {str(e)}"

                print(f"[TOOL RESULT]\n{result}")

                messages.append(
                   ToolMessage(
                       content=str(result),
                       tool_call_id=call["id"]
                   )
                )

        answer = "The agent reached its maximum tool execution steps."
        save_conversation_turn(session_id, question, answer)
        return answer
    finally:
        _active_session_id.reset(session_token)


# =========================================================
# 12. TERMINAL CHAT INTERFACE
# =========================================================

if __name__ == "__main__":

    print("\n==========================================")
    print("       STUDENT AI AGENT")
    print("==========================================")
    print("Available tools:")
    print("1. Calculator")
    print("2. Date and Time")
    print("3. Notepad")
    print("4. File Search")
    print("5. File Creation")
    print("6. System Information")
    print("7. Advanced RAG Search")
    print("8. Conversation Memory")
    print("9. Google Calendar")
    print("------------------------------------------")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nYou: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("\nAgent stopped.")
            break

        if not question:
            continue

        answer = run_agent(question)

        print("\nAgent:", answer)
