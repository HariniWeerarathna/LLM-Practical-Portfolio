import uuid
from pathlib import Path
from datetime import datetime

import streamlit as st

from desktop_actions import (
    DEFAULT_SAVE_DIRECTORY,
    create_text_file,
    write_notepad_text,
)
from memory_store import clear_conversation, save_conversation_turn, search_memories


st.set_page_config(
    page_title="Nexora AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = uuid.uuid4().hex
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True
if "latest_calculation" not in st.session_state:
    st.session_state.latest_calculation = ""
if "latest_calendar_result" not in st.session_state:
    st.session_state.latest_calendar_result = ""
if "rag_upload_status" not in st.session_state:
    st.session_state.rag_upload_status = []
if "data_upload_status" not in st.session_state:
    st.session_state.data_upload_status = []
if "sync_status" not in st.session_state:
    st.session_state.sync_status = ""
if "index_status" not in st.session_state:
    st.session_state.index_status = "Not Indexed"
if "last_sync_time" not in st.session_state:
    st.session_state.last_sync_time = ""


def record_direct_tool_result(question: str, answer: str) -> None:
    st.session_state.messages.extend(
        [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    )
    save_conversation_turn(
        st.session_state.conversation_id,
        question,
        answer,
    )


def process_data_uploads() -> None:
    uploaded_documents = st.session_state.get("data_document_upload") or []
    if not uploaded_documents:
        return

    from ingest import ingest_document

    upload_results = []
    for uploaded_document in uploaded_documents:
        with st.spinner(f"Processing {uploaded_document.name}..."):
            try:
                status = ingest_document(uploaded_document)
            except Exception as error:
                upload_results.append(
                    ("error", f"{uploaded_document.name}: {error}")
                )
            else:
                result_type = (
                    "success"
                    if status.startswith("Successfully indexed")
                    else "info"
                    if status.startswith("Already indexed")
                    else "error"
                )
                upload_results.append(
                    (result_type, f"{uploaded_document.name}: {status}")
                )
                if status.startswith("Successfully indexed"):
                    st.session_state.index_status = "Indexed"
    st.session_state.data_upload_status = upload_results


def render_calculator_actions() -> None:
    st.markdown(
        '<div class="calculator-suggestions-caption">'
        "Quick Calculation Suggestions</div>",
        unsafe_allow_html=True,
    )
    calculation_to_run = None
    suggestion_columns = st.columns(3, gap="small")
    calculations = (
        ("25 × 4", "25 * 4"),
        ("100 × 5", "100 * 5"),
        ("250 ÷ 5", "250 / 5"),
    )
    for column, (label, expression) in zip(suggestion_columns, calculations):
        with column:
            if st.button(
                label,
                key=f"calculation_{label}",
                use_container_width=True,
            ):
                calculation_to_run = expression

    with st.form(
        "calculator_inline_form",
        border=False,
        enter_to_submit=True,
    ):
        input_column, button_column = st.columns([3, 2], gap="small")
        with input_column:
            custom_expression = st.text_input(
                "Calculation",
                placeholder="Enter any calculation...",
                key="custom_calculation",
                label_visibility="collapsed",
            )
        with button_column:
            calculate = st.form_submit_button("Calculate", use_container_width=True)
    if calculate:
        calculation_to_run = custom_expression.strip()

    if calculation_to_run is not None:
        if not calculation_to_run:
            st.error("Enter a calculation first.")
        else:
            try:
                from agent import open_calculator

                calculation_result = open_calculator.invoke(
                    {"expression": calculation_to_run}
                )
            except Exception as error:
                calculation_result = f"Calculation failed: {error}"
            st.session_state.latest_calculation = calculation_result
            record_direct_tool_result(
                f"Calculate {calculation_to_run}",
                calculation_result,
            )
            st.rerun()

    if st.session_state.latest_calculation:
        st.markdown(f"**Result:** {st.session_state.latest_calculation}")


def render_memory_actions() -> None:
    from memory_store import get_recent_messages

    stored_messages = get_recent_messages(
        st.session_state.conversation_id,
        limit=200,
    )
    st.markdown(
        '<div class="memory-status-caption">'
        f"Conversation · {len(stored_messages)} saved messages</div>",
        unsafe_allow_html=True,
    )
    if st.button(
        "Start Conversation",
        key="memory_start_conversation",
        use_container_width=True,
    ):
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm your AI agent. Tell me something you'd like me "
                    "to remember, or ask me anything."
                ),
            }
        )
        st.rerun()

    with st.form("memory_search_form", border=False):
        memory_query = st.text_input(
            "Search memories",
            placeholder="Search your conversation...",
            key="memory_search_query",
            label_visibility="collapsed",
        )
        search_memory_button = st.form_submit_button("Search Memory")
    if search_memory_button:
        st.session_state.memory_search_results = search_memories(
            st.session_state.conversation_id,
            memory_query,
        )

    memory_results = st.session_state.get("memory_search_results")
    if memory_results is not None:
        if memory_results:
            for role, content in memory_results:
                st.markdown(f"**{role.capitalize()}:** {content}")
        elif search_memory_button:
            st.caption("No matching memories found.")
    elif stored_messages:
        st.markdown("**Recent memories**")
        for role, content in stored_messages[-6:]:
            st.markdown(f"**{role.capitalize()}:** {content}")
    else:
        st.caption("No saved conversation messages yet.")


def render_rag_actions() -> None:
    rag_question_to_run = None
    rag_suggestions = (
        ("Courses", "What courses and degree programmes are described in the university documents?"),
        ("Subjects", "Explain the subjects described in the university documents."),
        ("Admission Requirements", "What are the admission requirements in the university documents?"),
    )
    for label, prompt in rag_suggestions:
        if st.button(
            label,
            key=f"rag_suggestion_{label}",
            use_container_width=True,
        ):
            rag_question_to_run = prompt

    with st.form(
        "rag_question_form",
        border=False,
        enter_to_submit=True,
    ):
        input_column, button_column = st.columns([4, 2], gap="small")
        with input_column:
            custom_rag_question = st.text_input(
                "University document question",
                placeholder="Ask anything about university documents...",
                key="custom_rag_question",
                label_visibility="collapsed",
            )
        with button_column:
            ask_rag = st.form_submit_button("Ask", use_container_width=True)
    if ask_rag:
        rag_question_to_run = custom_rag_question.strip()

    if rag_question_to_run is not None:
        if not rag_question_to_run:
            st.error("Enter a question about your university documents.")
        else:
            with st.spinner("Searching your university documents..."):
                try:
                    from agent import rag_search

                    rag_answer = rag_search.invoke({"query": rag_question_to_run})
                except Exception as error:
                    rag_answer = f"RAG search failed: {error}"
            record_direct_tool_result(rag_question_to_run, rag_answer)
            st.rerun()

    if st.button(
        "Manage indexed documents",
        key="toggle_indexed_documents",
    ):
        st.session_state.show_indexed_documents = not st.session_state.get(
            "show_indexed_documents",
            False,
        )
    if st.session_state.get("show_indexed_documents", False):
        from ingest import list_indexed_documents, remove_indexed_document

        try:
            indexed_documents = list_indexed_documents()
        except Exception as error:
            st.error(f"Could not load indexed documents: {error}")
        else:
            if not indexed_documents:
                st.caption("No documents are indexed yet.")
            else:
                document_labels = [
                    f"{document['filename']} ({document['chunks']} chunks, "
                    f"{str(document['file_hash'])[:8]})"
                    for document in indexed_documents
                ]
                selected_document_label = st.selectbox(
                    "Indexed documents",
                    document_labels,
                    key="indexed_document_selection",
                )
                selected_document = indexed_documents[
                    document_labels.index(selected_document_label)
                ]
                if st.button(
                    "Remove selected document",
                    key="remove_indexed_document",
                ):
                    try:
                        removal_status = remove_indexed_document(
                            str(selected_document["file_hash"])
                        )
                    except Exception as error:
                        st.error(f"Could not remove document: {error}")
                    else:
                        st.success(removal_status)

def render_calendar_actions() -> None:
    calendar_columns = st.columns(2, gap="small")
    with calendar_columns[0]:
        if st.button("Today's Events", key="calendar_today", use_container_width=True):
            from calendar_tools import list_today_calendar_events

            calendar_result = list_today_calendar_events.invoke({})
            st.session_state.latest_calendar_result = calendar_result
            record_direct_tool_result(
                "Show today's Google Calendar events",
                calendar_result,
            )
            st.rerun()
    with calendar_columns[1]:
        if st.button("Create Event", key="calendar_create_event"):
            st.session_state.show_calendar_event_form = not st.session_state.get(
                "show_calendar_event_form",
                False,
            )

    if st.session_state.get("show_calendar_event_form", False):
        with st.form("calendar_event_form", border=False):
            event_title = st.text_input(
                "Event title",
                key="calendar_event_title",
            )
            event_description = st.text_input(
                "Description",
                key="calendar_event_description",
            )
            st.caption(
                "Timed: YYYY-MM-DDTHH:MM (e.g. 2026-12-03T14:30). "
                "All-day: YYYY-MM-DD. Leave End blank for one day; timed "
                "events default to 1 hour."
            )
            start_column, end_column = st.columns(2, gap="small")
            with start_column:
                event_start = st.text_input(
                    "Start date / time",
                    key="calendar_event_start",
                )
            with end_column:
                event_end = st.text_input(
                    "End date / time",
                    key="calendar_event_end",
                )
            create_event = st.form_submit_button(
                "Save Event",
                use_container_width=True,
            )
        if create_event:
            from calendar_tools import create_calendar_event

            calendar_result = create_calendar_event.invoke(
                {
                    "title": event_title,
                    "start_datetime": event_start,
                    "end_datetime": event_end,
                    "description": event_description,
                }
            )
            st.session_state.latest_calendar_result = calendar_result
            event_schedule = (
                f"({event_start})"
                if not event_end.strip()
                else f"({event_start} to {event_end})"
            )
            record_direct_tool_result(
                f"Create calendar event: {event_title} {event_schedule}",
                calendar_result,
            )
            st.rerun()

    if st.session_state.latest_calendar_result:
        with st.expander("Latest calendar result", expanded=False):
            st.markdown(st.session_state.latest_calendar_result)


palette = {
    "background": "#080d1b" if st.session_state.dark_mode else "#f6f8fc",
    "sidebar": "#111629" if st.session_state.dark_mode else "#ffffff",
    "surface": "#121a2e" if st.session_state.dark_mode else "#ffffff",
    "surface_alt": "#172039" if st.session_state.dark_mode else "#f1f5fa",
    "text": "#f2f4ff" if st.session_state.dark_mode else "#1e293b",
    "muted": "#b9c3d9" if st.session_state.dark_mode else "#64748b",
    "border": "#293450" if st.session_state.dark_mode else "#e2e8f0",
    "panel_border": "#303b5c" if st.session_state.dark_mode else "#e2e8f0",
    "accent": "#a78bfa" if st.session_state.dark_mode else "#526ce5",
    "accent_blue": "#438bff",
    "theme_button_background": (
        "linear-gradient(135deg, #6d28d9, #315eea)"
        if st.session_state.dark_mode
        else "#ffffff"
    ),
    "calculator_card": "#24163d" if st.session_state.dark_mode else "#f0eaff",
    "memory_card": "#10312f" if st.session_state.dark_mode else "#e5faf3",
    "rag_card": "#112b52" if st.session_state.dark_mode else "#e9f4ff",
    "calendar_card": "#3e291b" if st.session_state.dark_mode else "#fff2e4",
    "calculator_border": "#864bd1" if st.session_state.dark_mode else "#e2d9f3",
    "memory_border": "#238575" if st.session_state.dark_mode else "#cfeee2",
    "rag_border": "#3479d2" if st.session_state.dark_mode else "#cfe5fa",
    "calendar_border": "#a66b35" if st.session_state.dark_mode else "#f3dec2",
    "card_shadow": (
        "0 6px 16px rgba(0, 0, 0, .22)"
        if st.session_state.dark_mode
        else "0 6px 16px rgba(31, 41, 55, .05)"
    ),
}

st.markdown(
    f"""
    <style>
    .stApp {{
        background: {palette["background"]};
        color: {palette["text"]};
    }}
    header[data-testid="stHeader"], [data-testid="stBottom"] {{
        background: {palette["background"]};
    }}
    [data-testid="stBottom"] > div {{
        background: {palette["background"]} !important;
    }}
    [data-testid="stSidebar"] {{
        background: {palette["sidebar"]};
        border-right: 1px solid {palette["border"]};
        width: 300px !important;
        min-width: 300px !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1rem;
    }}
    [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
        display: none !important;
    }}
    [data-testid="stSidebarCollapseButton"],
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {{
        color: {palette["text"]} !important;
    }}
    .block-container {{
        max-width: 1440px;
        padding: 3.3rem 1.5rem 1.5rem;
    }}
    .st-key-chat_panel {{
        border: 1.5px solid {palette["panel_border"]} !important;
        border-radius: 15px;
        background-color: {palette["surface"]} !important;
        padding-top: 1rem !important;
        padding-bottom: 1.5rem !important;
    }}
    [data-testid="stExpander"],
    [data-testid="stExpander"] details,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
        border-color: {palette["border"]} !important;
        border-radius: 10px;
        background-color: {palette["surface"]} !important;
        color: {palette["text"]} !important;
    }}
    [data-testid="stVerticalBlock"] {{
        gap: .55rem;
    }}
    [data-testid="stSidebar"] [data-testid="stForm"] {{
        padding: .45rem !important;
    }}
    [data-testid="stSidebar"] [data-testid="stForm"] [data-testid="stVerticalBlock"] {{
        gap: .3rem;
    }}
    [data-testid="stSidebar"] [data-testid="stForm"] label {{
        margin-bottom: 0 !important;
    }}
    .stMarkdown p {{
        margin-bottom: .25rem;
    }}
    h1, h2, h3, p, label {{
        color: {palette["text"]};
    }}
    .feature-title {{
        color: {palette["text"]};
        font-size: 1.05rem;
        font-weight: 700;
        margin: .1rem 0 .6rem 0;
    }}
    .chat-panel-title {{
        color: {palette["text"]};
        font-weight: 700;
        margin-bottom: .65rem;
    }}
    .st-key-feature_grid {{
        margin-top: .55rem;
    }}
    .st-key-feature_card_calculator {{
        background: {palette["calculator_card"]};
    }}
    .st-key-feature_card_memory {{
        background: {palette["memory_card"]};
    }}
    .st-key-feature_card_rag {{
        background: {palette["rag_card"]};
    }}
    .st-key-feature_card_calendar {{
        background: {palette["calendar_card"]};
    }}
    .st-key-feature_card_calculator,
    .st-key-feature_card_memory,
    .st-key-feature_card_rag,
    .st-key-feature_card_calendar {{
        height: auto;
        border-radius: 16px;
        min-height: 150px;
        max-height: none;
        overflow: visible;
        box-shadow: {palette["card_shadow"]};
    }}
    .st-key-feature_card_calculator {{
        border: 1.5px solid {palette["calculator_border"]} !important;
    }}
    .st-key-feature_card_memory {{
        border: 1.5px solid {palette["memory_border"]} !important;
    }}
    .st-key-feature_card_rag {{
        border: 1.5px solid {palette["rag_border"]} !important;
    }}
    .st-key-feature_card_calendar {{
        border: 1.5px solid {palette["calendar_border"]} !important;
    }}
    .st-key-feature_card_rag .stButton > button {{
        white-space: nowrap;
        word-break: keep-all;
        overflow-wrap: normal;
    }}
    [data-testid="stFileUploaderDropzone"] {{
        min-height: 0;
        padding: 0;
        border: 0;
        background: transparent;
    }}
    [data-testid="stFileUploaderDropzoneInstructions"] {{
        display: none;
    }}
    .st-key-data_document_upload [data-testid="stFileUploaderDropzone"] button {{
        width: 100%;
        min-height: 2rem;
        height: auto;
        padding: .25rem .55rem;
        display: flex;
        align-items: center;
        justify-content: center;
        position: relative;
        border-radius: 9px;
        border: 1px solid {palette["border"]};
        color: transparent;
        background: {palette["surface"]};
        font-size: 0;
    }}
    .st-key-data_document_upload [data-testid="stFileUploaderDropzone"] button * {{
        color: transparent !important;
        font-size: 0 !important;
    }}
    .st-key-data_document_upload [data-testid="stFileUploaderDropzone"] button::after {{
        content: "📥 Upload Data";
        color: {palette["text"]};
        font-size: .82rem;
        text-align: center;
        white-space: nowrap;
        position: absolute;
        left: 50%;
        top: 50%;
        transform: translate(-50%, -50%);
        pointer-events: none;
    }}
    .st-key-data_document_upload [data-testid="stFileUploaderDropzone"] button:hover {{
        border-color: {palette["accent"]};
        color: {palette["accent"]};
    }}
    .brand-mark {{
        display: inline-flex;
        width: 42px;
        height: 42px;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        color: #fff;
        font-size: 1.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, {palette["accent"]}, {palette["accent_blue"]});
    }}
    .brand-name {{
        color: {palette["text"]};
        font-size: 1.25rem;
        font-weight: 800;
        margin-top: .65rem;
    }}
    .brand-tagline {{
        color: {palette["muted"]};
        font-size: .9rem;
        margin-bottom: 1.5rem;
    }}
    .calculator-suggestions-caption {{
        color: {palette["muted"]};
        font-size: .85rem;
        margin-bottom: .8rem;
    }}
    .memory-status-caption {{
        color: {palette["muted"]};
        font-size: .85rem;
        margin-bottom: .8rem;
    }}
    .hero-title {{
        color: {palette["text"]};
        font-size: clamp(1.8rem, 3vw, 2.5rem);
        font-weight: 800;
        letter-spacing: -.04em;
        margin: .4rem 0 .55rem;
    }}
    .brand-accent,
    .hero-title span {{
        background: linear-gradient(90deg, {palette["accent"]}, {palette["accent_blue"]});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .hero-copy {{
        color: {palette["muted"]};
        margin-bottom: 1.1rem;
    }}
    div[data-testid="stChatMessage"] {{
        background: {palette["surface_alt"]};
        border: 1px solid {palette["border"]};
        border-radius: 13px;
        padding: .55rem .75rem;
    }}
    div[data-testid="stChatMessage"] li,
    div[data-testid="stChatMessage"] li p {{
        color: {palette["text"]} !important;
    }}
    [data-testid="stChatInput"] {{
        background: {palette["surface"]};
        border: 1px solid {palette["border"]};
        border-radius: 14px;
    }}
    [data-testid="stChatInput"] > div {{
        background: {palette["surface"]} !important;
        border-color: {palette["border"]} !important;
    }}
    [data-testid="stChatInput"] textarea {{
        color: {palette["text"]};
    }}
    input::placeholder,
    textarea::placeholder {{
        color: {palette["muted"]} !important;
        opacity: 1;
    }}
    .stTextArea [data-testid="InputInstructions"] {{
        display: none !important;
    }}
    [data-testid="stChatInputSubmitButton"] {{
        background: linear-gradient(135deg, {palette["accent"]}, {palette["accent_blue"]}) !important;
        border: 0 !important;
        color: #ffffff !important;
    }}
    [data-testid="stChatInputSubmitButton"] svg {{
        color: #ffffff !important;
        fill: #ffffff !important;
    }}
    .stButton > button,
    [data-testid="stFormSubmitButton"] button {{
        min-height: 2rem;
        height: auto;
        padding: .25rem .55rem;
        border-radius: 9px;
        border: 1px solid {palette["border"]} !important;
        color: {palette["text"]} !important;
        background: {palette["surface"]} !important;
        font-size: .82rem;
        white-space: normal;
    }}
    .stButton > button p,
    [data-testid="stFormSubmitButton"] button p {{
        color: {palette["text"]} !important;
    }}
    [data-testid="stSidebar"] .stButton > button,
    [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {{
        width: 100%;
    }}
    [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {{
        border: 2px solid {palette["accent"]} !important;
    }}
    input:focus,
    textarea:focus {{
        border-color: {palette["accent"]} !important;
        box-shadow: 0 0 0 1px {palette["accent"]} !important;
        outline: none !important;
    }}
    .stButton > button .stMarkdownEllipsis,
    button[data-testid="stPopoverButton"] .stMarkdownEllipsis {{
        display: block;
        overflow: visible;
        text-overflow: clip;
        white-space: normal;
    }}
    .stButton > button .stMarkdownEllipsis p,
    button[data-testid="stPopoverButton"] .stMarkdownEllipsis p {{
        white-space: normal !important;
    }}
    .stButton > button [data-testid="stMarkdownContainer"],
    button[data-testid="stPopoverButton"] [data-testid="stMarkdownContainer"] {{
        overflow: visible;
    }}
    .stButton > button:hover {{
        border-color: {palette["accent"]};
        color: {palette["accent"]};
    }}
    .st-key-theme_toggle .stButton > button {{
        background: {palette["theme_button_background"]} !important;
        border-color: {palette["accent"]} !important;
        color: {"#ffffff" if st.session_state.dark_mode else palette["text"]} !important;
        box-shadow: {"0 0 16px rgba(124, 92, 246, .28)" if st.session_state.dark_mode else "none"};
    }}
    [data-testid="stPopover"] > button {{
        min-height: 2rem;
    }}
    input, textarea {{
        border-radius: 9px !important;
        background: {palette["surface"]} !important;
        color: {palette["text"]} !important;
        border-color: {palette["border"]} !important;
    }}
    @media (max-width: 1350px) {{
        .st-key-feature_grid [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap;
        }}
        .st-key-feature_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
            flex: 1 1 calc(50% - .5rem) !important;
            width: calc(50% - .5rem) !important;
            min-width: calc(50% - .5rem) !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="brand-mark">N</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="brand-name">NEXORA <span class="brand-accent">AI</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-tagline">Your Intelligent University Assistant</div>',
        unsafe_allow_html=True,
    )
    control_columns = st.columns(2, gap="small")
    with control_columns[0]:
        current_theme_label = "🌙 Dark" if st.session_state.dark_mode else "☀️ Light"
        if st.button(
            current_theme_label,
            key="theme_toggle",
            use_container_width=True,
        ):
            st.session_state.dark_mode = not st.session_state.dark_mode
            st.rerun()
    with control_columns[1]:
        if st.button("🗑️ Clear Chat", key="clear_chat", use_container_width=True):
            clear_conversation(st.session_state.conversation_id)
            st.session_state.messages = []
            st.session_state.latest_calculation = ""
            st.session_state.latest_calendar_result = ""
            st.session_state.pop("memory_search_results", None)
            st.rerun()

    st.markdown("---")
    st.markdown("### ⚡ Quick Tools")
    with st.expander("📝 Notepad", expanded=False):
        with st.form("notepad_form", clear_on_submit=False):
            notepad_text = st.text_area(
                "Text to write",
                placeholder="Write the text to send to Notepad...",
                height=100,
                key="notepad_text",
            )
            save_notepad_copy = st.checkbox(
                "Also save a copy as a file",
                key="save_notepad_copy",
            )
            file_name_column, save_directory_column = st.columns(2, gap="small")
            with file_name_column:
                notepad_file_name = st.text_input(
                    "Save as",
                    value="note.txt",
                    key="notepad_file_name",
                )
            with save_directory_column:
                notepad_save_directory = st.text_input(
                    "Save location",
                    value=str(DEFAULT_SAVE_DIRECTORY),
                    key="notepad_save_directory",
                )
            open_notepad = st.form_submit_button(
                "Open Notepad",
                use_container_width=True,
            )

        if open_notepad:
            if not notepad_text.strip():
                st.error("Enter some text for Notepad.")
            else:
                try:
                    result = write_notepad_text(notepad_text)
                except Exception as error:
                    st.error(f"Could not open Notepad: {error}")
                else:
                    if result.startswith("Opened Notepad"):
                        st.success(result)
                        if save_notepad_copy:
                            if (
                                not notepad_file_name.strip()
                                or Path(notepad_file_name.strip()).name
                                != notepad_file_name.strip()
                            ):
                                st.error("Enter a file name only, without a folder path.")
                            elif not notepad_save_directory.strip():
                                st.error("Enter a folder to save the Notepad file in.")
                            else:
                                notepad_path = (
                                    Path(notepad_save_directory.strip()).expanduser()
                                    / notepad_file_name.strip()
                                )
                                save_result = create_text_file(
                                    str(notepad_path),
                                    notepad_text,
                                )
                                if save_result.startswith("File successfully created:"):
                                    st.success(save_result)
                                else:
                                    st.error(save_result)
                    else:
                        st.error(result)

    with st.expander("📄 File Creation", expanded=False):
        with st.form("file_creation_form", clear_on_submit=False):
            file_name_column, file_directory_column = st.columns(2, gap="small")
            with file_name_column:
                file_name = st.text_input(
                    "File name",
                    value="test.txt",
                    key="file_name",
                )
            with file_directory_column:
                file_directory = st.text_input(
                    "Save location",
                    value=str(DEFAULT_SAVE_DIRECTORY),
                    key="file_directory",
                )
            file_content = st.text_area(
                "File content",
                placeholder="Enter the content to save in your file...",
                height=100,
                key="file_content",
            )
            create_file = st.form_submit_button(
                "Create File",
                use_container_width=True,
            )

        if create_file:
            normalized_name = file_name.strip()
            if not normalized_name:
                st.error("Enter a file name.")
            elif Path(normalized_name).name != normalized_name or normalized_name in {".", ".."}:
                st.error("Enter a file name only, without a folder path.")
            elif not file_directory.strip():
                st.error("Enter a folder to save the file in.")
            else:
                target_path = Path(file_directory.strip()).expanduser() / normalized_name
                try:
                    result = create_text_file(str(target_path), file_content)
                except Exception as error:
                    st.error(f"Could not create the file: {error}")
                else:
                    if result.startswith("File successfully created:"):
                        st.success(result)
                    else:
                        st.error(result)

    quick_tools = [
        ("🕒  Date & Time", "What is the current date and time?"),
        ("🔎  File Search", "Find PDF files in D:\\MSC AI"),
        ("💻  System Information", "Show my computer specifications"),
    ]
    for index, (label, prompt) in enumerate(quick_tools):
        if st.button(label, key=f"quick_{index}", use_container_width=True):
            st.session_state.pending_question = prompt

    st.markdown("---")
    st.markdown("### 📂 Data")
    uploaded_documents = st.file_uploader(
        "Upload Data",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="data_document_upload",
        on_change=process_data_uploads,
        label_visibility="collapsed",
    )
    if uploaded_documents:
        st.caption("Selected files")
        for uploaded_document in uploaded_documents:
            st.caption(uploaded_document.name)

    for status_type, status_message in st.session_state.data_upload_status:
        getattr(st, status_type)(status_message)

    if st.button(
        "🔄 Sync Data",
        key="sync_data",
        use_container_width=True,
    ):
        st.session_state.index_status = "Indexing"
        try:
            from ingest import DATA_DIR, ingest_document

            class LocalDocument:
                def __init__(self, path):
                    self.name = path.name
                    self._bytes = path.read_bytes()

                def getvalue(self):
                    return self._bytes

            new_count = 0
            supported = {".pdf", ".docx", ".txt"}
            for path in sorted(DATA_DIR.iterdir()):
                if path.is_file() and path.suffix.lower() in supported:
                    with st.spinner(f"Syncing {path.name}..."):
                        status = ingest_document(LocalDocument(path))
                        if status.startswith("Successfully indexed"):
                            new_count += 1
            st.session_state.last_sync_time = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            st.session_state.sync_status = (
                f"{new_count} new document(s) added"
            )
            st.session_state.index_status = "Indexed"
        except Exception as error:
            st.session_state.sync_status = f"Sync failed: {error}"
            st.session_state.index_status = "Not Indexed"

    if st.session_state.sync_status:
        status_type = "error" if "failed" in st.session_state.sync_status.lower() else "success"
        getattr(st, status_type)(st.session_state.sync_status)
    if st.session_state.last_sync_time:
        st.caption(f"Last sync: {st.session_state.last_sync_time}")

    if st.button(
        "🔃 Rebuild Index",
        key="rebuild_index",
        use_container_width=True,
    ):
        st.session_state.index_status = "Indexing"
        try:
            from ingest import DATA_DIR, ingest_document

            class LocalDocument:
                def __init__(self, path):
                    self.name = path.name
                    self._bytes = path.read_bytes()

                def getvalue(self):
                    return self._bytes

            progress = st.progress(0)
            supported = {".pdf", ".docx", ".txt"}
            paths = [
                path for path in sorted(DATA_DIR.iterdir())
                if path.is_file() and path.suffix.lower() in supported
            ]
            for index, path in enumerate(paths, start=1):
                ingest_document(LocalDocument(path))
                progress.progress(index / len(paths) if paths else 1)
            st.session_state.index_status = "Indexed"
            st.success("Index rebuild complete.")
        except Exception as error:
            st.session_state.index_status = "Not Indexed"
            st.error(f"Index rebuild failed: {error}")

    status = st.session_state.index_status
    status_icon = (
        "🟢" if status == "Indexed"
        else "🟡" if status == "Indexing"
        else "🔴"
    )
    st.caption(f"Indexed Status: {status_icon} {status}")

    st.markdown("---")
    st.markdown("### ⚙️ System Information")
    st.caption("AI Model: llama3.2:3b")
    st.caption("LLM Provider: Ollama")
    st.caption("Framework: LangChain")
    st.caption("Knowledge Base: Advanced RAG")

    st.caption("Powered by Ollama & LangChain")

st.markdown(
    f'<div class="hero-title" style="color:{palette["text"]}">'
    "Welcome to <span>NEXORA AI</span> 👋</div>",
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="hero-copy" style="color:{palette["muted"]}">'
    "Your all-in-one AI Agent powered by Ollama</div>",
    unsafe_allow_html=True,
)
with st.container(border=True, key="chat_panel"):
    st.markdown(
        '<div class="chat-panel-title">✦ &nbsp; How can I help you today?</div>',
        unsafe_allow_html=True,
    )
    if st.session_state.messages:
        with st.container(height=260):
            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
    else:
        st.caption("Ask Nexora anything — calculate, remember, search and more.")

with st.container(key="feature_grid"):
    feature_columns = st.columns(4, gap="small")

    with feature_columns[0]:
        with st.container(border=True, key="feature_card_calculator"):
            st.markdown(
                '<div class="feature-title">🧮 &nbsp; Calculator Agent</div>',
                unsafe_allow_html=True,
            )
            st.caption("Perform calculations instantly")
            st.markdown('<div style="height: 12px"></div>', unsafe_allow_html=True)
            with st.expander(
                "Quick actions",
                expanded=False,
                key="feature_actions_calculator",
                on_change="rerun",
            ):
                if st.session_state.get("feature_actions_calculator", False):
                    render_calculator_actions()

    with feature_columns[1]:
        with st.container(border=True, key="feature_card_memory"):
            st.markdown(
                '<div class="feature-title">🧠 &nbsp; Smart Memory</div>',
                unsafe_allow_html=True,
            )
            st.caption("Remember what matters")
            st.markdown('<div style="height: 12px"></div>', unsafe_allow_html=True)
            with st.expander(
                "Quick actions",
                expanded=False,
                key="feature_actions_memory",
                on_change="rerun",
            ):
                if st.session_state.get("feature_actions_memory", False):
                    render_memory_actions()

    with feature_columns[2]:
        with st.container(border=True, key="feature_card_rag"):
            st.markdown(
                '<div class="feature-title">🏛️ &nbsp; University RAG</div>',
                unsafe_allow_html=True,
            )
            st.caption("Find university information")
            st.markdown('<div style="height: 12px"></div>', unsafe_allow_html=True)
            with st.expander(
                "Quick actions",
                expanded=False,
                key="feature_actions_rag",
                on_change="rerun",
            ):
                if st.session_state.get("feature_actions_rag", False):
                    render_rag_actions()

    with feature_columns[3]:
        with st.container(border=True, key="feature_card_calendar"):
            st.markdown(
                '<div class="feature-title">📅 &nbsp; Google Calendar</div>',
                unsafe_allow_html=True,
            )
            st.caption("Check schedule and create events")
            st.markdown('<div style="height: 12px"></div>', unsafe_allow_html=True)
            with st.expander(
                "Quick actions",
                expanded=False,
                key="feature_actions_calendar",
                on_change="rerun",
            ):
                if st.session_state.get("feature_actions_calendar", False):
                    render_calendar_actions()

if st.session_state.messages:
    with st.expander(
        f"Conversation history ({len(st.session_state.messages)})",
        expanded=False,
    ):
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

question = st.chat_input("Ask Nexora anything...")
if "pending_question" in st.session_state:
    question = st.session_state.pop("pending_question")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    try:
        from agent import run_agent

        answer = run_agent(
            question,
            session_id=st.session_state.conversation_id,
        )
    except Exception as error:
        answer = f"⚠️ Something went wrong while processing your request.\n\nError: {error}"

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()
