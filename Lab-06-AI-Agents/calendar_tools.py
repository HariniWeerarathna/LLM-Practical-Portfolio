import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from langchain_core.tools import tool


SCOPES = ["https://www.googleapis.com/auth/calendar.events"]


def _timezone() -> ZoneInfo:
    return ZoneInfo(os.environ.get("NEXORA_TIMEZONE", "Asia/Colombo"))


def _parse_event_datetime(value: str, field_name: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            f"{field_name} must be an ISO datetime, for example "
            "'2026-11-24T14:30'."
        ) from error

    timezone = _timezone()
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone)
    return parsed.astimezone(timezone)


def _get_calendar_service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    base_dir = Path(__file__).resolve().parent
    credentials_path = Path(
        os.environ.get("NEXORA_GOOGLE_CREDENTIALS", str(base_dir / "credentials.json"))
    ).expanduser()
    token_path = Path(
        os.environ.get(
            "NEXORA_GOOGLE_TOKEN",
            str(Path.home() / ".nexora-ai" / "google-token.json"),
        )
    ).expanduser()

    if not credentials_path.is_file():
        raise FileNotFoundError(
            "Google Calendar is not configured. Download an OAuth desktop-app "
            f"client file and save it as {credentials_path}, or set "
            "NEXORA_GOOGLE_CREDENTIALS to its path."
        )

    token_path.parent.mkdir(parents=True, exist_ok=True)
    credentials = None
    if token_path.is_file():
        credentials = Credentials.from_authorized_user_file(
            str(token_path), SCOPES
        )

    if credentials and credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())

    if not credentials or not credentials.valid:
        flow = InstalledAppFlow.from_client_secrets_file(
            str(credentials_path), SCOPES
        )
        credentials = flow.run_local_server(port=0)

    token_path.write_text(credentials.to_json(), encoding="utf-8")
    return build("calendar", "v3", credentials=credentials, cache_discovery=False)


@tool
def list_today_calendar_events() -> str:
    """List events on the user's primary Google Calendar for today."""
    timezone = _timezone()
    now = datetime.now(timezone)
    start_of_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end_of_day = start_of_day + timedelta(days=1)

    try:
        response = (
            _get_calendar_service()
            .events()
            .list(
                calendarId="primary",
                timeMin=start_of_day.isoformat(),
                timeMax=end_of_day.isoformat(),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
    except Exception as error:
        return f"Could not read Google Calendar: {error}"

    events = response.get("items", [])
    if not events:
        return "There are no events on your calendar today."

    lines = []
    for event in events:
        start = event.get("start", {})
        event_time = start.get("dateTime", start.get("date", "Time unavailable"))
        if "T" in event_time:
            parsed_start = datetime.fromisoformat(
                event_time.replace("Z", "+00:00")
            ).astimezone(timezone)
            event_time = parsed_start.strftime("%I:%M %p")
        lines.append(f"- {event_time}: {event.get('summary', '(untitled event)')}")
    return "\n".join(lines)


@tool
def create_calendar_event(
    title: str,
    start_datetime: str,
    end_datetime: str,
    description: str = "",
) -> str:
    """Create a Google Calendar event using ISO datetimes in the configured timezone."""
    try:
        if not title.strip():
            return "Event title cannot be empty."
        start = _parse_event_datetime(start_datetime, "start_datetime")
        end = _parse_event_datetime(end_datetime, "end_datetime")
        if end <= start:
            return "Event end_datetime must be later than start_datetime."

        timezone = _timezone()
        event = {
            "summary": title.strip(),
            "description": description,
            "start": {
                "dateTime": start.isoformat(),
                "timeZone": str(timezone),
            },
            "end": {
                "dateTime": end.isoformat(),
                "timeZone": str(timezone),
            },
        }
        created = (
            _get_calendar_service()
            .events()
            .insert(calendarId="primary", body=event)
            .execute()
        )
    except Exception as error:
        return f"Could not create Google Calendar event: {error}"

    return (
        f"Created calendar event '{created.get('summary', title)}' "
        f"({start.strftime('%Y-%m-%d %I:%M %p')} to {end.strftime('%I:%M %p')})."
    )
