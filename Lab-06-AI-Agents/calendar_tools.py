import os
from datetime import date, datetime, timedelta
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
            f"{field_name} must be an ISO date or datetime, for example "
            "'2026-11-24' or '2026-11-24T14:30'."
        ) from error

    timezone = _timezone()
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone)
    return parsed.astimezone(timezone)


def _parse_event_date(value: str) -> date | None:
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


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
    end_datetime: str = "",
    description: str = "",
) -> str:
    """Create an all-day event from ISO dates or a timed event from ISO datetimes.

    Timed events without an end default to one hour.
    """
    try:
        if not title.strip():
            return "Event title cannot be empty."
        if not start_datetime.strip():
            return "Enter a start date or datetime."

        start_date = _parse_event_date(start_datetime)
        timed_start = None
        timed_end = None
        if not end_datetime.strip():
            if start_date is None:
                timed_start = _parse_event_datetime(
                    start_datetime,
                    "start_datetime",
                )
                timed_end = timed_start + timedelta(hours=1)
                end_date = None
            else:
                end_date = start_date
        else:
            end_date = _parse_event_date(end_datetime)

        all_day_start = None
        all_day_end = None
        if (start_date is None) != (end_date is None):
            return (
                "Enter dates for both fields for an all-day event, or include "
                "times for both fields."
            )

        if start_date is not None and end_date is not None:
            all_day_start, all_day_end = start_date, end_date
        else:
            start = timed_start or _parse_event_datetime(
                start_datetime,
                "start_datetime",
            )
            end = timed_end or _parse_event_datetime(
                end_datetime,
                "end_datetime",
            )
            if (
                start.hour == start.minute == start.second == start.microsecond == 0
                and end.hour == end.minute == end.second == end.microsecond == 0
            ):
                all_day_start, all_day_end = start.date(), end.date()
            else:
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

        if all_day_start is not None and all_day_end is not None:
            if all_day_end < all_day_start:
                return "Event end date must be the same as or later than its start date."
            event = {
                "summary": title.strip(),
                "description": description,
                "start": {"date": all_day_start.isoformat()},
                "end": {"date": (all_day_end + timedelta(days=1)).isoformat()},
            }

        created = (
            _get_calendar_service()
            .events()
            .insert(calendarId="primary", body=event)
            .execute()
        )
    except Exception as error:
        return f"Could not create Google Calendar event: {error}"

    if all_day_start is not None and all_day_end is not None:
        return (
            f"Created all-day calendar event '{created.get('summary', title)}' "
            f"({all_day_start.isoformat()} to {all_day_end.isoformat()})."
        )

    return (
        f"Created calendar event '{created.get('summary', title)}' "
        f"({start.strftime('%Y-%m-%d %I:%M %p')} to {end.strftime('%I:%M %p')})."
    )
