# Google Calendar setup

1. In Google Cloud Console, create or select a project and enable the Google Calendar API.
2. Configure the OAuth consent screen and create an **OAuth client ID** for a **Desktop app**.
3. Download the client JSON. Save it as `credentials.json` in this project folder, or set `NEXORA_GOOGLE_CREDENTIALS` to its path. Do not commit this file.
4. Install the calendar dependencies with `pip install -r requirements-google-calendar.txt`.
5. Start the app and request today's schedule or ask it to create an event. On first use, approve access in the browser. The refresh token is stored under `~/.nexora-ai/google-token.json`.
6. Set `NEXORA_TIMEZONE` if needed; the default is `Asia/Colombo`.

The app requests access to calendar events on the signed-in user's primary calendar. To revoke access, remove the app from the Google Account security page and delete the local token file.
