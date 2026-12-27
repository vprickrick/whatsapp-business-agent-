"""One-time Google Calendar OAuth setup (run locally to generate the refresh token)."""

import os
from pathlib import Path

from dotenv import load_dotenv
from google_auth_oauthlib.flow import InstalledAppFlow

load_dotenv()

SCOPES = ["https://www.googleapis.com/auth/calendar"]
CREDENTIALS_PATH = os.getenv("GOOGLE_CALENDAR_CREDENTIALS", "./data/google_credentials.json")
TOKEN_PATH = Path(os.getenv("GOOGLE_CALENDAR_TOKEN", "./data/google_token.json"))

flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_PATH, SCOPES)
creds = flow.run_local_server(port=8090)

TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")

print(f"Token saved to {TOKEN_PATH}")
