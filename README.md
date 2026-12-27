### 2. AutoApply Local (`C:\tempra-local`)

```powershell
cd C:\tempra-local

@'
# AutoApply Local (Tempra)

A local Python job and internship application assistant powered by `browser-use` to automate repetitive application workflows directly from your machine.

## Features
- **Browser Automation:** Navigates job boards and fills out application forms locally using `browser-use`.
- **Local-First Privacy:** Runs on your own machine so resumes, credentials, and personal profile data stay local and out of version control.
- **Configurable Environment:** Uses `.env` for API keys and runtime settings.

## Tech Stack
- Python 3
- `browser-use`
- `python-dotenv`

## Setup
1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
