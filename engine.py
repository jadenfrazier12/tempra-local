import asyncio
import base64
import inspect
import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

from pypdf import PdfReader
from google import genai
from google.genai import types
from browser_use import Agent, Browser, ChatGoogle


DATA_DIR = Path("data")
EDGE_PROFILE_DIR = DATA_DIR / "edge_profile"
PREVIEW_IMAGE_PATH = DATA_DIR / "last_preview.png"


def find_msedge_executable() -> Optional[str]:
    """Finds the local Microsoft Edge binary on Windows for browser-use 1.0+."""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _is_transient_error(err_text: str) -> bool:
    lowered = err_text.lower()
    return any(
        code in lowered
        for code in ["503", "429", "high demand", "unavailable", "resource_exhausted", "overloaded", "modelunavailable", "ratelimit"]
    )


def extract_resume_text(
    pdf_path: str,
    api_key: str = "",
    log_callback: Optional[Callable[[str], None]] = None,
) -> str:
    """Extracts text from a PDF resume, with auto-retry AI Vision fallback for graphic/flattened PDFs."""

    def log(msg: str):
        if log_callback:
            log_callback(msg)

    path = Path(pdf_path)
    if not path.exists():
        return ""

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            log("PDF is permission-locked. Print it to a new PDF in Edge or paste your text in the backup box.")
            return ""

    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages).strip()

    if len(text) >= 50:
        return text

    if not api_key:
        log("Graphic/flattened PDF detected. Enter your Gemini API key or paste your resume text in the backup box.")
        return text

    client = genai.Client(api_key=api_key)
    pdf_bytes = path.read_bytes()
    last_err = ""

    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    for candidate_model in models_to_try:
        for attempt in range(1, 3):
            try:
                log(f"Reading graphic PDF with {candidate_model} (attempt {attempt}/2)...")
                config_kwargs = {}
                if candidate_model.startswith("gemini-4"):
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")

                response = client.models.generate_content(
                    model=candidate_model,
                    contents=[
                        types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                        "Extract all text from this resume accurately, preserving headings, dates, skills, links, and bullet points.",
                    ],
                    config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
                )
                vision_text = (response.text or "").strip()
                if vision_text:
                    log(f"AI Vision read {len(vision_text)} characters from your PDF using {candidate_model}.")
                    return vision_text
            except Exception as exc:
                last_err = str(exc)
                if _is_transient_error(last_err):
                    wait_s = attempt * 3
                    log(f"Server busy on {candidate_model} — retrying in {wait_s}s...")
                    time.sleep(wait_s)
                else:
                    break

    log(f"AI Vision could not read PDF ({last_err[:140]}). You can paste your resume text in the backup box below.")
    return text


def analyze_job_fit(
    api_key: str,
    model_name: str,
    profile: dict,
    resume_text: str,
    job_url: str,
    job_description: str = "",
) -> dict:
    """Uses Gemini to score job fit (1-10) and draft a grounded cover letter with automatic retry."""
    if not api_key:
        raise ValueError("Missing Gemini API key. Add your free key in the Profile tab.")

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are a precise career assistant evaluating a job posting for an applicant.
Strict rule: NEVER invent skills, degrees, employers, certifications, or metrics that are not explicitly present in the applicant's resume or profile below.

Applicant Profile:
- Name: {profile.get('first_name', '')} {profile.get('last_name', '')}
- Target Roles: {profile.get('target_roles', '')}
- Location: {profile.get('city', '')}, {profile.get('state', '')}
- Education: {profile.get('university', '')} | {profile.get('degree', '')} | Grad: {profile.get('grad_date', '')} | GPA: {profile.get('gpa', '')}
- Additional Context / Projects: {profile.get('custom_qa', '')}

Applicant Resume Text:
{resume_text[:12000]}

Target Job URL: {job_url}
Job Description / Notes (if provided):
{job_description[:8000] if job_description else "Not pasted; infer role details from URL/slug if possible and keep cover letter adaptable."}

Return a JSON object with exactly these keys:
- "company": string (company name inferred from description or URL)
- "role_title": string (job title inferred from description or URL)
- "fit_score": integer from 1 to 10 based on skill and qualification alignment
- "match_summary": string (2 concise sentences explaining why it fits or any missing requirements)
- "cover_letter": string (a concise, natural 3-paragraph cover letter grounded strictly in the applicant's actual resume)
"""

    candidates = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
    last_exc = None

    for candidate in candidates:
        for attempt in range(1, 3):
            try:
                config_kwargs = {"response_mime_type": "application/json"}
                if candidate.startswith("gemini-4"):
                    config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="low")

                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                return json.loads(response.text)
            except Exception as exc:
                last_exc = exc
                if _is_transient_error(str(exc)):
                    time.sleep(attempt * 2)
                else:
                    break

    return {
        "company": "Target Company",
        "role_title": "Applicant Role",
        "fit_score": 7,
        "match_summary": f"Skipped AI fit scoring due to temporary API load ({str(last_exc)[:80]}); proceeding with autofill.",
        "cover_letter": "",
    }


async def _capture_browser_preview(agent, browser, history, run_started_at: float, log: Callable[[str], None]) -> bool:
    """Captures last_preview.png while keep_alive=True keeps Edge open after agent.run()."""
    if PREVIEW_IMAGE_PATH.exists() and PREVIEW_IMAGE_PATH.stat().st_mtime >= run_started_at and PREVIEW_IMAGE_PATH.stat().st_size > 500:
        log("Saved final application page screenshot to preview panel.")
        return True

    # 1. Check agent.workspace recursively for any PNG saved by screenshot()
    try:
        ws = getattr(agent, "workspace", None)
        if ws:
            ws_path = Path(ws)
            pngs = sorted(ws_path.rglob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)
            if pngs:
                PREVIEW_IMAGE_PATH.write_bytes(pngs[0].read_bytes())
                log("Saved application form preview from agent workspace.")
                return True
    except Exception:
        pass

    # 2. Capture directly via CDP or browser methods while keep_alive=True keeps Edge running
    targets = [browser, getattr(browser, "browser_session", None)]
    for target in targets:
        if target is None:
            continue
        cdp = getattr(target, "cdp_client", None)
        if cdp is not None:
            try:
                result = await cdp.send.Page.captureScreenshot(params={"format": "png"})
                data_b64 = result.get("data", "") if isinstance(result, dict) else ""
                if data_b64:
                    PREVIEW_IMAGE_PATH.write_bytes(base64.b64decode(data_b64))
                    log("Saved final application page screenshot to preview panel.")
                    return True
            except Exception:
                pass

        for method_name in ("take_screenshot", "screenshot"):
            fn = getattr(target, method_name, None)
            if callable(fn):
                try:
                    res = fn()
                    if inspect.isawaitable(res):
                        res = await res
                    if isinstance(res, bytes) and len(res) > 500:
                        PREVIEW_IMAGE_PATH.write_bytes(res)
                        log("Saved final application page screenshot to preview panel.")
                        return True
                    if isinstance(res, str) and len(res) > 500:
                        PREVIEW_IMAGE_PATH.write_bytes(base64.b64decode(res))
                        log("Saved final application page screenshot to preview panel.")
                        return True
                except Exception:
                    pass

        get_page = getattr(target, "get_current_page", None)
        if callable(get_page):
            try:
                page = get_page()
                if inspect.isawaitable(page):
                    page = await page
                if page and hasattr(page, "screenshot"):
                    shot_bytes = await page.screenshot(path=str(PREVIEW_IMAGE_PATH.resolve()))
                    if shot_bytes or PREVIEW_IMAGE_PATH.exists():
                        log("Saved final application page screenshot to preview panel.")
                        return True
            except Exception:
                pass

    return False


async def run_application_agent(
    job_url: str,
    profile: dict,
    resume_pdf_path: str,
    cover_letter: str = "",
    review_mode: bool = True,
    headless: bool = True,
    api_key: str = "",
    model_name: str = "gemini-3.5-flash-lite",
    log_callback: Optional[Callable[[str], None]] = None,
) -> dict:
    """Runs the job application browser agent using a single-pass deterministic autofill script."""

    def log(msg: str):
        if log_callback:
            log_callback(msg)

    if not api_key:
        raise ValueError("Missing Gemini API key. Save your free key in the Profile tab first.")

    EDGE_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    abs_resume_path = str(Path(resume_pdf_path).resolve()) if resume_pdf_path and Path(resume_pdf_path).exists() else ""

    mode_label = "SILENT BACKGROUND" if headless else "VISIBLE WINDOW"
    submit_label = "REVIEW BEFORE SUBMIT (Safe)" if review_mode else "AUTOPILOT SUBMIT"
    log(f"Starting agent for: {job_url}")
    log(f"Execution: {mode_label} | Action: {submit_label} | Step Cap: 12")

    applicant_json = json.dumps(
        {
            "first_name": profile.get("first_name", ""),
            "last_name": profile.get("last_name", ""),
            "full_name": f"{profile.get('first_name', '')} {profile.get('last_name', '')}".strip(),
            "email": profile.get("email", ""),
            "phone": profile.get("phone", ""),
            "address": profile.get("address", ""),
            "city": profile.get("city", ""),
            "state": profile.get("state", ""),
            "zip_code": profile.get("zip_code", ""),
            "country": profile.get("country", "United States"),
            "linkedin": profile.get("linkedin", ""),
            "github": profile.get("github", ""),
            "portfolio": profile.get("portfolio", ""),
            "university": profile.get("university", ""),
            "degree": profile.get("degree", ""),
            "grad_date": profile.get("grad_date", ""),
            "gpa": profile.get("gpa", ""),
            "work_authorized": profile.get("work_authorized", "Yes"),
            "require_sponsorship": profile.get("require_sponsorship", "No"),
            "relocate": profile.get("relocate", "Yes"),
            "gender": profile.get("gender", "Decline to self-identify"),
            "ethnicity": profile.get("ethnicity", "Decline to self-identify"),
            "veteran_status": profile.get("veteran_status", "I am not a protected veteran"),
            "disability_status": profile.get("disability_status", "I do not wish to answer"),
            "cover_letter": cover_letter or profile.get("custom_qa", ""),
            "custom_qa": profile.get("custom_qa", ""),
        }
    )

    submission_instruction = (
        "CRITICAL RULE (REVIEW MODE): Do NOT click the final 'Submit' or 'Submit Application' button. "
        "Once text fields, resume upload, and dropdowns are filled, scroll to the filled form fields and finish immediately."
        if review_mode
        else "AUTOPILOT RULE: Once all fields, resume upload, and dropdowns are filled, click the final 'Submit' button. "
        "If you hit a CAPTCHA, email verification code, or login wall, stop and report what is needed."
    )

    task = f"""
Complete the job application at {job_url} in 4-6 steps. Do NOT run exploratory DOM inspection queries—use the ready-made scripts below!

STEP 1: Open the page:
new_tab('{job_url}')

STEP 2: Upload the resume AND run the ready-made autofill script in ONE single Python step:
import json, time
if r'{abs_resume_path}':
    try:
        upload_file('input[type="file"]', r'{abs_resume_path}')
    except Exception as e:
        print('Upload note:', e)

DATA = json.loads({json.dumps(applicant_json)})
autofill_res = js('''((data) => {{
  const setVal = (el, val) => {{
    if (!el || !val) return false;
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    if (desc && desc.set) desc.set.call(el, val);
    else el.value = val;
    el.dispatchEvent(new Event('input', {{ bubbles: true }}));
    el.dispatchEvent(new Event('change', {{ bubbles: true }}));
    return true;
  }};
  const getLabel = (el) => {{
    const forLbl = el.id ? document.querySelector('label[for="' + CSS.escape(el.id) + '"]') : null;
    const wrap = el.closest('label, .field, .application-question, [class*="field"]');
    return ((forLbl ? forLbl.innerText : '') + ' ' + (wrap ? wrap.innerText : '') + ' ' + (el.name || '') + ' ' + (el.id || '') + ' ' + (el.placeholder || '')).toLowerCase();
  }};
  let filled = [];
  let comboboxes = [];
  document.querySelectorAll('input, textarea, select').forEach(el => {{
    if (el.type === 'hidden' || el.type === 'file' || el.type === 'submit' || el.disabled) return;
    const lbl = getLabel(el);
    if (el.getAttribute('role') === 'combobox') {{
      comboboxes.push({{ id: el.id, label: lbl.trim().slice(0, 90) }});
      return;
    }}
    let val = '';
    if (lbl.includes('first name') || lbl.includes('first_name')) val = data.first_name;
    else if (lbl.includes('last name') || lbl.includes('last_name')) val = data.last_name;
    else if (lbl.includes('full name')) val = data.full_name;
    else if (lbl.includes('email')) val = data.email;
    else if (lbl.includes('phone')) val = data.phone;
    else if (lbl.includes('linkedin')) val = data.linkedin;
    else if (lbl.includes('github')) val = data.github;
    else if (lbl.includes('portfolio') || lbl.includes('website')) val = data.portfolio;
    else if (lbl.includes('street') || lbl.includes('address')) val = data.address;
    else if (lbl.includes('city')) val = data.city;
    else if (lbl.includes('zip') || lbl.includes('postal')) val = data.zip_code;
    else if (lbl.includes('gpa')) val = data.gpa;
    else if (el.tagName === 'TEXTAREA' && (lbl.includes('cover') || lbl.includes('additional') || lbl.includes('why') || lbl.includes('note'))) val = data.cover_letter || data.custom_qa;
    if (val && el.tagName !== 'SELECT' && setVal(el, val)) filled.push(el.id || el.name || 'field');
  }});
  return JSON.stringify({{ filledCount: filled.length, filled, comboboxes }});
}})(''' + json.dumps(DATA) + ')')
print(autofill_res)

STEP 3: Look at the `comboboxes` list printed by Step 2. For every combobox in that list (Country, Location, School, Degree, Discipline, Graduation Year, Work Authorization, Sponsorship, Relocate, Gender, Race/Ethnicity, Veteran, Disability), fill them in ONE Python loop using this exact pattern:
for cid, search in PAIRS_TO_FILL:
    js(f'''(() => {{
      const el = document.getElementById({{json.dumps(cid)}});
      if (el) {{ el.scrollIntoView({{block:'center'}}); el.focus(); el.click(); document.execCommand('selectAll', false, null); document.execCommand('insertText', false, {{json.dumps(search)}}); }}
    }})()''')
    time.sleep(0.6)
    js('''(() => {{
      const opts = Array.from(document.querySelectorAll('[role="option"]'));
      if (opts[0]) {{ opts[0].dispatchEvent(new MouseEvent('mousedown', {{bubbles:true}})); opts[0].click(); }}
    }})()''')
    time.sleep(0.3)

STEP 4: Scroll back up to show the filled fields (`js('window.scrollTo(0, 350)')`), call `screenshot('preview.png')` if available, and conclude immediately!

{submission_instruction}
"""

    candidate_models = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    edge_exe = find_msedge_executable()
    last_error = "Agent could not complete any steps."

    async def on_step(*args, **kwargs):
        for obj in list(args) + list(kwargs.values()):
            shot = getattr(obj, "screenshot", None)
            if isinstance(shot, str) and len(shot) > 500:
                try:
                    PREVIEW_IMAGE_PATH.write_bytes(base64.b64decode(shot))
                except Exception:
                    pass
        await asyncio.sleep(2.5)

    for candidate in candidate_models:
        run_started_at = time.time()
        browser_kwargs = {
            "headless": headless,
            "keep_alive": True,
            "user_data_dir": str(EDGE_PROFILE_DIR.resolve()),
        }
        if edge_exe:
            browser_kwargs["executable_path"] = edge_exe

        llm = ChatGoogle(model=candidate, api_key=api_key)
        browser = Browser("chromium", **browser_kwargs)

        sig_params = inspect.signature(Agent.__init__).parameters
        agent_kwargs = {"task": task, "llm": llm, "browser": browser}
        if "use_judge" in sig_params:
            agent_kwargs["use_judge"] = False
        if "register_new_step_callback" in sig_params:
            agent_kwargs["register_new_step_callback"] = on_step
        agent = Agent(**agent_kwargs)

        try:
            log(f"Running background browser with {candidate}...")
            history = await agent.run(max_steps=12)

            has_shot = await _capture_browser_preview(agent, browser, history, run_started_at, log)
            errors = [str(e) for e in (history.errors() or []) if e]
            final_msg = history.final_result() or ""

            if not final_msg and errors:
                last_error = errors[-1]
                if _is_transient_error(last_error) and not has_shot:
                    wait_s = 18 if "429" in last_error or "ratelimit" in last_error.lower() else 4
                    log(f"{candidate} hit temporary rate/load limit — waiting {wait_s}s before retrying...")
                    await asyncio.sleep(wait_s)
                    continue
                if has_shot:
                    summary = f"Filled form fields and captured preview ({last_error[:100]})."
                    log(f"Agent finished: {summary}")
                    return {"status": "Needs Review", "details": summary}
                log(f"Agent paused with error: {last_error[:180]}")
                return {"status": "Error", "details": last_error}

            done_text = final_msg or "Completed form filling pass."
            log(f"Agent finished: {done_text}")
            return {
                "status": "Needs Review" if review_mode else "Applied",
                "details": done_text,
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            last_error = str(exc)
            await _capture_browser_preview(agent, browser, None, run_started_at, log)
            if _is_transient_error(last_error):
                wait_s = 18 if "429" in last_error or "ratelimit" in last_error.lower() else 4
                log(f"{candidate} hit temporary load/rate limit — switching model in {wait_s}s...")
                await asyncio.sleep(wait_s)
                continue
            log(f"Agent paused with error: {last_error[:180]}")
            return {"status": "Error", "details": last_error}
        finally:
            try:
                await browser.stop()
            except Exception:
                pass

    log(f"Agent paused with error: All models busy ({last_error[:140]})")
    return {"status": "Error", "details": last_error}