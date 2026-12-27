import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from engine import PREVIEW_IMAGE_PATH, analyze_job_fit, extract_resume_text, run_application_agent

app = FastAPI(title="Local AI Job Agent")

DATA_DIR = Path("data")
UPLOADS_DIR = DATA_DIR / "uploads"
PROFILE_FILE = DATA_DIR / "profile.json"
JOBS_FILE = DATA_DIR / "jobs.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

log_subscribers: List[asyncio.Queue] = []
active_agent_task: Optional[asyncio.Task] = None
active_job_id: Optional[str] = None


def broadcast_log(message: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    formatted = f"[{timestamp}] {message}"
    print(formatted)
    for queue in list(log_subscribers):
        try:
            queue.put_nowait(formatted)
        except Exception:
            pass


DEFAULT_PROFILE = {
    "api_key": "",
    "model_name": "gemini-4-hydrogen",
    "first_name": "",
    "last_name": "",
    "email": "",
    "phone": "",
    "address": "",
    "city": "",
    "state": "",
    "zip_code": "",
    "country": "United States",
    "linkedin": "",
    "github": "",
    "portfolio": "",
    "university": "",
    "degree": "",
    "grad_date": "",
    "gpa": "",
    "target_roles": "",
    "work_authorized": "Yes",
    "require_sponsorship": "No",
    "relocate": "Yes",
    "gender": "Decline to self-identify",
    "ethnicity": "Decline to self-identify",
    "veteran_status": "I am not a protected veteran",
    "disability_status": "I do not wish to answer",
    "custom_qa": "",
    "resume_filename": "",
    "resume_path": "",
    "resume_text": "",
}


def load_profile() -> dict:
    if PROFILE_FILE.exists():
        saved = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
        return {**DEFAULT_PROFILE, **saved}
    return DEFAULT_PROFILE.copy()


def save_profile(data: dict):
    PROFILE_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_jobs() -> List[dict]:
    if JOBS_FILE.exists():
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    return []


def save_jobs(jobs: List[dict]):
    JOBS_FILE.write_text(json.dumps(jobs, indent=2), encoding="utf-8")


class ProfilePayload(BaseModel):
    api_key: str = ""
    model_name: str = "gemini-4-hydrogen"
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    phone: str = ""
    address: str = ""
    city: str = ""
    state: str = ""
    zip_code: str = ""
    country: str = "United States"
    linkedin: str = ""
    github: str = ""
    portfolio: str = ""
    university: str = ""
    degree: str = ""
    grad_date: str = ""
    gpa: str = ""
    target_roles: str = ""
    work_authorized: str = "Yes"
    require_sponsorship: str = "No"
    relocate: str = "Yes"
    gender: str = "Decline to self-identify"
    ethnicity: str = "Decline to self-identify"
    veteran_status: str = "I am not a protected veteran"
    disability_status: str = "I do not wish to answer"
    custom_qa: str = ""
    resume_text: str = ""


class QuickApplyRequest(BaseModel):
    url: str
    job_description: str = ""
    review_mode: bool = True
    headless: bool = True
    tailor_cover_letter: bool = True


class BatchAddRequest(BaseModel):
    urls: List[str]


class ApplyJobRequest(BaseModel):
    review_mode: bool = True
    headless: bool = True


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path("index.html")
    if not html_path.exists():
        return HTMLResponse("<h1>index.html not found</h1>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/agent/status")
async def get_agent_status():
    return {
        "running": active_agent_task is not None and not active_agent_task.done(),
        "has_preview": PREVIEW_IMAGE_PATH.exists(),
    }


@app.post("/api/agent/stop")
async def stop_agent():
    global active_agent_task, active_job_id
    if active_agent_task and not active_agent_task.done():
        active_agent_task.cancel()
        broadcast_log("Stop requested — shutting down background browser...")
        if active_job_id:
            jobs = load_jobs()
            for j in jobs:
                if j["id"] == active_job_id and j["status"] == "In Progress":
                    j["status"] = "Stopped"
                    j["notes"] = "Stopped manually by user."
                    j["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            save_jobs(jobs)
        return {"ok": True, "stopped": True}
    return {"ok": True, "stopped": False}


@app.get("/api/preview.png")
async def get_last_preview():
    if not PREVIEW_IMAGE_PATH.exists():
        raise HTTPException(status_code=404, detail="No preview image yet.")
    return FileResponse(
        str(PREVIEW_IMAGE_PATH),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


@app.get("/api/profile")
async def get_profile():
    return load_profile()


@app.post("/api/profile")
async def update_profile(payload: ProfilePayload):
    current = load_profile()
    data = payload.model_dump()
    pasted_resume = data.pop("resume_text", "").strip()
    updated = {**current, **data}

    if pasted_resume:
        updated["resume_text"] = pasted_resume
    elif updated.get("resume_path") and len(updated.get("resume_text", "")) < 50 and updated.get("api_key"):
        extracted = await asyncio.to_thread(
            extract_resume_text,
            updated["resume_path"],
            updated["api_key"],
            broadcast_log,
        )
        updated["resume_text"] = extracted

    save_profile(updated)
    broadcast_log(f"Saved profile settings locally (Resume text: {len(updated.get('resume_text', ''))} chars).")
    return {"ok": True, "profile": updated}


@app.post("/api/resume")
async def upload_resume(file: UploadFile = File(...), api_key: str = Form("")):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    dest = UPLOADS_DIR / "resume.pdf"
    content = await file.read()
    dest.write_bytes(content)

    profile = load_profile()
    effective_key = api_key.strip() or profile.get("api_key", "")
    if api_key.strip():
        profile["api_key"] = api_key.strip()

    extracted = await asyncio.to_thread(
        extract_resume_text,
        str(dest),
        effective_key,
        broadcast_log,
    )
    profile["resume_filename"] = file.filename
    profile["resume_path"] = str(dest)
    if extracted:
        profile["resume_text"] = extracted
    save_profile(profile)

    char_count = len(profile.get("resume_text", ""))
    broadcast_log(f"Uploaded resume '{file.filename}' ({char_count} characters available).")
    return {
        "ok": True,
        "filename": file.filename,
        "char_count": char_count,
        "resume_text": profile.get("resume_text", ""),
    }


@app.get("/api/jobs")
async def get_jobs():
    return load_jobs()


@app.post("/api/jobs/batch")
async def add_batch_jobs(payload: BatchAddRequest):
    jobs = load_jobs()
    existing_urls = {j["url"] for j in jobs}
    added = 0
    for raw_url in payload.urls:
        url = raw_url.strip()
        if url and url.startswith("http") and url not in existing_urls:
            jobs.insert(
                0,
                {
                    "id": str(uuid.uuid4())[:8],
                    "url": url,
                    "company": "Pending Analysis",
                    "role_title": url.split("/")[-1][:40] or "Job Posting",
                    "fit_score": None,
                    "match_summary": "",
                    "cover_letter": "",
                    "status": "Queued",
                    "notes": "",
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                },
            )
            existing_urls.add(url)
            added += 1
    save_jobs(jobs)
    broadcast_log(f"Added {added} new job link(s) to queue.")
    return {"ok": True, "added": added, "jobs": jobs}


@app.post("/api/jobs/{job_id}/score")
async def score_job(job_id: str):
    profile = load_profile()
    jobs = load_jobs()
    job = next((j for j in jobs if j["id"] == job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    broadcast_log(f"Scoring job fit with Gemini: {job['url']}")
    analysis = await asyncio.to_thread(
        analyze_job_fit,
        profile.get("api_key", ""),
        profile.get("model_name", "gemini-4-hydrogen"),
        profile,
        profile.get("resume_text", ""),
        job["url"],
        job.get("notes", ""),
    )
    job.update(
        {
            "company": analysis.get("company", job["company"]),
            "role_title": analysis.get("role_title", job["role_title"]),
            "fit_score": analysis.get("fit_score", 7),
            "match_summary": analysis.get("match_summary", ""),
            "cover_letter": analysis.get("cover_letter", ""),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }
    )
    save_jobs(jobs)
    broadcast_log(f"Scored {job['company']} ({job['role_title']}): {job['fit_score']}/10")
    return {"ok": True, "job": job}


@app.post("/api/jobs/{job_id}/apply")
async def apply_queued_job(job_id: str, req: ApplyJobRequest):
    global active_agent_task, active_job_id
    if active_agent_task and not active_agent_task.done():
        raise HTTPException(status_code=409, detail="Another application is currently running. Click Stop Agent first.")

    profile = load_profile()
    jobs = load_jobs()
    job = next((j for j in jobs if j["id"] == job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    job["status"] = "In Progress"
    save_jobs(jobs)
    active_job_id = job_id

    task = asyncio.create_task(
        run_application_agent(
            job_url=job["url"],
            profile=profile,
            resume_pdf_path=profile.get("resume_path", ""),
            cover_letter=job.get("cover_letter", ""),
            review_mode=req.review_mode,
            headless=req.headless,
            api_key=profile.get("api_key", ""),
            model_name=profile.get("model_name", "gemini-4-hydrogen"),
            log_callback=broadcast_log,
        )
    )
    active_agent_task = task

    try:
        result = await task
    except asyncio.CancelledError:
        broadcast_log("Agent run cancelled.")
        result = {"status": "Stopped", "details": "Stopped manually by user."}
    finally:
        active_agent_task = None
        active_job_id = None

    jobs = load_jobs()
    job = next((j for j in jobs if j["id"] == job_id), job)
    job["status"] = result["status"]
    job["notes"] = result["details"]
    job["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    save_jobs(jobs)
    return {"ok": True, "job": job}


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str):
    jobs = [j for j in load_jobs() if j["id"] != job_id]
    save_jobs(jobs)
    return {"ok": True}


@app.post("/api/quick-apply")
async def quick_apply(req: QuickApplyRequest):
    global active_agent_task, active_job_id
    if active_agent_task and not active_agent_task.done():
        raise HTTPException(status_code=409, detail="Another application is currently running. Click Stop Agent first.")

    url = req.url.strip()
    if not url.startswith("http"):
        raise HTTPException(status_code=400, detail="Enter a valid http/https job URL.")

    profile = load_profile()
    if not profile.get("api_key"):
        raise HTTPException(status_code=400, detail="Please save your free Gemini API key in the Profile tab first.")

    company = "Target Company"
    role_title = "Job Application"
    fit_score = None
    match_summary = ""
    cover_letter = ""

    if req.tailor_cover_letter and profile.get("resume_text"):
        broadcast_log("Analyzing role & drafting tailored cover letter...")
        analysis = await asyncio.to_thread(
            analyze_job_fit,
            profile["api_key"],
            profile.get("model_name", "gemini-4-hydrogen"),
            profile,
            profile.get("resume_text", ""),
            url,
            req.job_description,
        )
        company = analysis.get("company", company)
        role_title = analysis.get("role_title", role_title)
        fit_score = analysis.get("fit_score")
        match_summary = analysis.get("match_summary", "")
        cover_letter = analysis.get("cover_letter", "")
        broadcast_log(f"Fit Score: {fit_score}/10 — {match_summary}")

    job_id = str(uuid.uuid4())[:8]
    job_entry = {
        "id": job_id,
        "url": url,
        "company": company,
        "role_title": role_title,
        "fit_score": fit_score,
        "match_summary": match_summary,
        "cover_letter": cover_letter,
        "status": "In Progress",
        "notes": "",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    jobs = load_jobs()
    jobs.insert(0, job_entry)
    save_jobs(jobs)
    active_job_id = job_id

    task = asyncio.create_task(
        run_application_agent(
            job_url=url,
            profile=profile,
            resume_pdf_path=profile.get("resume_path", ""),
            cover_letter=cover_letter,
            review_mode=req.review_mode,
            headless=req.headless,
            api_key=profile["api_key"],
            model_name=profile.get("model_name", "gemini-4-hydrogen"),
            log_callback=broadcast_log,
        )
    )
    active_agent_task = task

    try:
        result = await task
    except asyncio.CancelledError:
        broadcast_log("Agent run cancelled.")
        result = {"status": "Stopped", "details": "Stopped manually by user."}
    finally:
        active_agent_task = None
        active_job_id = None

    jobs = load_jobs()
    saved_entry = next((j for j in jobs if j["id"] == job_id), job_entry)
    saved_entry["status"] = result["status"]
    saved_entry["notes"] = result["details"]
    saved_entry["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    save_jobs(jobs)
    return {"ok": True, "job": saved_entry}


@app.get("/api/logs/stream")
async def stream_logs():
    queue: asyncio.Queue = asyncio.Queue()
    log_subscribers.append(queue)

    async def event_generator():
        try:
            yield "data: Connected to local AI agent console.\n\n"
            while True:
                msg = await queue.get()
                yield f"data: {msg}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if queue in log_subscribers:
                log_subscribers.remove(queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")