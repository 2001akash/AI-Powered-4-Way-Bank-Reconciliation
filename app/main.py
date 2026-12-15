from __future__ import annotations

from datetime import datetime, timezone

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.database import engine, SessionLocal
from app.models import (
    Base,
    Investigation,
    InvestigationReviewState,
    Result,
    ReviewAuditEvent,
    Run,
)
from app.ingestion import read_file, normalize, schema_discovery
from app.matching import DEFAULT_CONFIG, parse_natural_language, reconcile
from app.agent import cluster_results, get_model_metrics, investigate

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Recon AI", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

ACTIVE_CONFIG = dict(DEFAULT_CONFIG)
LATEST_RESULTS: list[dict] = []
LATEST_INVESTIGATIONS: list[dict] = []
DEMO_REVIEWERS = {
    "Finance Operations Analyst",
    "Finance Operations Manager",
    "Reconciliation Supervisor",
}
DEMO_ASSIGNEES = {
    "Finance Operations Analyst",
    "Core Banking Analyst",
    "General Ledger Analyst",
    "Settlement Operations Analyst",
}


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Recon AI POC"}


@app.get("/api/model/metrics")
async def model_metrics():
    return get_model_metrics()


def _ensure_review_state(db, investigation_id: int) -> InvestigationReviewState:
    state = (
        db.query(InvestigationReviewState)
        .filter(InvestigationReviewState.investigation_id == investigation_id)
        .with_for_update()
        .first()
    )
    if state is None:
        state = InvestigationReviewState(
            investigation_id=investigation_id,
            status="pending_review",
        )
        db.add(state)
        db.flush()
    return state


def _review_event_payload(event: ReviewAuditEvent) -> dict:
    return {
        "id": event.id,
        "action": event.action,
        "actor": event.actor,
        "assignee": event.assignee,
        "reason": event.reason,
        "previous_status": event.previous_status,
        "new_status": event.new_status,
        "created_at": event.created_at,
    }


@app.get("/api/config")
async def get_config():
    return ACTIVE_CONFIG


@app.post("/api/config/natural-language")
async def configure_rules(payload: dict):
    try:
        global ACTIVE_CONFIG
        ACTIVE_CONFIG = parse_natural_language(str(payload.get("text", "")))
        return {"config": ACTIVE_CONFIG, "source_text": payload.get("text", "")}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/ingest/{source}")
async def ingest(source: str, file: UploadFile = File(...)):
    allowed = {"gateway", "core", "gl", "clearing"}
    if source not in allowed:
        raise HTTPException(status_code=422, detail=f"Source must be one of: {', '.join(sorted(allowed))}")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=422, detail="Empty file")
    try:
        df = normalize(read_file(file.filename or "feed.csv", content))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Ingestion failed: {exc}")

    return {"source": source, "filename": file.filename, "schema": schema_discovery(df), "preview": df.head(10).fillna("").to_dict(orient="records")}


@app.post("/api/reconcile")
async def reconcile_files(
    gateway: UploadFile = File(...),
    core: UploadFile = File(...),
    gl: UploadFile = File(...),
    clearing: UploadFile = File(...),
):
    global LATEST_RESULTS, LATEST_INVESTIGATIONS
    feeds = {}
    for name, upload in (("gateway", gateway), ("core", core), ("gl", gl), ("clearing", clearing)):
        content = await upload.read()
        try:
            feeds[name] = normalize(read_file(upload.filename or f"{name}.csv", content))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"{name}: {exc}")

    LATEST_RESULTS = reconcile(feeds, ACTIVE_CONFIG)
    clusters = cluster_results(LATEST_RESULTS)
    LATEST_INVESTIGATIONS = await investigate(clusters, ACTIVE_CONFIG)

    db = SessionLocal()
    try:
        summary = {
            "total": len(LATEST_RESULTS),
            "match": sum(r["status"] == "Match" for r in LATEST_RESULTS),
            "unmatch": sum(r["status"] == "Unmatch" for r in LATEST_RESULTS),
            "clusters": len(LATEST_INVESTIGATIONS),
        }
        run = Run(config=ACTIVE_CONFIG, summary=summary)
        db.add(run)
        db.flush()
        for result in LATEST_RESULTS:
            db.add(Result(run_id=run.id, urn=result["urn"], status=result["status"], reasons=result["reasons"], sources=result["sources"], variance=result["variance"]))
        for finding in LATEST_INVESTIGATIONS:
            investigation = Investigation(
                run_id=run.id,
                cluster_key=finding["cluster_key"],
                finding=finding,
            )
            db.add(investigation)
            db.flush()
            db.add(InvestigationReviewState(
                investigation_id=investigation.id,
                status="pending_review",
            ))
            finding["investigation_id"] = investigation.id
            finding["run_id"] = run.id
            finding["workflow"] = {
                "status": "pending_review",
                "assigned_to": None,
            }
        db.commit()
    finally:
        db.close()

    return {"summary": summary, "results": LATEST_RESULTS, "investigations": LATEST_INVESTIGATIONS}


@app.get("/api/investigations/{investigation_id}/review")
async def get_investigation_review(investigation_id: int):
    db = SessionLocal()
    try:
        investigation = db.query(Investigation).filter(Investigation.id == investigation_id).first()
        if investigation is None:
            raise HTTPException(status_code=404, detail="Investigation not found")
        state = _ensure_review_state(db, investigation_id)
        db.commit()
        events = (
            db.query(ReviewAuditEvent)
            .filter(ReviewAuditEvent.investigation_id == investigation_id)
            .order_by(ReviewAuditEvent.id.asc())
            .all()
        )
        return {
            "investigation_id": investigation_id,
            "status": state.status,
            "assigned_to": state.assigned_to,
            "updated_at": state.updated_at,
            "audit_events": [_review_event_payload(event) for event in events],
        }
    finally:
        db.close()


@app.post("/api/investigations/{investigation_id}/review")
async def update_investigation_review(investigation_id: int, payload: dict):
    action = payload.get("action")
    actor = payload.get("actor")
    assignee = payload.get("assignee")
    reason = payload.get("reason", "")
    if action not in {"approve", "reject", "assign", "resolve"}:
        raise HTTPException(status_code=422, detail="Action must be approve, reject, assign, or resolve")
    if not isinstance(actor, str) or actor.strip() not in DEMO_REVIEWERS:
        raise HTTPException(status_code=422, detail="Select a valid demo reviewer")
    if not isinstance(reason, str) or len(reason) > 1000:
        raise HTTPException(status_code=422, detail="Reason must be at most 1000 characters")
    reason = reason.strip()
    if action in {"approve", "reject", "resolve"} and not reason:
        raise HTTPException(status_code=422, detail="A reason is required for this review action")
    if reason and (
        len(reason) < 10
        or sum(character.isalpha() for character in reason) < 5
    ):
        raise HTTPException(status_code=422, detail="Provide a substantive audit note of at least 10 characters")
    if action == "assign" and (
        not isinstance(assignee, str) or assignee.strip() not in DEMO_ASSIGNEES
    ):
        raise HTTPException(status_code=422, detail="Select a valid investigation owner")

    db = SessionLocal()
    try:
        investigation = db.query(Investigation).filter(Investigation.id == investigation_id).first()
        if investigation is None:
            raise HTTPException(status_code=404, detail="Investigation not found")
        state = _ensure_review_state(db, investigation_id)
        previous_status = state.status
        if action == "assign":
            allowed = {"pending_review", "assigned"}
            next_status = "assigned"
        elif action in {"approve", "reject"}:
            allowed = {"pending_review", "assigned"}
            next_status = "approved" if action == "approve" else "rejected"
        else:
            allowed = {"assigned", "approved", "rejected"}
            next_status = "resolved"
        if previous_status not in allowed:
            raise HTTPException(
                status_code=409,
                detail=f"Cannot {action} an investigation with status {previous_status}",
            )

        if action == "assign":
            state.assigned_to = assignee.strip()
        state.status = next_status
        state.updated_at = datetime.now(timezone.utc).isoformat()
        event = ReviewAuditEvent(
            investigation_id=investigation_id,
            action=action,
            actor=actor.strip(),
            assignee=state.assigned_to,
            reason=reason.strip(),
            previous_status=previous_status,
            new_status=next_status,
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        return {
            "investigation_id": investigation_id,
            "status": state.status,
            "assigned_to": state.assigned_to,
            "audit_event": _review_event_payload(event),
        }
    finally:
        db.close()


@app.get("/api/results")
async def results(status: str | None = None):
    rows = LATEST_RESULTS if status is None else [r for r in LATEST_RESULTS if r["status"].lower() == status.lower()]
    return {"count": len(rows), "results": rows, "investigations": LATEST_INVESTIGATIONS}


@app.get("/api/runs")
async def runs():
    db = SessionLocal()
    try:
        return [{"id": r.id, "created_at": r.created_at.isoformat(), "config": r.config, "summary": r.summary} for r in db.query(Run).order_by(Run.id.desc()).all()]
    finally:
        db.close()
