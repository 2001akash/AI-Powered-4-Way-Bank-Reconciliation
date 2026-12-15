from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.database import engine, SessionLocal
from app.models import Base, Run, Result, Investigation
from app.ingestion import read_file, normalize, schema_discovery
from app.matching import DEFAULT_CONFIG, parse_natural_language, reconcile
from app.agent import cluster_results, investigate

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Recon AI", version="1.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

ACTIVE_CONFIG = dict(DEFAULT_CONFIG)
LATEST_RESULTS: list[dict] = []
LATEST_INVESTIGATIONS: list[dict] = []


@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "Recon AI POC"}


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
    LATEST_INVESTIGATIONS = await investigate(clusters)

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
            db.add(Investigation(run_id=run.id, cluster_key=finding["cluster_key"], finding=finding))
        db.commit()
    finally:
        db.close()

    return {"summary": summary, "results": LATEST_RESULTS, "investigations": LATEST_INVESTIGATIONS}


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
