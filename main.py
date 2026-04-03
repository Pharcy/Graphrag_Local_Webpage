"""
GraphRAG Testing Interface — FastAPI Backend
============================================
Run with:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
import shutil
import sys
from pathlib import Path
from typing import Any, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─── Paths ────────────────────────────────────────────────────────────────────

RAG_ROOT  = Path("./rag_workspace").resolve()
INPUT_DIR = RAG_ROOT / "input"
STATIC_DIR = Path("./static").resolve()

INPUT_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# ─── App ──────────────────────────────────────────────────────────────────────

app = FastAPI(title="GraphRAG Testing Interface", version="1.0.0")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def restore_excluded_files():
    """Restore any files left in .excluded/ if the server crashed during indexing."""
    # Staging dir is at RAG_ROOT/.excluded (outside input/ so GraphRAG can't scan it)
    excluded_dir = RAG_ROOT / ".excluded"
    if excluded_dir.exists():
        for f in excluded_dir.iterdir():
            try:
                f.rename(INPUT_DIR / f.name)
            except Exception:
                pass
        try:
            excluded_dir.rmdir()
        except Exception:
            pass


@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found in static/")
    return FileResponse(str(index_path))


# ─── Status ───────────────────────────────────────────────────────────────────


@app.get("/api/status")
async def get_status():
    initialized = (RAG_ROOT / "settings.yaml").exists()
    output_dir  = RAG_ROOT / "output"
    indexed = output_dir.exists() and (
        bool(list(output_dir.rglob("*.parquet")))
        or (output_dir / "lancedb").exists()
    )
    files = sorted(f.name for f in INPUT_DIR.glob("*.json")) if INPUT_DIR.exists() else []
    return {
        "initialized": initialized,
        "indexed": indexed,
        "file_count": len(files),
        "files": files,
        "workspace_path": str(RAG_ROOT),
        "input_path": str(INPUT_DIR),
    }


# ─── File endpoints ────────────────────────────────────────────────────────────


def _read_file_meta(f: Path) -> dict[str, Any]:
    """Return {name, title} for a JSON input file."""
    title = f.stem
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        title = data.get("title") or f.stem
    except Exception:
        pass
    return {"name": f.name, "title": title}


@app.get("/api/files")
async def list_files_detail():
    """List all .json input files with their parsed titles."""
    files = [_read_file_meta(f) for f in sorted(INPUT_DIR.glob("*.json"))]
    return {"files": files}


@app.get("/api/files/search")
async def search_files(q: str = ""):
    """Search file names and content using ripgrep (falls back to Python)."""
    if not q.strip():
        return await list_files_detail()

    q_lower = q.lower()
    matching: set[str] = set()

    # --- ripgrep content search ---
    try:
        proc = await asyncio.create_subprocess_exec(
            "rg", "-i", "-l", q, str(INPUT_DIR), "--glob", "*.json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        for line in stdout.decode().splitlines():
            p = Path(line.strip())
            if p.suffix == ".json":
                matching.add(p.name)
    except FileNotFoundError:
        # rg not available — fall back to Python string search
        for f in INPUT_DIR.glob("*.json"):
            try:
                if q_lower in f.read_text(encoding="utf-8").lower():
                    matching.add(f.name)
            except Exception:
                pass

    # Always also match by filename
    for f in INPUT_DIR.glob("*.json"):
        if q_lower in f.name.lower():
            matching.add(f.name)

    results = []
    for fname in sorted(matching):
        fp = INPUT_DIR / fname
        if fp.exists():
            results.append(_read_file_meta(fp))

    return {"files": results, "query": q}


@app.get("/api/files/preview/{filename}")
async def preview_file(filename: str):
    """Return the full parsed JSON content of a single input file."""
    if any(c in filename for c in ("/", "\\", "..")) or filename.startswith("."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    f = INPUT_DIR / filename
    if not f.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON: {e}")
    return {"filename": filename, "data": data}


# ─── Settings ─────────────────────────────────────────────────────────────────

# Template for GraphRAG v3.x (schema changed completely from v0.x)
_OLLAMA_TEMPLATE = """\
### GraphRAG v3 — Ollama / OpenAI-compatible local LLM ###

completion_models:
  default_completion_model:
    model_provider: openai
    model: {chat_model}
    auth_method: api_key
    api_key: ollama
    api_base: {api_base}/v1

embedding_models:
  default_embedding_model:
    model_provider: openai
    model: {embedding_model}
    auth_method: api_key
    api_key: ollama
    api_base: {api_base}/v1

### Document processing ###

input:
  type: json
  text_column: content
  title_column: title

chunking:
  type: tokens
  size: 1200
  overlap: 100
  encoding_model: o200k_base

### Storage ###

input_storage:
  type: file
  base_dir: "input"

output_storage:
  type: file
  base_dir: "output"

reporting:
  type: file
  base_dir: "logs"

cache:
  type: json
  storage:
    type: file
    base_dir: "cache"

vector_store:
  type: lancedb
  db_uri: output/lancedb

### Workflow ###

embed_text:
  embedding_model_id: default_embedding_model

extract_graph:
  completion_model_id: default_completion_model
  prompt: "prompts/extract_graph.txt"
  entity_types: [organization, person, geo, event]
  max_gleanings: 1

summarize_descriptions:
  completion_model_id: default_completion_model
  prompt: "prompts/summarize_descriptions.txt"
  max_length: 500

extract_graph_nlp:
  text_analyzer:
    extractor_type: regex_english

cluster_graph:
  max_cluster_size: 10

extract_claims:
  enabled: false
  completion_model_id: default_completion_model

community_reports:
  completion_model_id: default_completion_model
  graph_prompt: "prompts/community_report_graph.txt"
  text_prompt: "prompts/community_report_text.txt"
  max_length: 2000
  max_input_length: 8000

snapshots:
  graphml: false
  embeddings: false

### Query ###

local_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/local_search_system_prompt.txt"

global_search:
  completion_model_id: default_completion_model
  map_prompt: "prompts/global_search_map_system_prompt.txt"
  reduce_prompt: "prompts/global_search_reduce_system_prompt.txt"
  knowledge_prompt: "prompts/global_search_knowledge_system_prompt.txt"

drift_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/drift_search_system_prompt.txt"

basic_search:
  completion_model_id: default_completion_model
  embedding_model_id: default_embedding_model
  prompt: "prompts/basic_search_system_prompt.txt"
"""


@app.get("/api/settings")
async def get_settings():
    settings_path = RAG_ROOT / "settings.yaml"
    if not settings_path.exists():
        return {"content": "", "exists": False}
    return {"content": settings_path.read_text(encoding="utf-8"), "exists": True}


class SettingsPayload(BaseModel):
    content: str


@app.post("/api/settings")
async def save_settings(payload: SettingsPayload):
    settings_path = RAG_ROOT / "settings.yaml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(payload.content, encoding="utf-8")
    return {"success": True, "message": "settings.yaml saved."}


class TemplatePayload(BaseModel):
    api_base: str = "http://localhost:11434"
    chat_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"


@app.post("/api/settings/apply-template")
async def apply_template(payload: TemplatePayload):
    content = _OLLAMA_TEMPLATE.format(
        api_base=payload.api_base.rstrip("/"),
        chat_model=payload.chat_model,
        embedding_model=payload.embedding_model,
    )
    settings_path = RAG_ROOT / "settings.yaml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(content, encoding="utf-8")
    return {"success": True, "content": content}


import re as _re

@app.post("/api/settings/repair")
async def repair_settings():
    """
    Remove configuration blocks that are incompatible with GraphRAG v1.x+.
    Specifically strips the `cache:` section, whose 'file' type was removed
    from CacheFactory in newer versions.
    """
    settings_path = RAG_ROOT / "settings.yaml"
    if not settings_path.exists():
        raise HTTPException(status_code=404, detail="settings.yaml not found. Initialize the workspace first.")

    original = settings_path.read_text(encoding="utf-8")

    # Remove the entire `cache:` block (top-level key + all indented lines below it)
    # Matches `cache:` and every subsequent line that is blank or indented
    patched = _re.sub(
        r'^cache:\n(?:[ \t]+.*\n|\n)*',
        '',
        original,
        flags=_re.MULTILINE,
    )

    if patched == original:
        return {"success": True, "message": "No incompatible blocks found — settings.yaml looks fine.", "changed": False}

    settings_path.write_text(patched, encoding="utf-8")
    return {"success": True, "message": "Removed 'cache:' block from settings.yaml.", "changed": True, "content": patched}


# ─── Subprocess helpers ────────────────────────────────────────────────────────

# Headers that prevent reverse-proxy buffering (nginx, AWS ALB, Cloudflare, etc.)
_SSE_HEADERS = {
    "X-Accel-Buffering": "no",   # tells nginx not to buffer this response
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
}

_PING_INTERVAL = 10  # seconds between keep-alive pings


async def _stream_lines(process, ping_interval: int = _PING_INTERVAL):
    """
    Async generator that yields decoded lines from `process.stdout`.
    Yields None every `ping_interval` seconds when the process is silent,
    so callers can send SSE keep-alive comments to prevent proxy timeouts.
    """
    while True:
        try:
            raw = await asyncio.wait_for(process.stdout.readline(), timeout=ping_interval)
        except asyncio.TimeoutError:
            yield None  # signal: send a ping
            continue
        if not raw:
            break
        yield raw.decode("utf-8", errors="replace").rstrip()


async def _sse_subprocess(cmd: List[str]) -> StreamingResponse:
    """Stream a subprocess's stdout as SSE events with keep-alive pings."""

    async def generate():
        # Immediate ping so the connection is established before the process starts
        yield ": keep-alive\n\n"
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            async for line in _stream_lines(process):
                if line is None:
                    yield ": keep-alive\n\n"
                else:
                    yield f"data: {json.dumps({'line': line})}\n\n"
            rc = await process.wait()
            success = rc == 0
            msg = "Completed successfully." if success else f"Process exited with code {rc}."
            yield f"data: {json.dumps({'done': True, 'success': success, 'message': msg})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'done': True, 'success': False, 'message': str(exc)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream", headers=_SSE_HEADERS)


async def _sse_subprocess_with_selection(
    cmd: List[str], to_exclude: List[Path], to_index: Optional[List[Path]] = None
) -> StreamingResponse:
    """
    Like _sse_subprocess but temporarily moves `to_exclude` files out of the
    input directory before running, then restores them afterwards (even on error).
    """
    # Keep staging dir OUTSIDE input/ so GraphRAG's recursive file scan
    # cannot find the excluded files while indexing is running.
    excluded_dir = RAG_ROOT / ".excluded"

    async def generate():
        yield ": keep-alive\n\n"

        # Emit which files will be indexed vs. excluded
        if to_index is not None:
            yield f"data: {json.dumps({'line': f'[selection] Indexing {len(to_index)} file(s): {[f.name for f in to_index]}'})}\n\n"
            yield f"data: {json.dumps({'line': f'[selection] Excluding {len(to_exclude)} file(s).'})}\n\n"

        yield ": keep-alive\n\n"

        await asyncio.to_thread(excluded_dir.mkdir, exist_ok=True)
        moved: List[tuple[Path, Path]] = []

        # Move excluded files in a thread to avoid blocking the event loop
        # when there are hundreds of files to relocate.
        def _move_files():
            errors = []
            for src in to_exclude:
                dst = excluded_dir / src.name
                try:
                    src.rename(dst)
                    moved.append((dst, src))
                except Exception as e:
                    errors.append((src, e))
            return errors

        move_errors = await asyncio.to_thread(_move_files)
        if move_errors:
            src, e = move_errors[0]
            # Restore anything already moved, then abort
            for d, s in moved:
                if d.exists():
                    try:
                        await asyncio.to_thread(d.rename, s)
                    except Exception:
                        pass
            yield f"data: {json.dumps({'done': True, 'success': False, 'message': f'Could not stage files: {e}'})}\n\n"
            return

        yield ": keep-alive\n\n"

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            async for line in _stream_lines(process):
                if line is None:
                    yield ": keep-alive\n\n"
                else:
                    yield f"data: {json.dumps({'line': line})}\n\n"
            rc = await process.wait()
            success = rc == 0
            msg = "Completed successfully." if success else f"Process exited with code {rc}."
            yield f"data: {json.dumps({'done': True, 'success': success, 'message': msg})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'done': True, 'success': False, 'message': str(exc)})}\n\n"
        finally:
            # Always restore excluded files (run in thread — could be hundreds of renames)
            def _restore():
                for dst, src in moved:
                    if dst.exists():
                        try:
                            dst.rename(src)
                        except Exception:
                            pass
                try:
                    excluded_dir.rmdir()
                except Exception:
                    pass
            await asyncio.to_thread(_restore)

    return StreamingResponse(generate(), media_type="text/event-stream", headers=_SSE_HEADERS)


# ─── Workspace Operations ──────────────────────────────────────────────────────


@app.get("/api/init")
async def init_workspace():
    """
    Scaffold the workspace with `graphrag init`.
    --model / --embedding flags are passed so the command is non-interactive.
    The resulting settings.yaml is intentionally overwritten via Apply Template
    afterwards to inject the correct api_base for Ollama / LM Studio.
    """
    cmd = [
        sys.executable, "-m", "graphrag", "init",
        "--root", str(RAG_ROOT),
        "--model", "llama3.2",
        "--embedding", "nomic-embed-text",
        "--force",
    ]
    return await _sse_subprocess(cmd)


class IndexRequest(BaseModel):
    files: Optional[List[str]] = None  # None = index all files


@app.post("/api/index")
async def index_documents(request: IndexRequest):
    """Run the GraphRAG indexing pipeline, optionally limiting to selected files."""
    if not (RAG_ROOT / "settings.yaml").exists():
        raise HTTPException(
            status_code=400,
            detail="Workspace not initialized. Click 'Initialize Workspace' first.",
        )

    all_json = sorted(INPUT_DIR.glob("*.json"))
    if not all_json:
        raise HTTPException(
            status_code=400,
            detail=f"No .json files found in {INPUT_DIR}. Drop documents there first.",
        )

    cmd = [sys.executable, "-m", "graphrag", "index", "--root", str(RAG_ROOT)]

    # If a non-empty selection is provided, exclude everything else.
    # Even if to_exclude ends up empty (all files selected), we still route
    # through _sse_subprocess_with_selection so it clears old output/cache.
    if request.files:
        selected = set(request.files)
        to_exclude = [f for f in all_json if f.name not in selected]
        to_index = [f for f in all_json if f.name in selected]
        return await _sse_subprocess_with_selection(cmd, to_exclude, to_index)

    return await _sse_subprocess(cmd)


@app.post("/api/clear")
async def clear_graph():
    """Delete the output/ and cache/ directories to wipe the knowledge graph."""
    cleared = []
    errors = []
    for d in [RAG_ROOT / "output", RAG_ROOT / "cache"]:
        if d.exists():
            try:
                await asyncio.to_thread(shutil.rmtree, d)
                cleared.append(d.name)
            except Exception as e:
                errors.append(f"{d.name}: {e}")
    if errors:
        raise HTTPException(status_code=500, detail="; ".join(errors))
    return {"success": True, "cleared": cleared, "message": f"Cleared: {', '.join(cleared) or 'nothing to clear'}"}


# ─── Query ─────────────────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    question: str
    method: str = "global"


def _extract_answer(output: str) -> str:
    lines = output.strip().splitlines()
    answer_lines: List[str] = []
    capturing = False

    for line in lines:
        if "SUCCESS:" in line and "Response:" in line:
            capturing = True
            remainder = line.split("Response:", 1)[-1].strip()
            if remainder:
                answer_lines.append(remainder)
            continue
        if capturing:
            answer_lines.append(line)

    if answer_lines:
        return "\n".join(answer_lines).strip()

    clean = [
        ln for ln in lines
        if ln.strip()
        and not ln.startswith(("INFO ", "DEBUG ", "WARNING ", "ERROR "))
        and not ln[:4].isdigit()
    ]
    return "\n".join(clean).strip() or output.strip()


@app.post("/api/query")
async def query_documents(request: QueryRequest):
    if not (RAG_ROOT / "settings.yaml").exists():
        raise HTTPException(status_code=400, detail="Workspace not initialized.")
    if request.method not in ("global", "local"):
        raise HTTPException(status_code=400, detail="method must be 'global' or 'local'.")

    # v3: query is a positional argument, not --query
    cmd = [
        sys.executable, "-m", "graphrag", "query",
        "--root", str(RAG_ROOT),
        "--method", request.method,
        request.question,
    ]
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_bytes, stderr_bytes = await process.communicate()
    raw_out = stdout_bytes.decode("utf-8", errors="replace")
    raw_err = stderr_bytes.decode("utf-8", errors="replace")

    if process.returncode != 0:
        detail = raw_err.strip() or raw_out.strip() or f"Query failed (code {process.returncode})"
        raise HTTPException(status_code=500, detail=detail)

    return {
        "answer": _extract_answer(raw_out),
        "method": request.method,
        "raw": raw_out,
    }
