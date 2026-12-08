"""Turns the recorded spans and scores into the numbers on the dashboard."""
import json
import time
from collections import Counter, defaultdict
from statistics import mean, median

from . import gpu, ollama, paths
from .bank import load_bank
from .trace import execute

DAY = 24 * 60 * 60
JOBS = ("paper", "rewrite", "evaluation")  # the spans that start a run


def close_unfinished():
    """Mark spans left open by a crash. One that is still at work corrects itself when it ends."""
    execute("UPDATE spans SET status = 'stopped' WHERE status = 'running'")


def load_spans(where, parameters):
    """Spans without their large texts, oldest first."""
    rows = execute("SELECT id, run, parent, name, started, seconds, status, error, attributes "
                   f"FROM spans WHERE {where} ORDER BY started", parameters)
    return [row | {"attributes": json.loads(row["attributes"])} for row in rows]


def group(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def percentile(values, share):
    """Nearest-rank percentile, or None without values."""
    return sorted(values)[min(int(share * len(values)), len(values) - 1)] if values else None


def overview(days="0"):
    """Everything on the main view, for runs started in the last `days` (0 = all)."""
    since = time.time() - float(days) * DAY if float(days) else 0
    spans = load_spans("run IN (SELECT id FROM spans WHERE parent IS NULL AND started >= ?)", (since,))
    by_name = group(spans, lambda s: s["name"])
    by_run = group(spans, lambda s: s["run"])
    by_id = {s["id"]: s for s in spans}
    jobs = [s for s in spans if s["parent"] is None and s["name"] in JOBS]
    job_names = {s["id"]: s["name"] for s in jobs}
    questions = [q for q in by_name["question"] if q["status"] in ("ok", "error")]
    attempts = group(by_name["attempt"], lambda a: a["parent"])
    scores = [s | {"type": by_id[s["question"]]["attributes"]["type"]}
              for s in execute("SELECT question, metric, value, error, seconds FROM scores") if s["question"] in by_id]
    return {
        "totals": totals(questions, attempts, by_name["llm"]),
        "quality": quality(scores),
        "stages": stages(by_name, job_names),
        "latency": latency(questions),
        "recent": [question_row(q, attempts, scores) for q in questions[-60:]],
        "rejections": Counter(a["error"] for a in by_name["attempt"] if a["status"] == "error").most_common(),
        "models": models(by_name, job_names),
        "retrieval": retrieval(by_name),
        "chapters": Counter(q["attributes"]["chapter"] for q in questions).most_common(),
        "runs": [job_row(job, by_run[job["id"]]) for job in reversed(jobs[-100:])],
    }


def totals(questions, attempts, llm):
    written = [q for q in questions if q["status"] == "ok"]
    return {
        "written": len(written), "failed": len(questions) - len(written),
        "first_try": average([len(attempts[q["id"]]) == 1 and q["status"] == "ok" for q in questions]),
        "median_seconds": median(q["seconds"] for q in written) if written else None,
        "tokens": sum(s["attributes"].get(k, 0) for s in llm for k in ("prompt_tokens", "output_tokens")),
    }


def quality(scores):
    """Per metric: the mean, how many questions were scored, and the mean for each question type."""
    return {metric: {
        "mean": average(s["value"] for s in rows),
        "scored": sum(s["value"] is not None for s in rows),
        "unscored": sum(s["value"] is None for s in rows),
        "seconds": mean(s["seconds"] for s in rows),
        "by_type": {kind: average(s["value"] for s in of_type)
                    for kind, of_type in group(rows, lambda s: s["type"]).items()},
    } for metric, rows in group(scores, lambda s: s["metric"]).items()}


def stages(by_name, job_names):
    """Seconds spent in each step of writing questions."""
    def seconds(name, *statuses):
        return sum(s["seconds"] or 0 for s in by_name[name]
                   if s["status"] in statuses and job_names.get(s["run"]) != "evaluation")

    return {"retrieving": seconds("retrieve", "ok"), "writing": seconds("attempt", "ok"),
            "rejected": seconds("attempt", "error")}


def latency(questions):
    return [{"type": kind, "count": len(rows), "p50": percentile([q["seconds"] for q in rows], 0.5),
             "p95": percentile([q["seconds"] for q in rows], 0.95)}
            for kind, rows in group(questions, lambda q: q["attributes"]["type"]).items()]


def question_row(question, attempts, scores):
    return {"id": question["id"], "run": question["run"], "started": question["started"],
            "seconds": question["seconds"], "status": question["status"], "error": question["error"],
            "attempts": len(attempts[question["id"]]),
            "scores": {s["metric"]: s["value"] for s in scores if s["question"] == question["id"]},
            **{k: question["attributes"][k] for k in ("number", "type", "chapter")}}


def models(by_name, job_names):
    """Calls, tokens and speed for each model and the work it did."""
    def use(call):
        if call["name"] == "embed":
            return "embedding"
        return "judging" if job_names.get(call["run"]) == "evaluation" else "writing"

    rows = []
    for (job, model), calls in group(by_name["llm"] + by_name["embed"], lambda s: (use(s), s["attributes"]["model"])).items():
        def values(field):
            return [c["attributes"][field] for c in calls if field in c["attributes"]]

        seconds = [c["seconds"] for c in calls if c["seconds"] is not None]
        rows.append({"use": job, "model": model, "calls": len(calls), "errors": sum(c["status"] == "error" for c in calls),
                     "prompt_tokens": sum(values("prompt_tokens")), "output_tokens": sum(values("output_tokens")),
                     "tokens_per_second": average(values("tokens_per_second")), "longest_prompt": max(values("prompt_tokens"), default=0),
                     "p50": percentile(seconds, 0.5), "p95": percentile(seconds, 0.95), "load_seconds": sum(values("load_seconds"))})
    return sorted(rows, key=lambda row: -row["calls"])


def retrieval(by_name):
    """How close the retrieved questions are to their starting question, and which search found them."""
    retrieved = [item for s in by_name["retrieve"] for role in ("style", "topic") for item in s["attributes"].get(role, ())]
    found = [item for s in by_name["search"] for item in s["attributes"].get("results", ())]
    by_both = sum(bool(r["keyword_rank"] and r["semantic_rank"]) for r in found)
    by_keyword = sum(not r["semantic_rank"] for r in found)
    return {
        "similarity": average(item["similarity"] for item in retrieved),
        "found_by": {"both": by_both, "meaning only": len(found) - by_both - by_keyword, "keywords only": by_keyword},
        "p50": percentile([s["seconds"] for s in by_name["retrieve"] if s["seconds"] is not None], 0.5),
        "borrowed": sum(s["attributes"].get("borrowed", 0) for s in by_name["retrieve"]),
    }


def job_row(job, spans):
    llm = [s["attributes"] for s in spans if s["name"] == "llm"]
    questions = [s for s in spans if s["name"] in ("question", "evaluate")]
    return {"id": job["id"], "name": job["name"], "seed": job["attributes"].get("seed"), "started": job["started"],
            "seconds": job["seconds"], "status": job["status"], "error": job["error"],
            "questions": len(questions), "failed": sum(q["status"] == "error" for q in questions),
            "calls": len(llm), "tokens": sum(a.get("prompt_tokens", 0) + a.get("output_tokens", 0) for a in llm)}


def run(id):
    """One run in full: its spans with their texts, its scores and the GPU readings."""
    spans = load_spans("run = ?", (id,))
    details = {row["id"]: json.loads(row["detail"]) for row in execute("SELECT id, detail FROM spans WHERE run = ?", (id,))}
    job = next(s for s in spans if s["id"] == id) if spans else None
    if job is None:
        raise LookupError(id)
    end = job["started"] + job["seconds"] if job["seconds"] is not None else time.time()
    return {
        "spans": [s | {"detail": details[s["id"]]} for s in spans],
        "scores": execute("SELECT scores.* FROM scores JOIN spans ON spans.id = question WHERE run = ?", (id,)),
        "gpu": execute("SELECT * FROM gpu WHERE time BETWEEN ? AND ? ORDER BY time", (job["started"] - 1, end + 1)),
    }


def sources(ids):
    """The past questions with these comma-separated ids, in the same order."""
    bank = {q.id: q for q in load_bank()}
    return [{"id": q.id, "source": q.source, "type": q.type, "chapter": q.chapter, "text": q.text}
            for q in (bank[id] for id in ids.split(","))]


def health():
    """The state of the system right now."""
    try:
        loaded = [{"name": m["name"], "gpu_mb": m["size_vram"] / 1e6, "on_gpu": m["size_vram"] / max(m["size"], 1)}
                  for m in ollama.call("ps", timeout=5)["models"]]
        version = ollama.call("version", timeout=5)["version"]
    except ollama.OllamaError:
        loaded, version = [], None
    return {"ollama": version, "loaded": loaded, "gpu": gpu.read(),
            "trace_mb": paths.TRACES.stat().st_size / 1e6 if paths.TRACES.exists() else 0}
