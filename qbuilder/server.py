"""Local web pages: the paper builder, and a dashboard at /dashboard.

    python -m qbuilder.server

The page sends a request and reads back one JSON event per line, so each
question appears as soon as it is written.
"""
import argparse
import json
import threading
import webbrowser
from contextlib import closing
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from . import report
from .ollama import OllamaError
from .paper import rewrite_question, write_paper
from .search import QuestionSearch

WEB = Path(__file__).parent / "web"
PAGES = {"/": WEB / "index.html", "/dashboard": WEB / "dashboard.html"}
REPORTS = {"/api/report": report.overview, "/api/run": report.run,
           "/api/sources": report.sources, "/api/health": report.health}
REQUESTS = {"/api/paper": ("seed",), "/api/question": ("seed", "number", "attempt"), "/api/evaluate": ("limit",)}


class PaperBuilder:
    """Produces the events that the pages display."""

    def __init__(self, engine):
        self.engine = engine

    def paper(self, seed):
        """Plan a paper, then write its questions one by one."""
        with closing(write_paper(self.engine, seed)) as results:
            yield {"event": "plan", "slots": [asdict(slot) for slot in next(results)]}
            for result in results:
                yield self._event(*result)

    def question(self, seed, number, attempt):
        """Write one question of a paper again, starting from a different past question."""
        yield self._event(*rewrite_question(self.engine, seed, number, attempt))

    def evaluate(self, limit):
        """Score the newest questions that have no scores yet."""
        from .evaluate import evaluate  # RAGAS takes seconds to load, so only when it is needed
        with closing(evaluate(self.engine, limit)) as results:
            for result in results:
                yield {"event": "score", **result}

    @staticmethod
    def _event(slot, draft, error):
        if draft:
            return {"event": "question", "draft": asdict(draft)}
        return {"event": "failed", "number": slot.number, "error": error}


def parse_request(path, body):
    """Return (method name, arguments) for a valid request. Raises ValueError otherwise."""
    fields = REQUESTS.get(path)
    data = json.loads(body)
    if fields is None or not isinstance(data, dict) or any(type(data.get(f)) is not int for f in fields):
        raise ValueError("Unknown request.")
    if "number" in fields and not 1 <= data["number"] <= 10:
        raise ValueError("No such question.")
    return path.rsplit("/", 1)[1], {f: data[f] for f in fields}


def make_handler(builder):
    gpu = threading.Lock()  # the GPU can only do one job at a time

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            if url.path in PAGES:
                self._start("text/html; charset=utf-8")
                self.wfile.write(PAGES[url.path].read_bytes())
            elif url.path in REPORTS:
                try:
                    data = REPORTS[url.path](**dict(parse_qsl(url.query)))
                except (TypeError, ValueError, LookupError):
                    return self.send_error(400)
                self._start("application/json")
                self._send(data)
            else:
                self.send_error(404)

        def do_POST(self):
            # Read the body even if it is refused: Windows drops the reply if data is left unread.
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            # Other websites cannot send this content type here without permission.
            if self.headers.get("Content-Type") != "application/json":
                return self.send_error(415)
            try:
                name, arguments = parse_request(self.path, body)
            except ValueError as error:
                return self.send_error(400, str(error))
            self._start("application/x-ndjson")
            if not gpu.acquire(blocking=False):
                return self._send({"event": "error", "error": "The model is busy with another job. Try again when it ends."})
            try:
                with closing(getattr(builder, name)(**arguments)) as events:
                    for event in events:
                        self._send(event)
            except OllamaError as error:
                self._send({"event": "error", "error": str(error)})
            except ConnectionError:
                pass  # the page was closed or Stop was pressed
            finally:
                gpu.release()

        def _start(self, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def _send(self, event):
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Open the question paper builder.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = parser.parse_args()

    print("Loading the question bank...")
    report.close_unfinished()
    builder = PaperBuilder(QuestionSearch.from_bank())
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(builder))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Ready at {url}  (press Ctrl+C to stop)\nDashboard at {url}/dashboard")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")


if __name__ == "__main__":
    main()
