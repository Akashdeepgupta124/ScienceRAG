import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from qbuilder import server
from qbuilder.ollama import OllamaError


class FakeBuilder:
    def paper(self, seed):
        yield {"event": "plan", "slots": [seed]}
        yield {"event": "question", "draft": "Ω"}

    def question(self, seed, number, attempt):
        raise OllamaError("Ollama is off")
        yield


@pytest.fixture
def request_to():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(FakeBuilder()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def send(method, path, body=None, content_type="application/json"):
        connection = http.client.HTTPConnection(*httpd.server_address, timeout=5)
        connection.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": content_type})
        response = connection.getresponse()
        return response.status, response.read().decode()

    yield send
    httpd.shutdown()
    httpd.server_close()


def test_serves_only_the_page(request_to):
    status, page = request_to("GET", "/")
    assert status == 200 and "Science Paper Builder" in page
    assert request_to("GET", "/../bank.py")[0] == 404


def test_streams_one_event_per_line(request_to):
    status, body = request_to("POST", "/api/paper", {"seed": 5})
    assert status == 200
    assert [json.loads(line) for line in body.splitlines()] == [
        {"event": "plan", "slots": [5]}, {"event": "question", "draft": "Ω"}]


def test_reports_when_ollama_is_off(request_to):
    _, body = request_to("POST", "/api/question", {"seed": 1, "number": 2, "attempt": 1})
    assert json.loads(body) == {"event": "error", "error": "Ollama is off"}


@pytest.mark.parametrize("path, body", [
    ("/api/paper", {}), ("/api/paper", {"seed": "x"}), ("/api/paper", [1]), ("/api/other", {"seed": 1}),
    ("/api/question", {"seed": 1, "number": 11, "attempt": 1}),
])
def test_refuses_bad_requests(request_to, path, body):
    assert request_to("POST", path, body)[0] == 400


def test_refuses_requests_other_websites_could_send(request_to):
    assert request_to("POST", "/api/paper", {"seed": 1}, content_type="text/plain")[0] == 415


def test_serves_the_dashboard_and_its_data(request_to):
    assert "Dashboard" in request_to("GET", "/dashboard")[1]
    assert json.loads(request_to("GET", "/api/report?days=7")[1])["runs"] == []
    for path in ("/api/report?days=x", "/api/report?other=1", "/api/run", "/api/run?id=unknown"):
        assert request_to("GET", path)[0] == 400


def test_a_second_job_is_refused_while_one_runs(request_to, monkeypatch):
    started, finish = threading.Event(), threading.Event()

    def slow(self, seed):
        started.set()
        finish.wait(5)
        yield {"event": "plan", "slots": []}

    monkeypatch.setattr(FakeBuilder, "paper", slow)
    first = threading.Thread(target=request_to, args=("POST", "/api/paper", {"seed": 1}))
    first.start()
    started.wait(5)
    assert "busy" in request_to("POST", "/api/paper", {"seed": 2})[1]
    finish.set()
    first.join()
