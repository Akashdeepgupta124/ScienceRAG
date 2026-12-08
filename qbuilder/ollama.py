"""Minimal client for the local Ollama server. Every model call is traced."""
import json
import urllib.error
import urllib.request

from .trace import span

BASE_URL = "http://127.0.0.1:11434"  # "localhost" adds 2 s per call on Windows (IPv6 is tried first)
NANO = 1e9  # Ollama reports durations in nanoseconds


class OllamaError(RuntimeError):
    """Ollama is unreachable or refused the request."""


def call(endpoint, payload=None, timeout=300):
    """GET the endpoint, or POST to it if there is a payload."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"{BASE_URL}/api/{endpoint}", data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise OllamaError(f"Ollama rejected the request: {error.read().decode(errors='replace')}") from error
    except OSError as error:  # includes URLError and timeouts
        raise OllamaError(f"Cannot reach Ollama at {BASE_URL}. Is it running?") from error


def embed(texts, model):
    """Return one embedding (a list of floats) per text."""
    with span("embed", model=model, texts=len(texts)) as s:
        reply = call("embed", {"model": model, "input": texts})
        s.set(prompt_tokens=reply.get("prompt_eval_count", 0))
        return reply["embeddings"]


def chat_json(system, prompt, schema, model, seed, temperature=0.7):
    """Return the model's reply, parsed from JSON that follows the schema.

    Raises ValueError if the reply is unfinished.
    """
    with span("llm", model=model, seed=seed, temperature=temperature) as s:
        s.detail.update(system=system, prompt=prompt)
        reply = call("chat", {
            "model": model, "stream": False, "think": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "options": {"num_ctx": 8192, "num_predict": 1500, "temperature": temperature, "seed": seed},
        })
        content = reply["message"]["content"]
        s.detail.update(reply=content)
        s.set(prompt_tokens=reply.get("prompt_eval_count", 0), output_tokens=reply["eval_count"],
              tokens_per_second=round(reply["eval_count"] / max(reply["eval_duration"] / NANO, 1e-6), 1),
              load_seconds=round(reply.get("load_duration", 0) / NANO, 2), finish=reply["done_reason"])
        if reply["done_reason"] != "stop":
            raise ValueError("The model's reply was cut off.")
        return json.loads(content)
