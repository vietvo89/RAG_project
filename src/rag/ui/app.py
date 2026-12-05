"""Streamlit chat UI for the RAG API. It only talks to the API over HTTP.

Run:  streamlit run src/rag/ui/app.py
Env:  RAG_API_URL (default http://localhost:8000), RAG_API_KEY (prefills the sidebar)
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Iterator
from typing import Any

import httpx
import streamlit as st

DEFAULT_API = os.getenv("RAG_API_URL", "http://localhost:8000")
DEFAULT_KEY = os.getenv("RAG_API_KEY", "")

st.set_page_config(page_title="Research Paper Assistant", page_icon="📚", layout="wide")


def _headers(key: str) -> dict[str, str]:
    return {"X-API-Key": key, "Content-Type": "application/json"}


@st.cache_data(ttl=30, show_spinner=False)
def load_catalog(api_url: str, key: str) -> dict[str, Any]:
    with httpx.Client(timeout=10) as client:
        resp = client.get(f"{api_url}/v1/models", headers=_headers(key))
        resp.raise_for_status()
        return resp.json()


def _error_detail(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except ValueError:
        return resp.text


def _iter_sse(lines: Iterable[str]) -> Iterator[tuple[str, dict[str, Any]]]:
    event: str | None = None
    for line in lines:
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:") and event:
            yield event, json.loads(line[len("data:") :].strip())
        elif not line:
            event = None


def stream_answer(api_url: str, key: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    trace: list[str] = []
    result: dict[str, Any] | None = None
    status = st.status("Working on it…", expanded=True)
    try:
        with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            with client.stream(
                "POST", f"{api_url}/v1/query/stream", json=payload, headers=_headers(key)
            ) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise RuntimeError(_error_detail(resp))
                for event, data in _iter_sse(resp.iter_lines()):
                    if event == "node":
                        trace.append(data["node"])
                        status.write(f"✓ {data['node']}")
                    elif event == "result":
                        result = data
                    elif event == "error":
                        raise RuntimeError(data.get("detail", "unknown error"))
    except (httpx.HTTPError, RuntimeError) as exc:
        status.update(label="Request failed", state="error", expanded=True)
        st.error(str(exc))
        return None
    status.update(label=f"Done in {len(trace)} steps", state="complete", expanded=False)
    if result is None:
        st.error("The API returned no answer.")
        return None
    result["trace"] = trace
    return result


def render_details(meta: dict[str, Any]) -> None:
    if meta["grounded"]:
        st.success("Grounded: the judge found every claim supported by the retrieved chunks.")
    else:
        reason = meta.get("grounding_feedback") or "no answer was verified"
        st.warning(f"Not verified. Judge said: {reason}")

    if meta["citations"]:
        st.markdown("**Sources**")
        for c in meta["citations"]:
            st.markdown(f"[{c['index']}] `{c['source']}`")
            st.caption(c["snippet"])

    with st.expander(f"Retrieved context: {len(meta['context'])} chunks sent to the model"):
        for i, chunk in enumerate(meta["context"], start=1):
            st.markdown(f"**[{i}]** `{chunk['source']}` · score {chunk['score']:.4f}")
            st.text(chunk["text"])

    with st.expander("Agent steps"):
        st.write(" → ".join(meta["trace"]) or "(none)")


def reset_conversation() -> None:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.messages = []


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("API URL", DEFAULT_API).rstrip("/")
    api_key = st.text_input("API key", DEFAULT_KEY, type="password")
    try:
        catalog = load_catalog(api_url, api_key)
    except httpx.HTTPStatusError as exc:
        st.error(
            f"API rejected the request ({exc.response.status_code}): {_error_detail(exc.response)}"
        )
        st.stop()
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the API at {api_url}: {exc}")
        st.stop()

    st.header("Model")
    default = catalog["default"]
    options = list(catalog["options"])
    if default not in options:
        options.insert(0, default)
    labels = [f"{o['provider']} · {o['model']}" for o in options]
    default_label = f"{default['provider']} · {default['model']}"
    choice = st.selectbox("LLM", labels, index=labels.index(default_label))
    chosen = options[labels.index(choice)]
    if catalog.get("local_error"):
        st.warning(catalog["local_error"])

    st.header("Generation settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05)
    max_tokens = st.slider("Max output tokens", 64, 4096, 1024, 64)
    retrieval_top_k = st.slider("Retrieval candidates (top-k)", 1, 100, 20)
    rerank_top_n = st.slider("Chunks given to the model (rerank top-n)", 1, 20, 5)
    max_retrieval = st.slider("Max retrieval attempts", 1, 5, 2)
    max_generation = st.slider("Max generation attempts", 1, 5, 2)

    st.divider()
    if st.button("New conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

# ---------------------------------------------------------------- main
if "thread_id" not in st.session_state:
    reset_conversation()

st.title("📚 Research Paper Assistant")
st.caption("Answers come from the indexed papers only, and each one lists its sources.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_details(message["meta"])

question = st.chat_input("Ask a question about your papers…")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    payload = {
        "question": question,
        "thread_id": st.session_state.thread_id,
        "options": {
            "llm_provider": chosen["provider"],
            "llm_model": chosen["model"],
            "llm_temperature": temperature,
            "llm_max_tokens": max_tokens,
            "retrieval_top_k": retrieval_top_k,
            "rerank_top_n": rerank_top_n,
            "max_retrieval_attempts": max_retrieval,
            "max_generation_attempts": max_generation,
        },
    }
    with st.chat_message("assistant"):
        meta = stream_answer(api_url, api_key, payload)
        if meta is not None:
            st.markdown(meta["answer"])
            render_details(meta)
            st.session_state.messages.append(
                {"role": "assistant", "content": meta["answer"], "meta": meta}
            )
