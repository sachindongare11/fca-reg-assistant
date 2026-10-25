"""Streamlit UI: streamlit run src/fca_rag/ui/app.py  (talks to the API at API_URL)."""

import os
import re

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
TYPE_BADGE = {"R": "🟥 Rule", "G": "🟦 Guidance", "E": "🟨 Evidential provision", "D": "🟪 Direction"}
EXAMPLES = [
    "What does SYSC 6.1.1R require?",
    "When is a firm allowed to make a cold call?",
    "What should a firm's business continuity policy cover?",
    "What is the FSCS deposit protection limit?",
]

st.set_page_config(page_title="FCA Handbook Q&A", page_icon="📘", layout="wide")
st.title("FCA Handbook Q&A")
st.caption(
    "Answers come only from the loaded FCA Handbook sourcebooks (PRIN, SYSC, COBS). Every statement "
    "is cited and checked against the cited text; anything that fails the check is removed. "
    "Not legal advice. Handbook content © FCA."
)

with st.sidebar:
    st.subheader("Settings")
    mode = st.selectbox("Retrieval", ["hybrid_rerank", "hybrid", "vector", "bm25"], index=0,
                        help="hybrid_rerank: BM25 + vector search, rank fusion, cross-encoder rerank")
    try:
        health = httpx.get(f"{API_URL}/health", timeout=5).json()
        st.markdown(f"**Index:** {health['provisions']:,} provisions  \n"
                    f"**Built:** {health['index'].get('built_at', 'n/a')}  \n"
                    f"**Answer model:** {health['answer_model']}  \n**Judge:** {health['judge_model']}")
        if health["status"] != "ok":
            st.warning("The index is empty. See the README for ingestion steps.")
    except httpx.HTTPError:
        st.error(f"API not reachable at {API_URL}")
    st.subheader("Examples")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex

question = st.text_area("Your question", key="question", height=80,
                        placeholder="e.g. What must a firm's conflicts of interest policy contain?")
if st.button("Ask", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving provisions, drafting and checking the answer..."):
        try:
            r = httpx.post(f"{API_URL}/ask", json={"question": question, "mode": mode}, timeout=180)
            r.raise_for_status()
            st.session_state["result"] = r.json()
        except httpx.HTTPError as e:
            st.error(f"Request failed: {e}")

res = st.session_state.get("result")
if res:
    cited = set(re.findall(r"\[([^\[\]]+)\]", res["answer"]))
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Answer")
        if res["refused"]:
            st.info(res["answer"])
        else:
            st.markdown(res["answer"].replace("\n- ", "\n\n- "))
        for s in res["partial"]:
            st.caption(f"⚠️ Partly supported: “{s['text'][:160]}” ({s['reason']})")
        if res["flagged"]:
            with st.expander(f"Removed by the citation check ({len(res['flagged'])})"):
                for s in res["flagged"]:
                    label = {"uncited": "no citation", "bad_citation": "cites a provision that was not retrieved"}.get(
                        s["status"], f"judge: {s['verdict']}")
                    st.markdown(f"- ~~{s['text']}~~  \n  *{label}* {s['reason']}")
        cost = "n/a" if res["cost_usd"] is None else f"${res['cost_usd']:.4f}"
        st.caption(f"Log #{res['log_id']} · {', '.join(res['models'])} · {cost} · "
                   f"{(res['latency_ms'] or 0) / 1000:.1f}s · prompts {', '.join(res['prompt_versions'].values())}")
    with right:
        st.subheader("Retrieved provisions")
        for src in res["sources"]:
            mark = "✅ cited · " if src["ref"] in cited else ""
            via = f" · via cross-reference from {src['via'][5:]}" if src["via"].startswith("xref:") else ""
            with st.expander(f"{mark}{src['ref']} · {TYPE_BADGE.get(src['type'], src['type'])}{via}",
                             expanded=src["ref"] in cited):
                st.caption(f"{src['chapter_title']} › {src['section_title']}")
                st.markdown(src["text"].replace("\n", "  \n"))
                st.markdown(f"Look up **{src['ref']}** on the [FCA Handbook]({src['link']}).")
