import os

os.environ.update(
    OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1"
)
import streamlit as st
from live import Pipeline, policies, decide, highlight

st.set_page_config(page_title="Evidence desk · RAGTruth", page_icon="🔎", layout="wide")
st.html(
    """<style>
.block-container{max-width:1260px;padding-top:4rem}
.kicker{color:#118679;letter-spacing:.14em;font-size:.76rem;font-weight:700}
.answer{white-space:pre-wrap;overflow-wrap:anywhere;font-size:1.16rem;line-height:1.7}
mark{background:#ffd59f;color:#562d06;border-radius:4px;padding:1px 2px}
</style>"""
)


@st.cache_resource
def engine():
    return Pipeline()


options = policies()
with st.sidebar:
    st.subheader("Decision policy")
    budget = st.radio(
        "Calibration error budget",
        [10, 15, 20, 25],
        index=1,
        format_func=lambda n: f"{n}%  ·  " + ("Original" if n == 10 else "Exploratory"),
    )
    policy = options[budget]
    if policy["abstain_all"]:
        st.warning("The original policy abstains on every answer.")
    else:
        st.metric("Required confidence", f'{policy["upper"]:.0%}')
        st.caption(
            "Flag at or above the upper threshold. Support below 50% when confidence is sufficient. Otherwise abstain."
        )
    st.info(
        "Budgets are calibration targets. Live retrieval changes the evidence, so actual error may differ."
    )
    st.divider()
    st.html('<div class="kicker">LOCAL MODELS</div>')
    st.write("MiniLM · FAISS\n\nQwen3 1.7B · 4-bit\n\nLettuceDetect · ModernBERT")
    st.caption(
        "Evidence comes from the RAGTruth training split. Passages may be incomplete or outdated."
    )

st.html('<div class="kicker">RAG_HALL &nbsp; / &nbsp; LOCAL EVIDENCE CHECK</div>')
st.title("Evidence desk")
st.write(
    "Ask a question, inspect the retrieved passages and check which claims may lack support."
)
with st.form("ask"):
    q = st.text_input("Question", value="How do ocean waves work?", max_chars=500)
    submit = st.form_submit_button("Ask and verify", type="primary")
if submit:
    st.session_state.pop("result", None)
    if not q.strip():
        st.warning("Enter a question.")
    else:
        with st.spinner("Running locally…"):
            status = st.empty()
            try:
                status.caption("Loading the local index")
                st.session_state.result = engine().ask(q, status.caption)
            except Exception as exc:
                st.error(
                    f"Retrieval or inference unavailable ({type(exc).__name__}). No decision issued."
                )
            finally:
                status.empty()
if "result" not in st.session_state:
    st.caption(
        "Try “What is solar power used for?” or “Why are greenhouse gases important to life on Earth?”"
    )
    st.stop()
r = st.session_state.result
label, p, reason = decide(r, policy)
st.html('<div class="kicker">VERIFICATION RECORD</div>')
st.text(r["question"])
left, right = st.columns([1.12, 1])
with left:
    with st.container(border=True):
        st.subheader("Grounding decision")
        {"Supported": st.success, "Flagged": st.error, "Abstain": st.warning}[label](
            f"**{label}** · {reason}"
        )
        if p is not None:
            a, b = st.columns(2)
            a.metric("Unsupported probability", f"{p:.1%}")
            b.metric("Class confidence", f"{max(p,1-p):.1%}")
            st.progress(float(p))
            st.caption(
                f"Raw maximum token score {r['score']:.5g} · Calibrated on Qwen3 answers with supplied evidence."
            )
        if r["answer"]:
            st.subheader(
                "Generated answer" if label == "Supported" else "Draft for review"
            )
            st.html(
                '<div class="answer">' + highlight(r["answer"], r["spans"]) + "</div>"
            )
            if p is not None:
                st.caption(
                    "Orange marks raw LettuceDetect spans. The calibrated decision applies to the entire answer."
                )
                if not r["spans"]:
                    st.caption(
                        "No token crossed the raw detector threshold. Unsupported claims may still be present."
                    )
                else:
                    for s in r["spans"]:
                        st.text(
                            f"Characters {s['start']}–{s['end']} · score {s['confidence']:.2%} · {s['text']}"
                        )
with right:
    st.subheader("Retrieved evidence")
    for i, doc in enumerate(r["docs"], 1):
        with st.expander(
            f"{i}  ·  Source {doc['source']}  ·  cosine {doc['similarity']:.3f}",
            expanded=i == 1,
        ):
            st.text(doc["text"])
    st.caption(
        "Cosine similarity measures retrieval relevance. It does not establish factual support."
    )
