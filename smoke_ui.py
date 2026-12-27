import os

os.environ.update(
    OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1"
)
from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=240).run()
assert not app.exception
app.button[0].click().run()
assert not app.exception and not any("unavailable" in e.value for e in app.error)
r = app.session_state["result"]
print(r.get("reason"), r.get("score"), len(app.metric), flush=True)
assert len(app.metric) == 3 and len(r["docs"]) == 3
app.radio[0].set_value(10).run()
assert not app.exception and app.session_state["result"] == r
assert any("Abstain" in w.value for w in app.warning)
app.text_input[0].set_value("zxqv9871 fzzqxv921")
app.button[0].click().run()
assert (
    not app.exception and "Generation skipped" in app.session_state["result"]["reason"]
)
print("Streamlit smoke passed")
