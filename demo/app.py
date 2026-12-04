"""Streamlit host for the RE-Matching inference explorer."""
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="RE-Matching · Inference", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
html,body,[data-testid="stAppViewContainer"],.stApp{background:#09090B;margin:0;padding:0;overflow:hidden}
[data-testid="stMain"]{overflow:hidden}
[data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none}
[data-testid="stMainBlockContainer"],.block-container{width:100%;max-width:100%;padding:0;margin:0;min-height:0}
[data-testid="stVerticalBlock"]{gap:0}
iframe[title*="rematching_explorer"]{display:block;border:0;width:100%}
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_study():
    return json.loads((HERE / "data" / "study.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def model_engine(checkpoint_sha256):
    from engine import Engine
    return Engine(expected_sha256=checkpoint_sha256)


def run_edit(event, study):
    base = next((case for case in study["cases"] if case["id"] == event.get("case")), None)
    if base is None:
        raise ValueError("Không tìm thấy ca gốc.")
    sentence = event.get("sentence")
    if not isinstance(sentence, str) or len(sentence) > 6000:
        raise ValueError("Câu phải là văn bản dài tối đa 6.000 ký tự.")
    words = sentence.split()
    if not 2 <= len(words) <= 512:
        raise ValueError("Cần từ 2 đến 512 token cách nhau bằng dấu cách.")
    spans = {}
    for role in ("head", "tail"):
        span = event.get(role)
        if (not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span)
                or not 0 <= span[0] < span[1] <= len(words)):
            raise ValueError(f"Span {role} phải có dạng [đầu, cuối) trong câu.")
        spans[role] = span
    case = dict(base, **spans, sentence=words)
    if all(case[key] == base[key] for key in ("sentence", "head", "tail")):
        return dict(base, mode="replay")
    case.update(title="Câu đã sửa", source=f'Tùy chỉnh từ {base["source"]}', gold=None, mode="live")
    try:
        case.update(model_engine(study["checkpoint_sha256"]).trace(case, study["domains"][case["domain"]]))
    except ModuleNotFoundError as exc:
        raise ValueError("Cần cài dependencies của mô hình bằng run.ps1 -WithModel.") from exc
    return case


study = load_study()
motion = components.declare_component("rematching_explorer", path=str(HERE / "frontend"))
event = motion(study=study, response=st.session_state.get("response"),
               key="explorer", default=None)
current = st.session_state.get("response")
if isinstance(event, dict) and event.get("id") and (not current or event["id"] != current["id"]):
    try:
        response = {"id": event["id"], "case": run_edit(event, study)}
    except Exception as exc:
        response = {"id": event["id"], "error": str(exc)}
    st.session_state["response"] = response
    st.rerun()
