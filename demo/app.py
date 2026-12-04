"""Streamlit host for the RE-Matching inference explorer."""
import streamlit as st
import streamlit.components.v1 as components

from core import HERE, load_study
from studio import checkpoint_available, run_studio

st.set_page_config(page_title="RE-Matching · Inference", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
html,body,[data-testid="stAppViewContainer"],.stApp{background:#09090B;margin:0;padding:0;overflow:hidden}
[data-testid="stMain"]{overflow:hidden}
[data-testid="stHeader"],[data-testid="stToolbar"],footer{display:none}
[data-testid="stMainBlockContainer"],.block-container{width:100%;max-width:100%;padding:0;margin:0;min-height:0}
[data-testid="stVerticalBlock"]{gap:0}
iframe[title*="rematching_explorer"]{display:block;border:0;width:100%}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def model_engine(checkpoint_sha256):
    from engines import Engine
    return Engine(expected_sha256=checkpoint_sha256)


study = st.cache_data(show_spinner=False)(load_study)()
motion = components.declare_component("rematching_explorer", path=str(HERE / "frontend"))
event = motion(study=study, response=st.session_state.get("response"), live=checkpoint_available(),
               key="explorer", default=None)
current = st.session_state.get("response")
if isinstance(event, dict) and event.get("id") and (not current or event["id"] != current["id"]):
    try:
        if event.get("action") != "run":
            raise ValueError("Thao tác không hợp lệ.")
        response = {"id": event["id"], "cases": run_studio(event.get("config"), study, model_engine)}
    except Exception as exc:
        response = {"id": event["id"], "error": str(exc)}
    st.session_state["response"] = response
    st.rerun()
