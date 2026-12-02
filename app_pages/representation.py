import streamlit as st
import plotly.graph_objects as go

from src.complex_representation import build_polar_figure, compute_features


st.title("Dense vector representations")

if "input_pairs" not in st.session_state:
    st.warning("Load a CSV or Parquet file first.")
    st.stop()

default_model = st.session_state.get(
    "embedding_model_id",
    "sentence-transformers/all-MiniLM-L6-v2",
)
model_id = st.text_input(
    "Hugging Face embedding model",
    value=default_model,
)
st.link_button(
    "Browse Hugging Face embedding models",
    "https://huggingface.co/models?library=sentence-transformers",
)

if st.button("Compute representation", type="primary"):
    if not model_id.strip():
        st.error("Enter a Hugging Face model ID.")
        st.stop()

    try:
        with st.spinner("Computing embeddings and complex representations..."):
            computed = compute_features(
                st.session_state["input_pairs"],
                model_name=model_id.strip(),
            )
        st.session_state["representation_results"] = computed
        st.session_state["embedding_model_id"] = model_id.strip()
        st.session_state.pop("calibration_result", None)
    except Exception as exc:
        st.error(f"Representation could not be computed: {exc}")
        st.stop()

results = st.session_state.get("representation_results")
if results is not None:
    calibration = st.session_state.get("calibration_result")
    theta_s = calibration["theta_s"] if calibration else None
    theta_c = calibration["theta_c"] if calibration else None

    figure = build_polar_figure(
        results,
        theta_s=theta_s,
        theta_c=theta_c,
    )
    st.plotly_chart(figure, use_container_width=True, theme=None)
