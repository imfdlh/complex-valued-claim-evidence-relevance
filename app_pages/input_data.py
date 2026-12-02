from io import BytesIO

import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def read_uploaded_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    file = BytesIO(file_bytes)
    suffix = file_name.rsplit(".", 1)[-1].lower()

    if suffix == "csv":
        return pd.read_csv(file)
    if suffix in {"parquet", "pq"}:
        return pd.read_parquet(file)

    raise ValueError("Only CSV and Parquet files are supported.")


def choose_default(columns: list[str], candidates: tuple[str, ...]) -> int:
    lowered = {str(column).lower(): index for index, column in enumerate(columns)}
    for candidate in candidates:
        if candidate in lowered:
            return lowered[candidate]
    return 0


st.title("Input data")

uploaded_file = st.file_uploader(
    "Upload a CSV or Parquet file",
    type=["csv", "parquet", "pq"],
)

if uploaded_file is not None:
    try:
        raw_df = read_uploaded_data(uploaded_file.getvalue(), uploaded_file.name)
        raw_df.columns = raw_df.columns.map(str)
    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")
        st.stop()

    columns = [str(column) for column in raw_df.columns]
    if len(columns) < 2:
        st.error("The file must contain at least two text columns.")
        st.stop()

    with st.form("column_mapping"):
        claim_column = st.selectbox(
            "Claim column",
            options=columns,
            index=choose_default(columns, ("claim", "hypothesis")),
        )
        text_column = st.selectbox(
            "Evidence text column",
            options=columns,
            index=choose_default(columns, ("text", "premise", "evidence")),
        )

        label_options = ["(none)"] + columns
        default_label_index = (
            columns.index("y") + 1 if "y" in columns else 0
        )
        label_column = st.selectbox(
            "Label column (optional)",
            options=label_options,
            index=default_label_index,
        )

        submitted = st.form_submit_button("Load data")

    if submitted:
        if claim_column == text_column:
            st.error("Claim and evidence text must use different columns.")
            st.stop()

        pairs = pd.DataFrame(
            {
                "claim": raw_df[claim_column],
                "text": raw_df[text_column],
            }
        )

        pairs["claim"] = pairs["claim"].fillna("").astype(str).str.strip()
        pairs["text"] = pairs["text"].fillna("").astype(str).str.strip()
        pairs = pairs.loc[
            pairs["claim"].ne("") & pairs["text"].ne("")
        ].copy()

        if pairs.empty:
            st.error("No non-empty claim–evidence pairs were found.")
            st.stop()

        if label_column != "(none)":
            labels = pd.to_numeric(raw_df.loc[pairs.index, label_column], errors="coerce")
            if labels.isna().any():
                st.error("The selected label column must contain numeric values.")
                st.stop()

            allowed_labels = {-1, 0, 1}
            observed_labels = set(labels.astype(int).unique().tolist())
            if not observed_labels.issubset(allowed_labels):
                st.error("Labels must use the values -1, 0, and +1.")
                st.stop()

            pairs["y"] = labels.astype(int)
        else:
            pairs["y"] = None

        st.session_state["input_pairs"] = pairs.reset_index(drop=True)
        st.session_state.pop("representation_results", None)
        st.session_state.pop("embedding_model_id", None)
        st.session_state.pop("calibration_result", None)
        st.success("Data loaded.")

elif "input_pairs" in st.session_state:
    st.success("Data is ready.")
