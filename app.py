import streamlit as st

st.set_page_config(
    page_title="Complex-Valued Claim–Evidence Relevance Playground",
    layout="wide",
)

input_page = st.Page(
    "app_pages/input_data.py",
    title="Input data",
    default=True,
)

representation_page = st.Page(
    "app_pages/representation.py",
    title="Representation",
)

calibration_page = st.Page(
    "app_pages/calibration.py",
    title="Calibration",
)

pair_explorer_page = st.Page(
    "app_pages/pair_explorer.py",
    title="Pair Explorer",
)

pages = [
    input_page,
    representation_page,
    calibration_page,
    pair_explorer_page
]

pg = st.navigation(pages, position="hidden")

st.markdown(
    """
    <style>
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div {
        min-height: calc(100vh - 2rem);
        display: flex;
        flex-direction: column;
    }

    .st-key-sidebar_footer {
        margin-top: auto;
        padding-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Complex-Valued")
    st.caption("Claim–Evidence Relevance Playground")

    st.divider()

    st.page_link(
        input_page,
        label="Input data",
        icon=":material/upload_file:"
    )
    st.page_link(
        representation_page,
        label="Representation",
        icon=":material/science:",
    )
    st.page_link(
        calibration_page,
        label="Calibration",
        icon=":material/tune:",
    )
    st.page_link(
        pair_explorer_page,
        label="Pair Explorer",
        icon=":material/search:",
    )

    with st.container(key="sidebar_footer"):
        st.divider()
        
        st.link_button(
            "Streamlit App",
            "https://complex-valued-claim-evidence-relevance.streamlit.app/",
            use_container_width=True,
        )

        st.link_button(
            "Article",
            "https://comengapp.unsri.ac.id/index.php/comengapp/article/view/1421",
            use_container_width=True,
        )

        st.link_button(
            "Fadilah @ GitHub",
            "https://github.com/imfdlh",
            use_container_width=True,
        )

pg.run()