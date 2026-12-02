import pandas as pd
import streamlit as st

from src.complex_representation import build_polar_figure
from src.evaluation import run_calibration

import plotly.graph_objects as go


st.title("PSO calibration")

results = st.session_state.get("representation_results")
if results is None:
    st.warning("Compute the complex-valued representation first.")
    st.stop()

if results["y"].isna().any():
    st.warning("A label column with values -1, 0, and +1 is required for calibration.")
    st.stop()

with st.form("pso_parameters"):
    st.subheader("PSO parameters")

    col1, col2 = st.columns(2)

    with col1:
        n_particles = st.number_input(
            "Number of particles",
            min_value=1,
            value=30,
            step=1,
        )
        n_iter = st.number_input(
            "Number of iterations",
            min_value=1,
            value=200,
            step=1,
        )
        random_state = st.number_input(
            "Random seed",
            min_value=0,
            value=123,
            step=1,
        )
        test_size = st.number_input(
            "Test set proportion",
            min_value=0.05,
            max_value=0.95,
            value=0.20,
            step=0.05,
            format="%.2f",
        )

    with col2:
        inertia = st.number_input(
            "Inertia weight (w)",
            min_value=0.0,
            value=0.9,
            step=0.1,
            format="%.2f",
        )
        cognitive_coefficient = st.number_input(
            "Cognitive coefficient (c1)",
            min_value=0.0,
            value=2.0,
            step=0.1,
            format="%.2f",
        )
        social_coefficient = st.number_input(
            "Social coefficient (c2)",
            min_value=0.0,
            value=2.0,
            step=0.1,
            format="%.2f",
        )
        initial_velocity = st.number_input(
            "Initial velocity",
            value=0.0,
            step=0.1,
            format="%.2f",
        )

    st.subheader("Initial particle position")

    col1, col2 = st.columns(2)
    with col1:
        st.caption("θ_s initial range")
        theta_s_init_min = st.number_input(
            "θ_s initial minimum",
            min_value=0.0,
            max_value=180.0,
            value=0.0,
            step=1.0,
        )
        theta_s_init_max = st.number_input(
            "θ_s initial maximum",
            min_value=0.0,
            max_value=180.0,
            value=70.0,
            step=1.0,
        )

    with col2:
        st.caption("θ_c initial range")
        theta_c_init_min = st.number_input(
            "θ_c initial minimum",
            min_value=0.0,
            max_value=180.0,
            value=60.0,
            step=1.0,
        )
        theta_c_init_max = st.number_input(
            "θ_c initial maximum",
            min_value=0.0,
            max_value=180.0,
            value=100.0,
            step=1.0,
        )

    st.subheader("Particle position boundaries")

    col1, col2 = st.columns(2)
    with col1:
        st.caption("θ_s clipping range")
        theta_s_clip_min = st.number_input(
            "θ_s clipping minimum",
            min_value=0.0,
            max_value=180.0,
            value=0.0,
            step=1.0,
        )
        theta_s_clip_max = st.number_input(
            "θ_s clipping maximum",
            min_value=0.0,
            max_value=180.0,
            value=90.0,
            step=1.0,
        )

    with col2:
        st.caption("θ_c clipping range")
        theta_c_clip_min = st.number_input(
            "θ_c clipping minimum",
            min_value=0.0,
            max_value=180.0,
            value=50.0,
            step=1.0,
        )
        theta_c_clip_max = st.number_input(
            "θ_c clipping maximum",
            min_value=0.0,
            max_value=180.0,
            value=180.0,
            step=1.0,
        )

    run_clicked = st.form_submit_button("Run PSO calibration", type="primary")

if run_clicked:
    if theta_s_init_min >= theta_s_init_max:
        st.error("θ_s initial minimum must be lower than its maximum.")
        st.stop()
    if theta_c_init_min >= theta_c_init_max:
        st.error("θ_c initial minimum must be lower than its maximum.")
        st.stop()
    if theta_s_clip_min >= theta_s_clip_max:
        st.error("θ_s clipping minimum must be lower than its maximum.")
        st.stop()
    if theta_c_clip_min >= theta_c_clip_max:
        st.error("θ_c clipping minimum must be lower than its maximum.")
        st.stop()
    if theta_s_clip_max >= theta_c_clip_max and theta_s_clip_min >= theta_c_clip_min:
        st.warning("The selected clipping ranges may produce invalid θ_s ≥ θ_c positions.")

    try:
        with st.spinner("Running PSO calibration and held-out evaluation..."):
            st.session_state["calibration_result"] = run_calibration(
                results.to_dict(orient="records"),
                test_size=float(test_size),
                random_state=int(random_state),
                n_particles=int(n_particles),
                n_iter=int(n_iter),
                theta_s_init_min=float(theta_s_init_min),
                theta_s_init_max=float(theta_s_init_max),
                theta_c_init_min=float(theta_c_init_min),
                theta_c_init_max=float(theta_c_init_max),
                inertia=float(inertia),
                cognitive_coefficient=float(cognitive_coefficient),
                social_coefficient=float(social_coefficient),
                theta_s_clip_min=float(theta_s_clip_min),
                theta_s_clip_max=float(theta_s_clip_max),
                theta_c_clip_min=float(theta_c_clip_min),
                theta_c_clip_max=float(theta_c_clip_max),
                initial_velocity=float(initial_velocity),
            )
    except Exception as exc:
        st.error(f"Calibration could not be completed: {exc}")
        st.stop()

calibration = st.session_state.get("calibration_result")
if calibration is not None:
    st.subheader("Calibration result")
    st.markdown(
        f"$\\theta_s = {calibration['theta_s']:.2f}^\\circ$"
    )
    st.markdown(
        f"$\\theta_c = {calibration['theta_c']:.2f}^\\circ$"
    )
    col_train, col_test = st.columns(2, gap="large")

    with col_train:
        st.markdown("##### Calibration set")
        st.dataframe(
            pd.DataFrame(calibration["train_metrics"]["per_class"]),
            hide_index=True,
            use_container_width=True,
        )
        st.write(
            f'*Macro-F1: {calibration["train_metrics"]["macro_f1"]:.5f}  ;  '
            f'Accuracy: {calibration["train_metrics"]["accuracy"]:.5f}*'
        )

    with col_test:
        st.markdown("##### Held-out test set")
        st.dataframe(
            pd.DataFrame(calibration["test_metrics"]["per_class"]),
            hide_index=True,
            use_container_width=True,
        )
        st.write(
            f'*Macro-F1: {calibration["test_metrics"]["macro_f1"]:.5f}  ;  '
            f'Accuracy: {calibration["test_metrics"]["accuracy"]:.5f}*'
        )

    st.divider()
    col_f1, col_polar = st.columns([1, 1], gap="large")
    

    # Left column: F1 per iteration
    with col_f1:
        history = calibration["history"]
        iterations = list(range(len(history["f1"])))

        f1_figure = go.Figure()

        f1_figure.add_trace(
            go.Scatter(
                x=iterations,
                y=history["f1"],
                mode="lines",
                name="Calibration Macro-F1",
            )
        )

        f1_figure.add_trace(
            go.Scatter(
                x=iterations,
                y=history["heldout_f1"],
                mode="lines",
                name="Held-out Macro-F1",
            )
        )

        f1_figure.update_layout(
            template="plotly",
            paper_bgcolor="white",
            plot_bgcolor="#E5ECF6",
            font=dict(color="#2a3f5f"),
            xaxis=dict(
                title="Iteration",
                gridcolor="white",
                zerolinecolor="white",
            ),
            yaxis=dict(
                title="Macro-F1",
                range=[0, 1],
                gridcolor="white",
                zerolinecolor="white",
            ),
            hovermode="x unified",
            title=dict(
                text="Macro-F1 across iterations",
            ),
        )

        st.plotly_chart(
            f1_figure,
            use_container_width=True,
            theme=None,
        )

    # Right column: Polar chart
    with col_polar:
        figure = build_polar_figure(
            results,
            theta_s=calibration["theta_s"],
            theta_c=calibration["theta_c"],
        )

        figure.update_layout(
            title=dict(
                text="Polar representation",
            )
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
            theme=None,
        )