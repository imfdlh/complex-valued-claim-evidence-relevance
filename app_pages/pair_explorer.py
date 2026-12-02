import numpy as np
import plotly.graph_objects as go
import streamlit as st


LABEL_NAMES = {
    -1: "Refutes (-1)",
    0: "NEI (0)",
    1: "Supports (+1)",
}


def short_text(value: object, limit: int = 42) -> str:
    text = " ".join(str(value).split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def build_complex_plane_figure(real: float, imag: float) -> go.Figure:
    """Plot Z on the Argand plane, including its real and imaginary projections."""
    angles = np.linspace(0, np.pi, 181)
    circle_x = np.cos(angles)
    circle_y = np.sin(angles)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=circle_x,
            y=circle_y,
            mode="lines",
            name="Unit semicircle",
            line=dict(color="#A0A0A0", dash="dot", width=1),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, real],
            y=[0, imag],
            mode="lines+markers",
            name="Z",
            line=dict(color="#016FB9", width=3),
            marker=dict(size=[0, 11]),
            hovertemplate="Re(Z)=%{x:.4f}<br>Im(Z)=%{y:.4f}<extra>Z</extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[real, real],
            y=[0, imag],
            mode="lines",
            name="Imaginary component",
            line=dict(color="#EC4E20", dash="dash", width=2),
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[0, real],
            y=[0, 0],
            mode="lines",
            name="Real component",
            line=dict(color="#16A085", dash="dash", width=2),
            hoverinfo="skip",
        )
    )
    figure.add_annotation(
        x=real,
        y=imag,
        text=f"Z = {real:.3f} {imag:+.3f}i",
        showarrow=True,
        arrowhead=2,
        ax=38 if real <= 0 else -38,
        ay=-32,
    )
    figure.update_layout(
        template="plotly",
        paper_bgcolor="white",
        plot_bgcolor="#E5ECF6",
        font=dict(color="#2a3f5f"),
        xaxis=dict(
            title="Real axis",
            range=[-1.12, 1.12],
            zeroline=True,
            zerolinecolor="white",
            gridcolor="white",
            linecolor="white",
        ),
        yaxis=dict(
            title=dict(text="Imaginary axis", standoff=24),
            range=[-0.12, 1.12],
            zeroline=True,
            zerolinecolor="white",
            gridcolor="white",
            linecolor="white",
            scaleanchor="x",
            scaleratio=1,
            automargin=True,
        ),
        margin=dict(l=75, r=30, t=35, b=35),
        legend=dict(orientation="h", y=-0.2),
    )
    return figure


def build_cosine_figure(cosine: float) -> go.Figure:
    """Show cosine similarity on its complete [-1, 1] range."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[-1, 1],
            y=[0, 0],
            mode="lines",
            line=dict(color="#A0A0A0", width=4),
            name="Cosine range",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[cosine],
            y=[0],
            mode="markers",
            marker=dict(color="#016FB9", size=13),
            name=f"cosine = {cosine:.4f}",
            hovertemplate="cosine = %{x:.4f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_dash="dash", line_color="#777777")
    figure.update_layout(
        template="plotly",
        paper_bgcolor="white",
        plot_bgcolor="#E5ECF6",
        font=dict(color="#2a3f5f"),
        xaxis=dict(
            title="Cosine similarity",
            range=[-1.08, 1.08],
            tickvals=[-1, -0.5, 0, 0.5, 1],
            gridcolor="white",
            linecolor="white",
            zerolinecolor="white",
        ),
        yaxis=dict(
            visible=False,
            range=[-0.3, 0.3],
        ),
        height=145,
        margin=dict(l=25, r=25, t=10, b=35),
        showlegend=False,
    )
    return figure


def build_single_polar_figure(radius: float, theta_deg: float) -> go.Figure:
    """Show the selected complex value in polar coordinates."""
    figure = go.Figure()
    figure.add_trace(
        go.Scatterpolar(
            r=[0, radius],
            theta=[theta_deg, theta_deg],
            mode="lines+markers",
            name="Z = (r, θ)",
            line=dict(color="#016FB9", width=3),
            marker=dict(size=[0, 10]),
            hovertemplate="r=%{r:.4f}<br>θ=%{theta:.2f}°<extra></extra>",
        )
    )
    if theta_deg > 0:
        arc_angles = np.linspace(0, theta_deg, 60)
        figure.add_trace(
            go.Scatterpolar(
                r=[0.16] * len(arc_angles),
                theta=arc_angles,
                mode="lines",
                name=f"θ = {theta_deg:.2f}°",
                line=dict(color="#EC4E20", width=2),
                hoverinfo="skip",
            )
        )
    figure.update_layout(
        template="plotly",
        paper_bgcolor="white",
        font=dict(color="#2a3f5f"),
        polar=dict(
            bgcolor="#E5ECF6",
            sector=[0, 180],
            radialaxis=dict(
                range=[0, 1],
                title="r",
                gridcolor="white",
                linecolor="white",
            ),
            angularaxis=dict(
                direction="counterclockwise",
                rotation=0,
                gridcolor="white",
                linecolor="white",
            ),
        ),
        margin=dict(l=35, r=35, t=35, b=35),
        legend=dict(orientation="h", y=-0.12),
    )
    return figure


st.title("Claim–evidence pair explorer")
st.caption("Inspect the complex-valued representation of one selected claim–evidence pair.")

results = st.session_state.get("representation_results")
if results is None or results.empty:
    st.warning("Compute the complex-valued representation first.")
    st.stop()

pair_indices = list(range(len(results)))
selected_index = st.selectbox(
    "Select a claim–evidence pair",
    options=pair_indices,
    format_func=lambda index: (
        f"Pair {index + 1} — {short_text(results.iloc[index]['claim'])}"
        f" → {short_text(results.iloc[index]['text'])}"
    ),
)
selected = results.iloc[int(selected_index)]

st.caption(f"Pair {int(selected_index) + 1} of {len(results)}")
claim_col, evidence_col = st.columns(2)
with claim_col:
    st.markdown("**Claim**")
    st.write(str(selected["claim"]))
with evidence_col:
    st.markdown("**Evidence**")
    st.write(str(selected["text"]))

label = selected.get("y")
if label is not None and np.isfinite(label):
    st.caption(f"Dataset label: {LABEL_NAMES.get(int(label), str(label))}")

cosine = float(selected["cosine"])
radius = float(selected["r"])
theta_deg = float(selected["theta_deg"])
real = float(selected["Re"])
imag = float(selected["Im"])
exp_value = complex(selected["e^(u*theta)"])

st.divider()
st.subheader("Complex-valued mapping")
st.latex(
    r"s(c,e)=\operatorname{sim}(\mathbf{c},\mathbf{e})=\cos\theta,\quad "
    r"r=|s(c,e)|,\quad \theta=\arccos(s(c,e))"
)
st.latex(
    r"Z(c,e)=r e^{i\theta}=r(\cos\theta+i\sin\theta)="
    r"\operatorname{Re}(Z)+i\operatorname{Im}(Z)"
)
st.divider()

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Cosine similarity", f"{cosine:.4f}")
metric2.metric("Radius (r)", f"{radius:.4f}")
metric3.metric("Angle (θ)", f"{theta_deg:.2f}°")
st.plotly_chart(
    build_cosine_figure(cosine),
    use_container_width=True,
    theme=None,
)

st.markdown("**Computed complex value**")
value_col, polar_col = st.columns(2)
with value_col:
    st.code(f"Z = {real:.4f} {imag:+.4f}i")
    st.caption(f"Re(Z) = {real:.4f}  |  Im(Z) = {imag:.4f}")
with polar_col:
    st.code(str(selected["polar"]))
    st.caption(f"e^(iθ) = {exp_value.real:.4f} {exp_value.imag:+.4f}i")

st.divider()
st.subheader("Visualising the claim–evidence relationship")
complex_col, polar_col = st.columns(2)
with complex_col:
    st.markdown("**Complex plane**")
    st.plotly_chart(
        build_complex_plane_figure(real, imag),
        use_container_width=True,
        theme=None,
    )
with polar_col:
    st.markdown("**Polar coordinates**")
    st.plotly_chart(
        build_single_polar_figure(radius, theta_deg),
        use_container_width=True,
        theme=None,
    )

st.caption(
    "Cosine similarity is the scalar similarity between the claim and evidence embeddings. "
    "It determines θ through arccos; the complex value Z then expresses the pair using "
    "its magnitude r and angle θ."
)
