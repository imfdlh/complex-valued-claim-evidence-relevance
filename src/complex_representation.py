import cmath
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.embedding import get_embeddings


COLOR_MAP = {
    "Supports": "#016FB9",
    "NEI": "#9999A1",
    "Refutes": "#EC4E20",
}
LABEL_MAP = {
    1: "Supports",
    0: "NEI",
    -1: "Refutes",
}


def compute_features(
    pairs: pd.DataFrame,
    model_name: str,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Compute the same cosine, polar, and complex-valued fields as the research code."""
    required_columns = {"claim", "text", "y"}
    missing = required_columns.difference(pairs.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    claims = pairs["claim"].astype(str).tolist()
    evidence_texts = pairs["text"].astype(str).tolist()

    all_embeddings = get_embeddings(
        claims + evidence_texts,
        model_name=model_name,
        batch_size=batch_size,
    )
    count = len(claims)
    claim_embeddings = all_embeddings[:count]
    evidence_embeddings = all_embeddings[count:]

    cosine_values = np.einsum(
        "ij,ij->i",
        claim_embeddings,
        evidence_embeddings,
    )
    cosine_values = np.clip(cosine_values, -1.0, 1.0)

    results = []
    for index, cosine_similarity in enumerate(cosine_values):
        cosine_similarity = float(cosine_similarity)

        theta_rad = np.arccos(cosine_similarity)
        theta_deg = float(np.degrees(theta_rad))

        radius = abs(cosine_similarity)
        z_value = radius * np.exp(1j * theta_rad)
        e_i_theta = np.exp(1j * theta_rad)

        k = theta_rad / np.pi
        polar_form = f"{radius:.4f} e^(i {k:.4f}π)"

        polar_radius, polar_angle = cmath.polar(z_value)
        label_value = pairs.iloc[index]["y"]
        if pd.isna(label_value):
            label_value = None
        else:
            label_value = int(label_value)

        results.append(
            {
                "claim": claims[index],
                "text": evidence_texts[index],
                "y": label_value,
                "cosine": cosine_similarity,
                "r": radius,
                "theta_deg": theta_deg,
                "r, theta": (
                    polar_radius,
                    math.degrees(polar_angle),
                ),
                "e^(u*theta)": e_i_theta,
                "polar": polar_form,
                "Re": float(z_value.real),
                "Im": float(z_value.imag),
                "Z": complex(z_value),
            }
        )

    return pd.DataFrame(results)


def build_polar_figure(
    results: pd.DataFrame,
    theta_s: float | None = None,
    theta_c: float | None = None,
) -> go.Figure:
    """Build the single-pair polar visualization used in the research notebook."""
    figure = go.Figure()
    has_labels = results["y"].notna().all()

    if has_labels:
        plot_df = results.copy()
        plot_df["label"] = plot_df["y"].astype(int).map(LABEL_MAP)

        for label, color in COLOR_MAP.items():
            subset = plot_df.loc[plot_df["label"] == label]

            radial_values = []
            angular_values = []
            for _, row in subset.iterrows():
                radial_values.extend([0, row["r"], None])
                angular_values.extend([row["theta_deg"], row["theta_deg"], None])

            figure.add_trace(
                go.Scatterpolar(
                    r=radial_values,
                    theta=angular_values,
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1),
                    opacity=0.4,
                    hoverinfo="skip",
                )
            )

        marker_colors = [COLOR_MAP[label] for label in plot_df["label"]]
    else:
        plot_df = results.copy()
        marker_colors = ["#016FB9"] * len(plot_df)

    custom_data = plot_df[["claim", "text", "cosine"]].to_numpy()
    figure.add_trace(
        go.Scatterpolar(
            r=plot_df["r"].tolist(),
            theta=plot_df["theta_deg"].tolist(),
            mode="markers",
            marker=dict(
                color=marker_colors,
                size=4,
            ),
            customdata=custom_data,
            hovertemplate=(
                "<b>Claim</b>: %{customdata[0]}<br>"
                "<b>Text</b>: %{customdata[1]}<br>"
                "Cosine: %{customdata[2]:.5f}<br>"
                "r: %{r:.5f}<br>"
                "θ: %{theta:.2f}°"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )

    for theta_value, color, name in (
        (theta_s, "#016FB9", "θ_s*"),
        (theta_c, "#EC4E20", "θ_c*"),
    ):
        if theta_value is not None:
            figure.add_trace(
                go.Scatterpolar(
                    r=[0, 1.05],
                    theta=[theta_value, theta_value],
                    mode="lines",
                    line=dict(color=color, width=2, dash="dash"),
                    name=f"{name}={theta_value:.1f}°",
                )
            )

    figure.update_layout(
        template="plotly",
        paper_bgcolor="white",
        font=dict(color="#2a3f5f"),
        polar=dict(
            bgcolor="#E5ECF6",
            sector=[0, 180],
            angularaxis=dict(
                gridcolor="white",
                linecolor="white",
                tickfont=dict(color="#2a3f5f"),
            ),
            radialaxis=dict(
                range=[0, 1],
                gridcolor="white",
                linecolor="white",
                tickfont=dict(color="#2a3f5f"),
            ),
        ),
    )
    return figure
