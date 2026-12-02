# Complex-Valued Claim–Evidence Relevance

A Streamlit playground for exploring semantic relevance between claim–evidence pairs using a complex-valued representation, and calibrating decision boundaries with Particle Swarm Optimization (PSO).

**Research paper:** [Complex-Valued Representation of Relevance and Semantic Relations for Claim-Evidence Pairs with PSO Boundary Calibration](https://comengapp.unsri.ac.id/index.php/comengapp/article/view/1421) — *Computer Engineering and Applications Journal (ComEngApp)*.

## Features

The app has four pages:

| Page | What it does |
|---|---|
| **Input data** | Upload CSV/Parquet files and map the claim, evidence, and optional label columns. |
| **Representation** | Generate normalized embeddings with a Sentence Transformers-compatible Hugging Face model, calculate cosine similarity and complex-valued features, and view the dataset-level polar plot. |
| **Pair Explorer** | Select one claim–evidence pair and inspect its cosine similarity, complex value, components, and cosine, complex-plane, and polar visualizations. |
| **Calibration** | Optimize the angular boundaries (`θ_s`, `θ_c`) with PSO; review calibration and held-out metrics, F1 across iterations, and the polar plot with the learned boundaries. |

## Method

For claim `c` and evidence `e`, let **c** and **e** denote their normalized embedding vectors. The app calculates cosine similarity, angle, radius, and complex value as follows:

```math
s(c,e) = \frac{\mathbf{c}\cdot\mathbf{e}}
{\|\mathbf{c}\|\,\|\mathbf{e}\|},
\qquad
\theta = \arccos(s(c,e)),
\qquad
r = |s(c,e)|
```

The complex-valued representation is:

```math
Z(c,e) = r e^{i\theta}
= \mathrm{Re}(Z) + i\mathrm{Im}(Z)
```

The angular decision rule is:

```math
\hat{y} =
\begin{cases}
+1 & \theta \leq \theta_s \quad (\text{Supports})\\
-1 & \theta \geq \theta_c \quad (\text{Refutes})\\
0 & \text{otherwise} \quad (\text{NEI})
\end{cases}
```

PSO searches for $\theta_s$ and $\theta_c$ by maximizing Macro-F1 on the calibration split. The held-out test split is used for evaluation, not to guide the optimization.

## Input data

Upload a `.csv`, `.parquet`, or `.pq` file. In **Input data**, map the source columns to:

- **Claim:** claim or hypothesis text.
- **Evidence:** evidence, premise, or supporting text.
- **Label (optional):** numeric relation label.

Source column names can be different; they are mapped internally to `claim`, `text`, and `y`. Labels use this convention:

| Value | Relation |
|---:|---|
| `+1` | Supports |
| `0` | Not Enough Information (NEI) |
| `-1` | Refutes |

A label column is optional for Representation and Pair Explorer. Calibration requires all three labels (`-1`, `0`, `+1`) and at least two examples per class.

## Run locally

Python 3.11 is used by the Docker image.

```bash
git clone https://github.com/imfdlh/complex-valued-claim-evidence-relevance.git
cd complex-valued-claim-evidence-relevance

python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually [http://localhost:8501](http://localhost:8501)). The selected Hugging Face model is downloaded on first use, so an internet connection may be required.

## PSO defaults

The Calibration page exposes these settings, pre-filled with the research defaults:

| Setting | Default |
|---|---:|
| Particles / iterations / random seed | `30 / 200 / 123` |
| Held-out test proportion | `0.20` |
| Inertia (`w`) / cognitive (`c1`) / social (`c2`) | `0.9 / 2.0 / 2.0` |
| Initial velocity | `0.0` |
| Initial range for `θ_s` / `θ_c` | `[0, 70]` / `[60, 100]` |
| Clipping range for `θ_s` / `θ_c` | `[0, 90]` / `[50, 180]` |

## Docker

```bash
docker build -t complex-valued-claim-evidence-relevance .
docker run --rm -p 8501:8501 complex-valued-claim-evidence-relevance
```

Then open [http://localhost:8501](http://localhost:8501).

## Project structure

```text
├── app.py
├── app_pages/
│   ├── input_data.py
│   ├── representation.py
│   ├── pair_explorer.py
│   └── calibration.py
├── src/
│   ├── embedding.py
│   ├── complex_representation.py
│   ├── pso_calibration.py
│   └── evaluation.py
├── notebooks/
├── assets/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Streamlit App

Access the app here:
[https://complex-valued-claim-evidence-relevance.streamlit.app/](Streamlit App)