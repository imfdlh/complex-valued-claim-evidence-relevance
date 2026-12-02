
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score


def predict_score(result: dict, theta_s: float, theta_c: float) -> int:
    theta = result["theta_deg"]
    if theta <= theta_s:
        return 1
    if theta >= theta_c:
        return -1
    return 0


def objective(
    params: np.ndarray,
    results: list[dict],
    return_detail: bool = False,
):
    theta_s, theta_c = params

    if theta_s >= theta_c or theta_s < 0 or theta_c > 180:
        if return_detail:
            return 1e9, None
        return 1e9

    y_true = [int(result["y"]) for result in results]
    y_pred = [
        predict_score(result, float(theta_s), float(theta_c))
        for result in results
    ]

    mapping = {-1: 0, 0: 1, 1: 2}
    y_true_mapped = [mapping[label] for label in y_true]
    y_pred_mapped = [mapping[label] for label in y_pred]

    macro_f1 = f1_score(
        y_true_mapped,
        y_pred_mapped,
        average="macro",
        zero_division=0,
    )

    if return_detail:
        return -macro_f1, {
            "f1_per_class": f1_score(
                y_true_mapped,
                y_pred_mapped,
                average=None,
                labels=[0, 1, 2],
                zero_division=0,
            ),
            "precision": precision_score(
                y_true_mapped,
                y_pred_mapped,
                average=None,
                labels=[0, 1, 2],
                zero_division=0,
            ),
            "recall": recall_score(
                y_true_mapped,
                y_pred_mapped,
                average=None,
                labels=[0, 1, 2],
                zero_division=0,
            ),
            "accuracy": accuracy_score(y_true_mapped, y_pred_mapped),
        }

    return -macro_f1


def pso_optimize(
    results: list[dict],
    n_particles: int = 30,
    n_iter: int = 200,
    seed: int = 123,
    theta_s_init_min: float = 0,
    theta_s_init_max: float = 70,
    theta_c_init_min: float = 60,
    theta_c_init_max: float = 100,
    inertia: float = 0.9,
    cognitive_coefficient: float = 2.0,
    social_coefficient: float = 2.0,
    theta_s_clip_min: float = 0,
    theta_s_clip_max: float = 90,
    theta_c_clip_min: float = 50,
    theta_c_clip_max: float = 180,
    initial_velocity: float = 0.0,
    heldout_results: list[dict] | None = None,
):
    np.random.seed(seed)

    positions = np.column_stack(
        [
            np.random.uniform(theta_s_init_min, theta_s_init_max, n_particles),
            np.random.uniform(theta_c_init_min, theta_c_init_max, n_particles),
        ]
    )
    velocities = np.full_like(positions, initial_velocity)

    personal_best = positions.copy()
    personal_best_values = np.array(
        [objective(position, results) for position in positions]
    )

    global_best = personal_best[np.argmin(personal_best_values)].copy()
    global_best_value = personal_best_values.min()

    history = {
        "gbest": [global_best.tolist()],
        "f1": [-global_best_value],
        "heldout_f1": (
            [-objective(global_best, heldout_results)]
            if heldout_results is not None
            else []
        ),
        "particles": [positions.tolist()],
    }

    for _ in range(n_iter):
        for index in range(n_particles):
            random_1, random_2 = np.random.rand(), np.random.rand()

            velocities[index] = (
                inertia * velocities[index]
                + cognitive_coefficient
                * random_1
                * (personal_best[index] - positions[index])
                + social_coefficient
                * random_2
                * (global_best - positions[index])
            )

            positions[index] += velocities[index]
            positions[index, 0] = np.clip(
                positions[index, 0],
                theta_s_clip_min,
                theta_s_clip_max,
            )
            positions[index, 1] = np.clip(
                positions[index, 1],
                theta_c_clip_min,
                theta_c_clip_max,
            )

            value = objective(positions[index], results)

            if value < personal_best_values[index]:
                personal_best[index] = positions[index].copy()
                personal_best_values[index] = value

        best_index = np.argmin(personal_best_values)

        if personal_best_values[best_index] < global_best_value:
            global_best = personal_best[best_index].copy()
            global_best_value = personal_best_values[best_index]

        history["gbest"].append(global_best.tolist())
        history["f1"].append(-global_best_value)
        history["particles"].append(positions.tolist())

        if heldout_results is not None:
            history["heldout_f1"].append(
                -objective(global_best, heldout_results)
            )

    return global_best, -global_best_value, history
