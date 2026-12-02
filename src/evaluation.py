from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.pso_calibration import predict_score, pso_optimize


CLASS_ORDER = [-1, 0, 1]
CLASS_NAMES = {
    -1: "Refutes (-1)",
    0: "NEI (0)",
    1: "Supports (+1)",
}


def evaluate_results(results: list[dict], theta_s: float, theta_c: float) -> dict:
    y_true = np.asarray([int(result["y"]) for result in results], dtype=int)
    y_pred = np.asarray(
        [predict_score(result, theta_s, theta_c) for result in results],
        dtype=int,
    )

    precision = precision_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0,
    )
    recall = recall_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0,
    )
    f1 = f1_score(
        y_true,
        y_pred,
        labels=CLASS_ORDER,
        average=None,
        zero_division=0,
    )

    return {
        "per_class": [
            {
                "Class": CLASS_NAMES[label],
                "Precision": float(precision[index]),
                "Recall": float(recall[index]),
                "F1": float(f1[index]),
            }
            for index, label in enumerate(CLASS_ORDER)
        ],
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=CLASS_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def run_calibration(
    results: list[dict],
    test_size: float = 0.2,
    random_state: int = 123,
    n_particles: int = 30,
    n_iter: int = 200,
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
) -> dict:
    if not results:
        raise ValueError("There are no representation results to calibrate.")

    if any(result.get("y") is None for result in results):
        raise ValueError("Every pair must have a label for PSO calibration.")

    labels = [int(result["y"]) for result in results]
    observed_labels = set(labels)
    if observed_labels != {-1, 0, 1}:
        raise ValueError("The y column must contain all three labels: -1, 0, and +1.")

    label_counts = Counter(labels)
    if min(label_counts.values()) < 2:
        raise ValueError("At least two pairs per label are required for the train/test split.")

    calibration_results, test_results = train_test_split(
        results,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    best_params, _, history = pso_optimize(
        calibration_results,
        n_particles=n_particles,
        n_iter=n_iter,
        seed=random_state,
        theta_s_init_min=theta_s_init_min,
        theta_s_init_max=theta_s_init_max,
        theta_c_init_min=theta_c_init_min,
        theta_c_init_max=theta_c_init_max,
        inertia=inertia,
        cognitive_coefficient=cognitive_coefficient,
        social_coefficient=social_coefficient,
        theta_s_clip_min=theta_s_clip_min,
        theta_s_clip_max=theta_s_clip_max,
        theta_c_clip_min=theta_c_clip_min,
        theta_c_clip_max=theta_c_clip_max,
        initial_velocity=initial_velocity,
        heldout_results=test_results,
    )
    theta_s, theta_c = float(best_params[0]), float(best_params[1])

    return {
        "theta_s": theta_s,
        "theta_c": theta_c,
        "train_metrics": evaluate_results(calibration_results, theta_s, theta_c),
        "test_metrics": evaluate_results(test_results, theta_s, theta_c),
        "history": history,
    }
