from __future__ import annotations

from datetime import datetime
from pathlib import Path
import math
import time

import joblib
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from data_utilities.data_config import include_only
from data_utilities.data_source_factory import create_device_data_source


medical_specialties = [
    "Anesthesiology", "Cardiovascular", "Clinical Chemistry", "Dental",
    "Ear, Nose, and Throat", "Gastroenterology and Urology",
    "General and Plastic Surgery", "General Hospital and Personal Use",
    "Hematology", "Immunology", "Microbiology", "Neurology",
    "Obstetrical and Gynecological", "Ophthalmic", "Orthopedic",
    "Pathology", "Physical Medicine", "Radiology", "Clinical Toxicology",
]

target_column_names = [
    "feasibility",
    "research_alignment",
    "global_health_potential",
    "alternative_effectiveness",
]

num_devices = 2206

MODEL_OUTPUT_DIRECTORY = Path("Surrogate_Model") / "saved_models"
PREDICTION_OUTPUT_DIRECTORY = Path("Surrogate_Model") / "saved_outputs"

MODEL_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
PREDICTION_OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

datasource_order = [
    "medical_specialty",
    "feasibility",
    "research_alignment",
    "global_health_potential",
    "alternative_effectiveness",
]


def get_data_source():
    return create_device_data_source()


def getdata(device_id: int):
    data_source = get_data_source()
    return data_source.get_datapoints_by_id(device_id)


def is_missing_value(value: object) -> bool:
    return pd.isna(value) or value == ""


def get_full_row(device_id: int) -> dict[str, object]:
    include_only(*datasource_order)
    row = getdata(device_id)

    if not row:
        raise ValueError(f"No data returned for id={device_id}.")

    if set(row.keys()) != set(datasource_order):
        missing_columns = [column for column in datasource_order if column not in row]
        extra_columns = [column for column in row if column not in datasource_order]
        raise ValueError(
            f"Unexpected columns for id={device_id}. "
            f"Missing={missing_columns}, Extra={extra_columns}"
        )

    if any(is_missing_value(row[column_name]) for column_name in datasource_order):
        raise ValueError(f"Missing value encountered for id={device_id}.")

    return {
        "device_id": device_id,
        "medical_specialty": str(row["medical_specialty"]).strip(),
        "feasibility": float(row["feasibility"]),
        "research_alignment": float(row["research_alignment"]),
        "global_health_potential": float(row["global_health_potential"]),
        "alternative_effectiveness": float(row["alternative_effectiveness"]),
    }


def get_valid_device_ids() -> list[int]:
    print("\n[START] Finding valid device IDs...")
    start_time = time.time()

    valid_device_ids: list[int] = []

    for device_id in range(1, num_devices + 1):
        if device_id % 100 == 0:
            print(f"  Checked up to id={device_id}")

        try:
            _ = get_full_row(device_id)
            valid_device_ids.append(device_id)
        except ValueError:
            print(f"  Skipping missing or invalid id={device_id}")

    elapsed_time = time.time() - start_time
    print(f"[DONE] Found {len(valid_device_ids)} valid IDs in {elapsed_time:.2f}s")
    return valid_device_ids


def collect_training_dataframe(valid_device_ids: list[int]) -> pd.DataFrame:
    print("\n[START] Collecting training dataframe...")
    start_time = time.time()

    rows: list[dict[str, object]] = []

    for index, device_id in enumerate(valid_device_ids):
        if index % 100 == 0:
            print(f"  Processed {index}/{len(valid_device_ids)} rows")

        rows.append(get_full_row(device_id))

    training_df = pd.DataFrame(rows)

    elapsed_time = time.time() - start_time
    print(f"[DONE] Training dataframe shape: {training_df.shape}")
    print(f"[DONE] Built training dataframe in {elapsed_time:.2f}s")

    return training_df


def build_specialty_design_matrix(
    specialty_series: pd.Series,
) -> tuple[pd.DataFrame, list[str]]:
    specialty_df = pd.DataFrame({"medical_specialty": specialty_series})
    encoded_df = pd.get_dummies(
        specialty_df,
        columns=["medical_specialty"],
        drop_first=False,
    )

    design_columns = [f"medical_specialty_{specialty}" for specialty in medical_specialties]
    encoded_df = encoded_df.reindex(columns=design_columns, fill_value=0)

    return encoded_df, design_columns


def train_specialty_model_family(
    training_df: pd.DataFrame,
) -> tuple[dict[str, RandomForestRegressor], list[str]]:
    print("\n[START] Training medical_specialty-only model family...")
    start_time = time.time()

    X, design_columns = build_specialty_design_matrix(training_df["medical_specialty"])
    models: dict[str, RandomForestRegressor] = {}

    for target_name in target_column_names:
        print(f"  Training medical_specialty-only model for {target_name}...")
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            random_state=42,
        )
        model.fit(X, training_df[target_name])
        models[target_name] = model

    elapsed_time = time.time() - start_time
    print(f"[DONE] Trained medical_specialty-only family in {elapsed_time:.2f}s")

    return models, design_columns


def make_specialty_prediction_series(
    model: RandomForestRegressor,
) -> pd.Series:
    specialty_df = pd.DataFrame({"medical_specialty": medical_specialties})
    encoded_df = pd.get_dummies(
        specialty_df,
        columns=["medical_specialty"],
        drop_first=False,
    )

    design_columns = [f"medical_specialty_{specialty}" for specialty in medical_specialties]
    encoded_df = encoded_df.reindex(columns=design_columns, fill_value=0)

    predictions = model.predict(encoded_df)
    return pd.Series(predictions, index=medical_specialties)


def build_specialty_prediction_outputs(
    specialty_models: dict[str, RandomForestRegressor],
) -> pd.DataFrame:
    print("\n[START] Generating specialty-only prediction outputs...")
    prediction_df = pd.DataFrame(index=medical_specialties)

    for target_name in target_column_names:
        prediction_df[target_name] = make_specialty_prediction_series(
            specialty_models[target_name],
        )

    print("[DONE] Specialty-only prediction outputs generated")
    return prediction_df


def save_model_artifacts(
    specialty_models: dict[str, RandomForestRegressor],
    specialty_design_columns: list[str],
    valid_device_ids: list[int],
    output_path: Path | None = None,
) -> Path:
    if output_path is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        output_path = MODEL_OUTPUT_DIRECTORY / f"specialty_only_surrogate_bundle_{timestamp}.joblib"

    artifact_bundle = {
        "specialty_models": specialty_models,
        "specialty_design_columns": specialty_design_columns,
        "medical_specialties": medical_specialties,
        "target_column_names": target_column_names,
        "valid_device_ids": valid_device_ids,
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "num_devices_configured": num_devices,
            "num_valid_device_ids": len(valid_device_ids),
            "sklearn_version": sklearn.__version__,
            "datasource_order": datasource_order,
            "model_structure": "medical_specialty_only",
        },
    }

    print(f"\n[START] Saving model artifact bundle to {output_path}")
    joblib.dump(artifact_bundle, output_path)
    print("[DONE] Model artifact bundle saved")

    return output_path


def save_prediction_outputs(
    specialty_prediction_df: pd.DataFrame,
) -> Path:
    print("\n[START] Saving prediction outputs...")
    output_path = PREDICTION_OUTPUT_DIRECTORY / "specialty_only_predictions.csv"
    specialty_prediction_df.to_csv(output_path, index_label="medical_specialty")
    print(f"[DONE] Saved specialty-only predictions to {output_path}")
    return output_path


def build_independent_column_colormap(
    specialty_prediction_df: pd.DataFrame,
) -> np.ndarray:
    values = specialty_prediction_df[target_column_names].to_numpy(dtype=float)
    rgba = np.zeros((values.shape[0], values.shape[1], 4), dtype=float)

    for column_index, target_name in enumerate(target_column_names):
        column_values = values[:, column_index]
        column_min = float(np.min(column_values))
        column_max = float(np.max(column_values))

        if np.isclose(column_min, column_max):
            normalized = np.full_like(column_values, 0.5, dtype=float)
        else:
            normalized = (column_values - column_min) / (column_max - column_min)

        cmap_name = "viridis_r" if target_name == "alternative_effectiveness" else "viridis"
        cmap = mpl.colormaps[cmap_name]
        rgba[:, column_index, :] = cmap(normalized)

    return rgba


def plot_specialty_heatmap(
    specialty_prediction_df: pd.DataFrame,
) -> None:
    print("\n[START] Rendering specialty heatmap...")

    values = specialty_prediction_df[target_column_names].to_numpy(dtype=float)
    rgba = build_independent_column_colormap(specialty_prediction_df)

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.imshow(rgba, aspect="auto")

    ax.set_title("Medical Specialty Predictions")
    ax.set_xticks(range(len(target_column_names)))
    ax.set_xticklabels(target_column_names, rotation=45, ha="right")

    ax.set_yticks(range(len(medical_specialties)))
    ax.set_yticklabels(medical_specialties)

    for column_index, target_name in enumerate(target_column_names):
        column_values = values[:, column_index]
        column_min = float(np.min(column_values))
        column_max = float(np.max(column_values))
        threshold = (column_min + column_max) / 2.0

        for row_index in range(values.shape[0]):
            value = values[row_index, column_index]
            text_color = "white" if value < threshold else "black"
            ax.text(
                column_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    for column_index, target_name in enumerate(target_column_names):
        column_values = values[:, column_index]
        cmap_name = "viridis_r" if target_name == "alternative_effectiveness" else "viridis"
        norm = mpl.colors.Normalize(
            vmin=float(np.min(column_values)),
            vmax=float(np.max(column_values)),
        )
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap_name)
        sm.set_array([])
        colorbar = fig.colorbar(
            sm,
            ax=ax,
            fraction=0.025,
            pad=0.02,
            location="right",
        )
        colorbar.set_label(f"{target_name} scale")

    fig.tight_layout()
    print("[DONE] Specialty heatmap ready")
    plt.show()


def summarize_metric_by_specialty(
    training_df: pd.DataFrame,
    metric_name: str,
) -> pd.DataFrame:
    summary_df = (
        training_df
        .groupby("medical_specialty", observed=False)[metric_name]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reindex(medical_specialties)
    )

    summary_df["count"] = summary_df["count"].fillna(0).astype(int)
    summary_df["std"] = summary_df["std"].fillna(0.0)
    summary_df["mean"] = summary_df["mean"].fillna(0.0)
    summary_df["min"] = summary_df["min"].fillna(0.0)
    summary_df["median"] = summary_df["median"].fillna(0.0)
    summary_df["max"] = summary_df["max"].fillna(0.0)

    return summary_df


def plot_metric_boxplots_by_specialty(
    training_df: pd.DataFrame,
    metric_name: str,
) -> None:
    print(f"\n[START] Rendering specialty box plots for {metric_name}...")

    num_specialties = len(medical_specialties)
    ncols = 4
    nrows = math.ceil(num_specialties / ncols)

    # Share Y axis across all subplots
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(18, 4 * nrows),
        sharey=True,
    )

    fig.suptitle(f"{metric_name} Distribution by Medical Specialty (Box Plots)", fontsize=16)

    axes = np.atleast_1d(axes).flatten()

    summary_df = summarize_metric_by_specialty(training_df, metric_name)

    # 🔑 Compute global y-limits
    all_values = training_df[metric_name].to_numpy(dtype=float)

    global_min = float(np.min(all_values))
    global_max = float(np.max(all_values))

    # Add small padding for visual clarity
    padding = 0.05 * (global_max - global_min if global_max > global_min else 1.0)
    y_min = global_min - padding
    y_max = global_max + padding

    for axis_index, specialty_name in enumerate(medical_specialties):
        ax = axes[axis_index]

        specialty_values = (
            training_df.loc[
                training_df["medical_specialty"] == specialty_name,
                metric_name,
            ]
            .to_numpy(dtype=float)
        )

        if len(specialty_values) > 0:
            ax.boxplot(
                specialty_values,
                vert=True,
                patch_artist=True,
                boxprops=dict(facecolor="lightblue"),
                medianprops=dict(color="black"),
            )
        else:
            ax.text(
                0.5, 0.5,
                "No Data",
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.transAxes,
            )

        ax.set_title(specialty_name, fontsize=10)
        ax.set_xticks([])

        # 🔑 Apply shared y-limits
        ax.set_ylim(y_min, y_max)

        # Only show y-axis labels on leftmost column
        if axis_index % ncols != 0:
            ax.set_yticklabels([])

        stats_row = summary_df.loc[specialty_name]

        if stats_row["count"] == 0:
            annotation_text = "n=0\nno data"
        else:
            annotation_text = (
                f"n={stats_row['count']}\n"
                f"mean={stats_row['mean']:.2f}\n"
                f"std={stats_row['std']:.2f}\n"
                f"med={stats_row['median']:.2f}\n"
                f"min={stats_row['min']:.2f}\n"
                f"max={stats_row['max']:.2f}"
            )

        ax.text(
            0.98,
            0.98,
            annotation_text,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox=dict(boxstyle="round", alpha=0.8),
        )

    # Turn off unused axes
    for axis_index in range(num_specialties, len(axes)):
        axes[axis_index].axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    print(f"[DONE] Box plot figure ready for {metric_name}")
    plt.show()


def main() -> None:
    print("\n[START] Running specialty-only surrogate workflow...")

    valid_device_ids = get_valid_device_ids()
    training_df = collect_training_dataframe(valid_device_ids)

    specialty_models, specialty_design_columns = train_specialty_model_family(
        training_df=training_df,
    )

    specialty_prediction_df = build_specialty_prediction_outputs(
        specialty_models=specialty_models,
    )

    save_path = save_model_artifacts(
        specialty_models=specialty_models,
        specialty_design_columns=specialty_design_columns,
        valid_device_ids=valid_device_ids,
    )
    print(f"[INFO] Saved artifact bundle at: {save_path}")

    save_prediction_outputs(
        specialty_prediction_df=specialty_prediction_df,
    )

    plot_specialty_heatmap(
        specialty_prediction_df=specialty_prediction_df,
    )

    for metric_name in target_column_names:
        plot_metric_boxplots_by_specialty(
            training_df=training_df,
            metric_name=metric_name,
        )


if __name__ == "__main__":
    main()