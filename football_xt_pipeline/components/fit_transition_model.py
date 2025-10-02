# components/fit_transition_model.py
from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=["pandas","numpy","pyarrow","google-cloud-storage"]
)
def fit_transition_model(
    gcs_actions: str,              # gs://.../processed/actions.parquet
    gcs_out_P: str,                # gs://.../models/P.npy
    gcs_out_R: str,                # gs://.../models/R.npy
    grid_nx: int = 12,
    grid_ny: int = 8,
    laplace_alpha: float = 1.0
) -> str:
    import numpy as np, pandas as pd
    from google.cloud import storage

    bucket = gcs_actions.split("/")[2]
    path = "/".join(gcs_actions.split("/")[3:])
    actions = pd.read_parquet(f"gs://{bucket}/{path}")

    S = grid_nx*grid_ny
    counts = np.zeros((S,S), dtype=np.float64)
    for row in actions.itertuples(index=False):
        counts[int(row.s_idx), int(row.e_idx)] += 1.0

    # Laplace smoothing across each source state
    counts += laplace_alpha
    P = counts / counts.sum(axis=1, keepdims=True)

    # Reward: mean xG of shots starting in the state (MVP)
    # If you want: restrict to rows type=="Shot"
    by_state = actions.groupby("s_idx")["xg"].mean().reindex(range(S)).fillna(0.0).to_numpy()
    R = by_state.astype(np.float64)

    # Save to GCS
    def save_arr(uri, arr):
        b = uri.split("/")[2]; p="/".join(uri.split("/")[3:]); tmp="/tmp/_arr.npy"
        np.save(tmp, arr); storage.Client().bucket(b).blob(p).upload_from_filename(tmp)
    save_arr(gcs_out_P, P); save_arr(gcs_out_R, R)
    return f"P:{gcs_out_P},R:{gcs_out_R}"
