# components/solve_xt_surface.py
from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=["numpy","google-cloud-storage","pandas","pyarrow"]
)
def solve_xt_surface(
    gcs_P: str, gcs_R: str, gcs_out_xt_npy: str, gcs_out_xt_parquet: str,
    grid_nx: int = 12, grid_ny: int = 8, gamma: float = 1.0, tol: float = 1e-6, max_iter: int = 5000
) -> str:
    import numpy as np
    from google.cloud import storage

    def load_arr(uri):
        import tempfile, os
        b=uri.split("/")[2]; p="/".join(uri.split("/")[3:])
        tmp=tempfile.NamedTemporaryFile(delete=False).name
        storage.Client().bucket(b).blob(p).download_to_filename(tmp)
        return np.load(tmp, allow_pickle=True)
    P = load_arr(gcs_P)
    R = load_arr(gcs_R)

    V = np.zeros_like(R)
    for _ in range(max_iter):
        V_new = R + gamma * P.dot(V)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new; break
        V = V_new

    # Save as .npy and grid parquet (for plotting in notebooks)
    b_xt = gcs_out_xt_npy.split("/")[2]; p_xt="/".join(gcs_out_xt_npy.split("/")[3:])
    tmp="/tmp/xt.npy"; np.save(tmp, V); storage.Client().bucket(b_xt).blob(p_xt).upload_from_filename(tmp)

    import pandas as pd
    grid = pd.DataFrame({
        "cell": range(len(V)),
        "xt": V,
        "x": [i % grid_nx for i in range(len(V))],
        "y": [i // grid_nx for i in range(len(V))],
    })
    b2=gcs_out_xt_parquet.split("/")[2]; p2="/".join(gcs_out_xt_parquet.split("/")[3:])
    tmp2="/tmp/xt_grid.parquet"; grid.to_parquet(tmp2, index=False)
    storage.Client().bucket(b2).blob(p2).upload_from_filename(tmp2)
    return gcs_out_xt_parquet
