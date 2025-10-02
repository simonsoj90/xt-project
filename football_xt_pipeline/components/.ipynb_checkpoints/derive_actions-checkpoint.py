# components/derive_actions.py
from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=["pandas","numpy","pyarrow","google-cloud-storage","google-cloud-bigquery"]
)
def derive_actions(
    gcs_events: str,                   # gs://.../processed/events.parquet
    gcs_out_actions: str,              # gs://.../processed/actions.parquet
    bq_table: str,                     # project.dataset.actions
    grid_nx: int = 12,
    grid_ny: int = 8,
) -> int:
    import numpy as np, pandas as pd
    from google.cloud import storage, bigquery

    # Read events from GCS
    bucket = gcs_events.split("/")[2]
    path = "/".join(gcs_events.split("/")[3:])
    df = pd.read_parquet(f"gs://{bucket}/{path}")

    # Keep passes, carries, shots
    df = df[df["type"].isin(["Pass","Carry","Shot"])].copy()

    # Grid helpers
    def to_cell(x, y):
        cx = np.minimum(grid_nx-1, (x / (120/grid_nx)).astype(int))
        cy = np.minimum(grid_ny-1, (y / (80/grid_ny)).astype(int))
        return cx, cy

    df["sx"], df["sy"] = to_cell(df["x"], df["y"])
    has_end = df["ex"].notna() & df["ey"].notna()
    df.loc[has_end, ["ex_cell","ey_cell"]] = np.vstack(to_cell(df.loc[has_end, "ex"], df.loc[has_end, "ey"])).T
    df["ex_cell"] = df["ex_cell"].fillna(df["sx"]).astype(int)
    df["ey_cell"] = df["ey_cell"].fillna(df["sy"]).astype(int)

    df["s_idx"] = df["sy"]*grid_nx + df["sx"]
    df["e_idx"] = df["ey_cell"]*grid_nx + df["ex_cell"]

    # Save & load to BQ
    tmp="/tmp/actions.parquet"; df.to_parquet(tmp, index=False)
    storage.Client().bucket(gcs_out_actions.split("/")[2]).blob("/".join(gcs_out_actions.split("/")[3:])).upload_from_filename(tmp)

    # BEFORE
# bq = bigquery.Client()

    # AFTER — derive the project from the fully-qualified table name you already pass in
    table_proj = bq_table.split('.')[0]           # e.g., "xt-12345" from "xt-12345.football.events"
    bq = bigquery.Client(project=table_proj, location="US")

    
    bq.load_table_from_dataframe(df, bq_table).result()
    return len(df)
