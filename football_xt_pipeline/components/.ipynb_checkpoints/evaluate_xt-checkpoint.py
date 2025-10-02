from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=[
        "pandas","numpy","pyarrow","gcsfs",
        "google-cloud-bigquery","google-cloud-storage","scikit-learn"
    ]
)
def evaluate_xt(
    gcs_actions: str, gcs_xt_npy: str, bq_out_table: str, grid_nx: int = 12
) -> float:
    # imports INSIDE the function (lightweight component requirement)
    import os, tempfile
    import numpy as np, pandas as pd
    from google.cloud import storage, bigquery
    from sklearn.linear_model import LinearRegression

    # ---- read inputs ----
    # actions parquet (needs gcsfs)
    bucket = gcs_actions.split("/")[2]; path="/".join(gcs_actions.split("/")[3:])
    actions = pd.read_parquet(f"gs://{bucket}/{path}")

    # xt surface
    b2=gcs_xt_npy.split("/")[2]; p2="/".join(gcs_xt_npy.split("/")[3:])
    tmp=tempfile.NamedTemporaryFile(delete=False).name
    storage.Client().bucket(b2).blob(p2).download_to_filename(tmp)
    V = np.load(tmp)

    # compute threat added
    actions["e_idx"] = actions["e_idx"].astype(int)
    actions["s_idx"] = actions["s_idx"].astype(int)
    actions["threat_added"] = V[actions["e_idx"]] - V[actions["s_idx"]]

    match_team = actions.groupby(["match_id","team"], dropna=False).agg(
        threat_added=("threat_added","sum"),
        xg_sum=("xg","sum")
    ).reset_index()

    # ---- write to BigQuery in YOUR project ----
    # Force project: parse from fully-qualified table name "project.dataset.table"
    table_proj = bq_out_table.split(".")[0]          # -> xt-12345
    # Some libs use env vars to pick default project; set both for safety
    os.environ["GOOGLE_CLOUD_PROJECT"] = table_proj
    os.environ["GCLOUD_PROJECT"] = table_proj

    bq = bigquery.Client(project=table_proj, location="US")
    job_cfg = bigquery.LoadJobConfig(write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE)
    bq.load_table_from_dataframe(match_team, bq_out_table, job_config=job_cfg).result()

    # simple metric
    mt = match_team.dropna(subset=["xg_sum"]).copy()
    if len(mt) >= 3:
        r2 = LinearRegression().fit(mt[["threat_added"]].values, mt["xg_sum"].values).score(
            mt[["threat_added"]].values, mt["xg_sum"].values
        )
    else:
        r2 = 0.0
    return float(r2)
