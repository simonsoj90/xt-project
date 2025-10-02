from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=["pandas","numpy","pyarrow","gcsfs",
                         "google-cloud-storage","google-cloud-bigquery"]
)
def write_actions_with_threat(
    gcs_actions: str, gcs_xt_npy: str,
    gcs_out_parquet: str, bq_out_table: str
) -> int:
    import numpy as np, pandas as pd, tempfile, os
    from google.cloud import storage, bigquery

    # Read actions
    b = gcs_actions.split("/")[2]; p="/".join(gcs_actions.split("/")[3:])
    actions = pd.read_parquet(f"gs://{b}/{p}")

    # Load xt
    sb = gcs_xt_npy.split("/")[2]; sp="/".join(gcs_xt_npy.split("/")[3:])
    tmp = tempfile.NamedTemporaryFile(delete=False).name
    storage.Client().bucket(sb).blob(sp).download_to_filename(tmp)
    V = np.load(tmp)

    # Compute threat
    actions["s_idx"] = actions["s_idx"].astype(int)
    actions["e_idx"] = actions["e_idx"].astype(int)
    actions["threat_added"] = V[actions["e_idx"]] - V[actions["s_idx"]]

    # Save parquet
    outb = gcs_out_parquet.split("/")[2]; outp="/".join(gcs_out_parquet.split("/")[3:])
    t2="/tmp/actions_with_threat.parquet"; actions.to_parquet(t2, index=False)
    storage.Client().bucket(outb).blob(outp).upload_from_filename(t2)

    # Save BigQuery (force project from table name; US location)
    proj = bq_out_table.split(".")[0]
    bq = bigquery.Client(project=proj, location="US")
    bq.load_table_from_dataframe(actions, bq_out_table,
                                 job_config=bigquery.LoadJobConfig(
                                     write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE
                                 )).result()
    return int(len(actions))
