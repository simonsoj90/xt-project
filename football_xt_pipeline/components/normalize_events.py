from kfp import dsl

@dsl.component(
    base_image="python:3.11",
    packages_to_install=[
        "pandas","numpy","pyarrow",
        "google-cloud-storage","google-cloud-bigquery"
    ]
)
def normalize_events(
    gcs_raw_prefix: str,            # e.g., gs://.../raw/
    gcs_out_events: str,            # e.g., gs://.../processed/events.parquet
    bq_table: str,                  # e.g., project.dataset.events
) -> int:
    import json, sys, os, datetime
    import pandas as pd
    from google.cloud import storage, bigquery

    print(f"[normalize_events] START {datetime.datetime.utcnow().isoformat()}Z")
    if not gcs_raw_prefix.endswith("/"):
        gcs_raw_prefix += "/"
    bucket_name = gcs_raw_prefix.split("/")[2]
    prefix = "/".join(gcs_raw_prefix.split("/")[3:])
    print(f"[normalize_events] bucket={bucket_name} prefix={prefix}")

    storage_client = storage.Client()
    blobs = [b for b in storage_client.list_blobs(bucket_name, prefix=prefix)
             if b.name.lower().endswith(".json")]
    print(f"[normalize_events] found JSON files: {len(blobs)}")
    if not blobs:
        print("[normalize_events] WARNING: no JSON files under prefix.")

    def get_name(obj, field):
        d = obj or {}
        v = d.get(field)
        # outcome fields are dicts like {"id":..., "name": "..."}
        if isinstance(v, dict):
            return v.get("name")
        return v

    rows = []
    for b in blobs:
        try:
            data = json.loads(b.download_as_bytes())
        except Exception as e:
            print(f"[normalize_events] ERROR reading {b.name}: {e}", file=sys.stderr)
            continue

        match_id = None
        for ev in data:
            match_id = ev.get("match_id", match_id)
            team   = (ev.get("team") or {}).get("name")
            player = (ev.get("player") or {}).get("name")
            typ    = (ev.get("type") or {}).get("name")
            minute = ev.get("minute")
            second = ev.get("second")

            loc = ev.get("location") or [None, None]
            end_loc = (ev.get("pass") or {}).get("end_location") or (ev.get("carry") or {}).get("end_location")
            x, y = (loc + [None, None])[:2]
            ex, ey = ((end_loc + [None, None])[:2] if end_loc else (None, None))

            shot = ev.get("shot") or {}
            xg = shot.get("statsbomb_xg")

            # ALWAYS coerce outcome to a string (or None)
            outcome = (
                get_name(ev.get("pass"), "outcome")
                or get_name(ev.get("carry"), "outcome")
                or get_name(shot, "outcome")
            )

            rows.append({
                "match_id": match_id,
                "team": team,
                "player": player,
                "type": typ,
                "minute": minute,
                "second": second,
                "x": x, "y": y,
                "ex": ex, "ey": ey,
                "xg": xg,
                "outcome": outcome
            })

    df = pd.DataFrame(rows)
    print(f"[normalize_events] raw df shape={df.shape}")

    if not df.empty:
        # keep rows with on-ball location
        df = df.dropna(subset=["x","y"]).copy()
        # clip to pitch bounds
        df["x"] = pd.to_numeric(df["x"], errors="coerce").clip(0,120)
        df["y"] = pd.to_numeric(df["y"], errors="coerce").clip(0,80)
        # enforce scalar dtypes
        for c in ["ex","ey","xg"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ["team","player","type","outcome"]:
            df[c] = df[c].astype("string")
        for c in ["minute","second","match_id"]:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    # Write Parquet to GCS (even if empty—to keep downstream happy)
    out_bucket = gcs_out_events.split("/")[2]
    out_path = "/".join(gcs_out_events.split("/")[3:])
    tmp = "/tmp/events.parquet"
    df.to_parquet(tmp, index=False)
    storage.Client().bucket(out_bucket).blob(out_path).upload_from_filename(tmp)
    print(f"[normalize_events] wrote parquet to gs://{out_bucket}/{out_path}")

    # Load to BigQuery
    # BEFORE
# bq = bigquery.Client()

    # AFTER — derive the project from the fully-qualified table name you already pass in
    table_proj = bq_table.split('.')[0]           # e.g., "xt-12345" from "xt-12345.football.events"
    bq = bigquery.Client(project=table_proj, location="US")

    schema = [
        bigquery.SchemaField("match_id","INT64"),
        bigquery.SchemaField("team","STRING"),
        bigquery.SchemaField("player","STRING"),
        bigquery.SchemaField("type","STRING"),
        bigquery.SchemaField("minute","INT64"),
        bigquery.SchemaField("second","INT64"),
        bigquery.SchemaField("x","FLOAT64"),
        bigquery.SchemaField("y","FLOAT64"),
        bigquery.SchemaField("ex","FLOAT64"),
        bigquery.SchemaField("ey","FLOAT64"),
        bigquery.SchemaField("xg","FLOAT64"),
        bigquery.SchemaField("outcome","STRING"),
    ]
    job_cfg = bigquery.LoadJobConfig(
        schema=schema,
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
    )
    bq.load_table_from_dataframe(df, bq_table, job_config=job_cfg).result()
    print(f"[normalize_events] loaded {len(df)} rows to {bq_table}")
    print("[normalize_events] DONE")
    return int(len(df))
