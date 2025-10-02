# pipeline/pipeline.py
from kfp import dsl
from google.cloud import aiplatform as aip
from components.normalize_events import normalize_events
from components.derive_actions import derive_actions
from components.fit_transition_model import fit_transition_model
from components.solve_xt_surface import solve_xt_surface
from components.evaluate_xt import evaluate_xt
from components.write_actions_with_threat import write_actions_with_threat

@dsl.pipeline(name="football-xt", pipeline_root="{PIPELINE_ROOT}")
def xt_pipeline(
    project_id: str,
    region: str,
    bucket_data: str,
    bucket_pipe: str,
    bq_dataset: str,
    grid_nx: int = 12,
    grid_ny: int = 8,
    gamma: float = 1.0,
):
    events_uri = f"gs://{bucket_data}/processed/events.parquet"
    actions_uri = f"gs://{bucket_data}/processed/actions.parquet"
    P_uri = f"gs://{bucket_data}/models/P.npy"
    R_uri = f"gs://{bucket_data}/models/R.npy"
    xt_npy = f"gs://{bucket_data}/models/xt.npy"
    xt_parquet = f"gs://{bucket_data}/models/xt_grid.parquet"
    awt_parquet = f"gs://{bucket_data}/reports/actions_with_threat.parquet"
    awt_bq = f"{project_id}.{bq_dataset}.actions_with_threat"

    step1 = normalize_events(
        gcs_raw_prefix=f"gs://{bucket_data}/raw/",
        gcs_out_events=events_uri,
        bq_table=f"{project_id}.{bq_dataset}.events"
    )
    step2 = derive_actions(
        gcs_events=events_uri,
        gcs_out_actions=actions_uri,
        bq_table=f"{project_id}.{bq_dataset}.actions",
        grid_nx=grid_nx, grid_ny=grid_ny
    ).after(step1)
    step3 = fit_transition_model(
        gcs_actions=actions_uri,
        gcs_out_P=P_uri, gcs_out_R=R_uri,
        grid_nx=grid_nx, grid_ny=grid_ny
    ).after(step2)
    step4 = solve_xt_surface(
        gcs_P=P_uri, gcs_R=R_uri,
        gcs_out_xt_npy=xt_npy, gcs_out_xt_parquet=xt_parquet,
        grid_nx=grid_nx, grid_ny=grid_ny, gamma=gamma
    ).after(step3)
    
    step4b = write_actions_with_threat(
        gcs_actions=actions_uri,
        gcs_xt_npy=xt_npy,
        gcs_out_parquet=awt_parquet,
        bq_out_table=awt_bq
    ).after(step4)
    
    _ = evaluate_xt(
        gcs_actions=actions_uri,
        gcs_xt_npy=xt_npy,
        bq_out_table=f"{project_id}.{bq_dataset}.eval_runs",
        grid_nx=grid_nx
    ).after(step4b)

if __name__ == "__main__":
    import os
    PROJECT_ID = os.environ.get("PROJECT_ID")
    REGION = os.environ.get("REGION","europe-west2")
    BUCKET_DATA = os.environ.get("BUCKET_DATA")
    BUCKET_PIPE = os.environ.get("BUCKET_PIPE")
    BQ_DATASET = "football"

    PIPELINE_ROOT=f"gs://{BUCKET_PIPE}/kfp"

    from kfp import compiler
    compiler.Compiler().compile(
        pipeline_func=xt_pipeline,
        package_path="xt_pipeline.json",
        type_check=False
    )

    aip.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET_PIPE)
    job = aip.PipelineJob(
        display_name="football-xt",
        template_path="xt_pipeline.json",
        pipeline_root=PIPELINE_ROOT,
        enable_caching=True,
        parameter_values=dict(
            project_id=PROJECT_ID, region=REGION,
            bucket_data=BUCKET_DATA, bucket_pipe=BUCKET_PIPE,
            bq_dataset=BQ_DATASET, grid_nx=12, grid_ny=8, gamma=1.0
        )
    )
    job.run(service_account=f"vertex-pipelines-sa@{PROJECT_ID}.iam.gserviceaccount.com")
