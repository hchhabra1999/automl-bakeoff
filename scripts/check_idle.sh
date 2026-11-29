#!/usr/bin/env bash
# Read-only: lists anything that bills while running. Empty sections mean nothing is running.
# AutoML training pipelines and batch prediction jobs are NOT visible to `gcloud ai custom-jobs`,
# so they are checked through the Vertex SDK below.
set -uo pipefail
P="${GCP_PROJECT:?set GCP_PROJECT to your project id}"
R=us-central1
section() { printf '\n== %s\n' "$1"; }
section "Compute Engine VMs"
gcloud compute instances list --project "$P" --format="table(name,zone.basename(),status)" 2>&1
section "Vertex AI endpoints (online serving bills while deployed)"
gcloud ai endpoints list --project "$P" --region "$R" --format="table(name.basename(),displayName)" 2>/dev/null
section "Running Vertex AI custom jobs"
gcloud ai custom-jobs list --project "$P" --region "$R" --filter="state=JOB_STATE_RUNNING" --format="table(name.basename(),displayName)" 2>/dev/null
section "Running AutoML training, Vertex pipeline runs and batch prediction jobs"
uv run python - <<PY 2>&1 | grep -v -iE "urllib3|cpu_info|warnings.warn|UserWarning|OMP"
from google.cloud import aiplatform
from google.cloud.aiplatform_v1 import PipelineServiceClient
P, R = "$P", "$R"
live = ("PIPELINE_STATE_RUNNING", "PIPELINE_STATE_PENDING", "PIPELINE_STATE_QUEUED")
c = PipelineServiceClient(client_options={"api_endpoint": f"{R}-aiplatform.googleapis.com"})
rows = [f"training  {p.display_name}  {p.state.name}" for p in c.list_training_pipelines(parent=f"projects/{P}/locations/{R}") if p.state.name in live]
rows += [f"pipeline  {p.display_name}  {p.state.name}" for p in c.list_pipeline_jobs(parent=f"projects/{P}/locations/{R}") if p.state.name in live]
aiplatform.init(project=P, location=R)
rows += [f"batch     {j.display_name}  {j.state.name}" for j in aiplatform.BatchPredictionJob.list() if j.state.name in ("JOB_STATE_RUNNING", "JOB_STATE_PENDING", "JOB_STATE_QUEUED")]
print("\n".join(rows) or "(none)")
PY
