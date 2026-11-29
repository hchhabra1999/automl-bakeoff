# Teardown

Everything here was created in GCP project `your-gcp-project-id`. Run `scripts/check_idle.sh` any time to confirm nothing is billing by the hour (expect every section empty).

## 1. Stop anything that bills while running
```
scripts/check_idle.sh
uv run python -m pipelines.serve undeploy      # deletes the demo endpoint if one exists
uv run python -m contenders.autogluon_vm delete-vm
```

## 2. Resources NOT managed by Terraform (delete these first)
| Resource | How |
|---|---|
| Vertex AI datasets `bakeoff-forecast-ds`, `bakeoff-forecast-ds-v2`, `bakeoff-tabular-ds` | `gcloud ai datasets list --region us-central1` then `gcloud ai datasets delete <id> --region us-central1` |
| Vertex AI models: AutoML forecast, AutoML tabular, registry model `bakeoff-repeat-purchase` | `gcloud ai models list --region us-central1` then `gcloud ai models delete <id> --region us-central1` |
| Cloud Build staging bucket `your-gcp-project-id_cloudbuild` | `gcloud storage rm -r gs://your-gcp-project-id_cloudbuild` |
| Budget `automl-bakeoff-guard` (optional; harmless to keep) | `gcloud billing budgets list --billing-account <id>` then `... budgets delete` |

Batch-prediction and pipeline job records are history only and cost nothing once finished.

## 3. Terraform-managed resources
```
cd infra && ../.bin/terraform destroy
```
Removes the bucket (`force_destroy`), the three BigQuery datasets with their tables (`delete_contents_on_destroy`), the Artifact Registry repo with its images, the `bakeoff-pipeline` service account, and all IAM bindings.
Keep `infra/terraform.tfstate`: without it, destroy cannot find what it created.

## 4. Optional
- Shut down the project entirely if it was dedicated to this work: `gcloud projects delete your-gcp-project-id` (recoverable for 30 days). Note this project also existed before the bake-off, so check nothing else uses it first.
- Remove local tooling: `rm -rf .venv .uv-cache .uv-python .bin results/cache`.
