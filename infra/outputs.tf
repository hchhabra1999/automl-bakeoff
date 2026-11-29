output "bucket" {
  value = google_storage_bucket.main.name
}

output "pipeline_root" {
  value = "gs://${google_storage_bucket.main.name}/pipeline-root"
}

output "bq_datasets" {
  value = {
    features = google_bigquery_dataset.features.dataset_id
    models   = google_bigquery_dataset.models.dataset_id
    results  = google_bigquery_dataset.results.dataset_id
  }
}

output "artifact_registry" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "pipeline_service_account" {
  value = google_service_account.pipeline.email
}
