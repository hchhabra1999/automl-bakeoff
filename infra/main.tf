locals {
  bucket_name = "${var.project_id}-${var.name_prefix}"
}

# --- Storage: pipeline roots, model artifacts, staging -------------------------
resource "google_storage_bucket" "main" {
  name                        = local.bucket_name
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # throwaway project: teardown must not fail on objects

  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["staging/"]
    }
    action {
      type = "Delete"
    }
  }
}

# --- BigQuery: derived tables and results (public source is read in place) -----
resource "google_bigquery_dataset" "features" {
  dataset_id                 = "${var.name_prefix}_features"
  location                   = var.bq_location
  description                = "Derived tables built from thelook_ecommerce"
  delete_contents_on_destroy = true
}

resource "google_bigquery_dataset" "models" {
  dataset_id                 = "${var.name_prefix}_models"
  location                   = var.bq_location
  description                = "BigQuery ML models and predictions"
  delete_contents_on_destroy = true
}

resource "google_bigquery_dataset" "results" {
  dataset_id                 = "${var.name_prefix}_results"
  location                   = var.bq_location
  description                = "Leaderboard, metrics and cost records"
  delete_contents_on_destroy = true
}

# --- Artifact Registry: pipeline component images ------------------------------
resource "google_artifact_registry_repository" "images" {
  repository_id = "${var.name_prefix}-images"
  location      = var.region
  format        = "DOCKER"
  description   = "Container images for Vertex AI pipeline components"

  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  cleanup_policy_dry_run = false
}

# --- Service account for pipelines and jobs (least privilege) ------------------
resource "google_service_account" "pipeline" {
  account_id   = "${var.name_prefix}-pipeline"
  display_name = "Bake-off pipeline runner"
}

resource "google_project_iam_member" "pipeline_project_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/bigquery.jobUser",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_bucket" {
  bucket = google_storage_bucket.main.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_bigquery_dataset_iam_member" "pipeline_datasets" {
  for_each = {
    features = google_bigquery_dataset.features.dataset_id
    models   = google_bigquery_dataset.models.dataset_id
    results  = google_bigquery_dataset.results.dataset_id
  }
  dataset_id = each.value
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_artifact_registry_repository_iam_member" "pipeline_images" {
  repository = google_artifact_registry_repository.images.name
  location   = google_artifact_registry_repository.images.location
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}

# Vertex pipelines run *as* this account, so it must be allowed to act as itself.
resource "google_service_account_iam_member" "pipeline_acts_as_self" {
  service_account_id = google_service_account.pipeline.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.pipeline.email}"
}

# --- Vertex AI service agents must be able to pull our images (pipeline components, serving) ----
data "google_project" "this" {}

resource "google_artifact_registry_repository_iam_member" "vertex_agents" {
  for_each = toset([
    "service-${data.google_project.this.number}@gcp-sa-aiplatform-cc.iam.gserviceaccount.com",
    "service-${data.google_project.this.number}@gcp-sa-aiplatform.iam.gserviceaccount.com",
  ])
  repository = google_artifact_registry_repository.images.name
  location   = google_artifact_registry_repository.images.location
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${each.value}"
}

# --- Phase 2 study: real public data (NYC taxi) derived tables and samples -------------------
resource "google_bigquery_dataset" "study" {
  dataset_id                 = "${var.name_prefix}_study"
  location                   = var.bq_location
  description                = "Phase 2 study: derived NYC taxi tables, samples and predictions"
  delete_contents_on_destroy = true
}

resource "google_bigquery_dataset_iam_member" "pipeline_study" {
  dataset_id = google_bigquery_dataset.study.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.pipeline.email}"
}
