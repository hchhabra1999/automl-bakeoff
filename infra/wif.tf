# Workload Identity Federation so GitHub Actions can run the pipeline without a stored key.
# Disabled until you set github_repo = "owner/repo" in terraform.tfvars.
variable "github_repo" {
  description = "GitHub repository (owner/name) allowed to impersonate the pipeline service account"
  type        = string
  default     = ""
}

resource "google_iam_workload_identity_pool" "github" {
  count                     = var.github_repo == "" ? 0 : 1
  workload_identity_pool_id = "${var.name_prefix}-github"
  display_name              = "GitHub Actions"
}

resource "google_iam_workload_identity_pool_provider" "github" {
  count                              = var.github_repo == "" ? 0 : 1
  workload_identity_pool_id          = google_iam_workload_identity_pool.github[0].workload_identity_pool_id
  workload_identity_pool_provider_id = "github"
  attribute_mapping = {
    "google.subject"       = "assertion.sub"
    "attribute.repository" = "assertion.repository"
  }
  attribute_condition = "assertion.repository == \"${var.github_repo}\""
  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }
}

resource "google_service_account_iam_member" "github_impersonation" {
  count              = var.github_repo == "" ? 0 : 1
  service_account_id = google_service_account.pipeline.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github[0].name}/attribute.repository/${var.github_repo}"
}

output "wif_provider" {
  value = var.github_repo == "" ? "(set github_repo to create)" : google_iam_workload_identity_pool_provider.github[0].name
}
