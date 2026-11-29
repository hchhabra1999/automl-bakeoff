# CI/CD

- `.github/workflows/ci.yml`: lint, unit tests, pipeline compile, `terraform fmt`/`validate` on every PR. Needs no cloud access.
- `.github/workflows/retrain.yml`: Vertex AI pipeline run authenticated with Workload Identity Federation (no service-account key anywhere). It is triggered manually; the weekly schedule is commented out in the file until the one-time setup below is done.

## One-time setup (not done: it needs a GitHub repository)
1. Create the GitHub repo, then set `github_repo = "owner/name"` in `infra/terraform.tfvars` and run `terraform apply`.
2. Add two repository **variables** (not secrets): `GCP_WIF_PROVIDER` = the `wif_provider` Terraform output, `GCP_SERVICE_ACCOUNT` = `bakeoff-pipeline@<project>.iam.gserviceaccount.com`.
3. Run the `scheduled-retrain` workflow manually once to verify.

Status: the workflow files and Terraform are written and `terraform validate`d locally, but have never run against a real GitHub repo.
