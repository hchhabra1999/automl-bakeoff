terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
  # Local state on purpose (single user, throwaway project). State is gitignored.
}

provider "google" {
  project = var.project_id
  region  = var.region
}
