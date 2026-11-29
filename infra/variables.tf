variable "project_id" {
  description = "GCP project that hosts the bake-off"
  type        = string
}

variable "region" {
  description = "Region for Vertex AI, GCS and Artifact Registry"
  type        = string
  default     = "us-central1"
}

variable "bq_location" {
  description = "BigQuery location. Must be US to join bigquery-public-data.thelook_ecommerce"
  type        = string
  default     = "US"
}

variable "name_prefix" {
  description = "Prefix for resource names"
  type        = string
  default     = "bakeoff"
}
