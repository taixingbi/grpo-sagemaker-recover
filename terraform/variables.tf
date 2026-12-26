variable "region" {
  type    = string
  default = "us-east-1"
}

variable "project" {
  description = "Name prefix. Must equal \"project\" in configs/baseline.json."
  type        = string
  default     = "grpo-sm-recover"
}

variable "operator_principal_arns" {
  description = "IAM users or roles in this account allowed to assume the operator role."
  type        = list(string)
  validation {
    condition     = length(var.operator_principal_arns) > 0 && alltrue([for a in var.operator_principal_arns : can(regex("^arn:aws:iam::[0-9]{12}:(user|role)/", a))])
    error_message = "Give at least one IAM user or role ARN. Account root and wildcards are not accepted."
  }
}

variable "allowed_instance_types" {
  description = "The only instance types the operator role may launch."
  type        = list(string)
  default     = ["ml.g4dn.xlarge"]
}

variable "max_runtime_seconds" {
  description = "Longest runtime the operator role may request."
  type        = number
  default     = 1800
}

variable "training_image_repository_arn" {
  description = "AWS Deep Learning Container repository the job may pull."
  type        = string
  default     = "arn:aws:ecr:us-east-1:763104351884:repository/huggingface-pytorch-training"
}

variable "budget_limit_usd" {
  type    = number
  default = 10
}

variable "budget_email" {
  description = "Address for budget alerts. Set it in terraform.tfvars, which is git-ignored. Empty means no alerts."
  type        = string
  default     = ""
}

variable "run_retention_days" {
  type    = number
  default = 30
}

variable "force_destroy_bucket" {
  description = "Let terraform destroy delete a bucket that still holds experiment data."
  type        = bool
  default     = false
}
