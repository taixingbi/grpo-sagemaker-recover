terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
  # State is local and git-ignored. Move it to an encrypted S3 backend before a second person applies this.
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      Project     = var.project
      Environment = "research"
      ManagedBy   = "terraform"
    }
  }
}
