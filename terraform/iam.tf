locals {
  # Built from names, not resource attributes, so that "terraform plan" shows complete policies.
  account            = data.aws_caller_identity.current.account_id
  job_arn            = "arn:aws:sagemaker:${var.region}:${local.account}:training-job/${var.project}-*"
  bucket_arn         = "arn:aws:s3:::${local.bucket}"
  execution_role_arn = "arn:aws:iam::${local.account}:role/${var.project}-execution"
  log_group          = "arn:aws:logs:${var.region}:${local.account}:log-group:/aws/sagemaker/TrainingJobs"
}

# --- Execution role: used by SageMaker while a job runs ---

data "aws_iam_policy_document" "execution_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "aws:SourceAccount"
      values   = [local.account]
    }
  }
}

data "aws_iam_policy_document" "execution" {
  statement {
    sid       = "ListOwnPrefixes"
    actions   = ["s3:ListBucket"]
    resources = [local.bucket_arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["inputs/*", "runs/*"]
    }
  }
  statement {
    sid       = "ReadInputs"
    actions   = ["s3:GetObject"]
    resources = ["${local.bucket_arn}/inputs/*", "${local.bucket_arn}/runs/*/checkpoints/*"]
  }
  statement {
    sid       = "WriteOutputs"
    actions   = ["s3:PutObject", "s3:AbortMultipartUpload"]
    resources = ["${local.bucket_arn}/runs/*"]
  }
  statement {
    sid       = "RotateCheckpoints"
    actions   = ["s3:DeleteObject"]
    resources = ["${local.bucket_arn}/runs/*/checkpoints/*"]
  }
  statement {
    sid       = "PullTrainingImage"
    actions   = ["ecr:BatchCheckLayerAvailability", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    resources = [var.training_image_repository_arn]
  }
  statement {
    sid       = "EcrLogin"
    actions   = ["ecr:GetAuthorizationToken"]
    resources = ["*"] # the action has no resource-level control
  }
  statement {
    sid       = "WriteLogs"
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:DescribeLogStreams", "logs:PutLogEvents"]
    resources = [local.log_group, "${local.log_group}:*"]
  }
  statement {
    sid       = "PublishMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"] # limited by namespace instead
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["/aws/sagemaker/TrainingJobs"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name               = "${var.project}-execution"
  description        = "Assumed by SageMaker training jobs of ${var.project}"
  assume_role_policy = data.aws_iam_policy_document.execution_trust.json
}

resource "aws_iam_role_policy" "execution" {
  name   = "training-job"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.execution.json
}

# --- Operator role: used by scripts/sm.py, now by people and later by an agent ---

data "aws_iam_policy_document" "operator_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "AWS"
      identifiers = var.operator_principal_arns
    }
  }
}

data "aws_iam_policy_document" "operator" {
  statement {
    sid       = "LaunchBoundedJobs"
    actions   = ["sagemaker:CreateTrainingJob"]
    resources = [local.job_arn]
    condition {
      test     = "ForAllValues:StringEquals"
      variable = "sagemaker:InstanceTypes"
      values   = var.allowed_instance_types
    }
    condition {
      test     = "Null"
      variable = "sagemaker:InstanceTypes"
      values   = ["false"]
    }
    condition {
      test     = "NumericLessThanEquals"
      variable = "sagemaker:MaxRuntimeInSeconds"
      values   = [var.max_runtime_seconds]
    }
    condition {
      test     = "Bool"
      variable = "sagemaker:NetworkIsolation"
      values   = ["true"]
    }
  }
  statement {
    sid       = "ManageOwnJobs"
    actions   = ["sagemaker:AddTags", "sagemaker:DescribeTrainingJob", "sagemaker:StopTrainingJob"]
    resources = [local.job_arn]
  }
  statement {
    sid       = "ListJobsAndReadMetrics"
    actions   = ["sagemaker:ListTrainingJobs", "cloudwatch:GetMetricData"]
    resources = ["*"] # neither action has resource-level control
  }
  statement {
    sid       = "PassExecutionRole"
    actions   = ["iam:PassRole"]
    resources = [local.execution_role_arn]
    condition {
      test     = "StringEquals"
      variable = "iam:PassedToService"
      values   = ["sagemaker.amazonaws.com"]
    }
  }
  statement {
    sid       = "ReadJobLogs"
    actions   = ["logs:DescribeLogStreams", "logs:GetLogEvents"]
    resources = [local.log_group, "${local.log_group}:log-stream:${var.project}-*"]
  }
  statement {
    sid       = "ListBucket"
    actions   = ["s3:ListBucket", "s3:ListBucketVersions"]
    resources = [local.bucket_arn]
  }
  statement {
    sid       = "ManageObjects"
    actions   = ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload", "s3:DeleteObject", "s3:DeleteObjectVersion"]
    resources = ["${local.bucket_arn}/inputs/*", "${local.bucket_arn}/runs/*"]
  }
}

resource "aws_iam_role" "operator" {
  name                 = "${var.project}-operator"
  description          = "Submits and inspects training jobs of ${var.project}"
  assume_role_policy   = data.aws_iam_policy_document.operator_trust.json
  max_session_duration = 14400
}

resource "aws_iam_role_policy" "operator" {
  name   = "operate-training-jobs"
  role   = aws_iam_role.operator.id
  policy = data.aws_iam_policy_document.operator.json
}
