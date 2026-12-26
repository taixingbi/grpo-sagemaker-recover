output "bucket" {
  value = aws_s3_bucket.main.id
}

output "execution_role_arn" {
  value = aws_iam_role.execution.arn
}

output "operator_role_arn" {
  value = aws_iam_role.operator.arn
}
