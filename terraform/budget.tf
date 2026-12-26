# Alerts only. AWS Budgets does not stop spending, and its data can lag by hours.
# Filtering by service works at once; filtering by tag would need the tag activated for billing first.
# It therefore counts all SageMaker use in the account, including other projects.
resource "aws_budgets_budget" "sagemaker" {
  name         = "${var.project}-sagemaker-monthly"
  budget_type  = "COST"
  time_unit    = "MONTHLY"
  limit_amount = tostring(var.budget_limit_usd)
  limit_unit   = "USD"

  cost_filter {
    name   = "Service"
    values = ["Amazon SageMaker"]
  }

  dynamic "notification" {
    for_each = var.budget_email == "" ? {} : { half = [50, "ACTUAL"], most = [80, "ACTUAL"], forecast = [100, "FORECASTED"] }
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = notification.value[0]
      threshold_type             = "PERCENTAGE"
      notification_type          = notification.value[1]
      subscriber_email_addresses = [var.budget_email]
    }
  }
}
