#!/usr/bin/env bash
set -euo pipefail

# Idempotent deployment script for AWS App Runner via Amazon ECR.
# Builds a linux/amd64 Docker image (compatible with Apple Silicon hosts),
# pushes it to ECR, and creates or updates the App Runner service.

AWS_REGION="${AWS_REGION:-us-east-1}"
SERVICE_NAME="${SERVICE_NAME:-tau2-retail-agent}"
ECR_REPO="${ECR_REPO:-tau2-retail-agent}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-2.5-flash}"
AGENT_DOMAIN="${AGENT_DOMAIN:-retail}"
PHOENIX_PROJECT_NAME="${PHOENIX_PROJECT_NAME:-tau2-retail-agent}"
PHOENIX_COLLECTOR_ENDPOINT="${PHOENIX_COLLECTOR_ENDPOINT:-}"
CHECKPOINT_DB_URL="${CHECKPOINT_DB_URL:-}"
APPRUNNER_ROLE_NAME="${APPRUNNER_ROLE_NAME:-AppRunnerECRAccessRole}"

if [[ -n "$PHOENIX_COLLECTOR_ENDPOINT" ]]; then
  TRACING_ENABLED="${TRACING_ENABLED:-true}"
else
  TRACING_ENABLED="${TRACING_ENABLED:-false}"
fi

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "ERROR: GEMINI_API_KEY must be set in your environment before deploying." >&2
  exit 1
fi

for cmd in aws docker python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required command '$cmd' is not installed or not on PATH." >&2
    exit 1
  fi
done

if [[ -z "$CHECKPOINT_DB_URL" ]]; then
  echo "WARNING: CHECKPOINT_DB_URL is not set. App Runner will fall back to local SQLite," >&2
  echo "         which is ephemeral across container restarts or horizontal scaling." >&2
fi

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${ECR_REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"

echo "==> Account: ${AWS_ACCOUNT_ID} | Region: ${AWS_REGION} | Image: ${IMAGE_URI}"

if ! aws ecr describe-repositories --repository-names "$ECR_REPO" --region "$AWS_REGION" >/dev/null 2>&1; then
  echo "==> Creating ECR repository '${ECR_REPO}'..."
  aws ecr create-repository \
    --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true \
    --region "$AWS_REGION" >/dev/null
fi

echo "==> Logging in to ECR..."
aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS --password-stdin "$ECR_REGISTRY"

echo "==> Building and pushing linux/amd64 image..."
docker buildx build \
  --platform linux/amd64 \
  --push \
  -t "$IMAGE_URI" \
  .

# Ensure App Runner ECR access role exists.
if ! aws iam get-role --role-name "$APPRUNNER_ROLE_NAME" >/dev/null 2>&1; then
  echo "==> Creating IAM role '${APPRUNNER_ROLE_NAME}' for App Runner ECR pull..."
  TRUST_POLICY='{
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Principal": {"Service": "build.apprunner.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }
    ]
  }'
  aws iam create-role \
    --role-name "$APPRUNNER_ROLE_NAME" \
    --assume-role-policy-document "$TRUST_POLICY" >/dev/null
  aws iam attach-role-policy \
    --role-name "$APPRUNNER_ROLE_NAME" \
    --policy-arn "arn:aws:iam::aws:policy/service-role/AWSAppRunnerServicePolicyForECRAccess"
  echo "==> Waiting 10s for IAM role propagation..."
  sleep 10
fi

ROLE_ARN="$(aws iam get-role --role-name "$APPRUNNER_ROLE_NAME" --query 'Role.Arn' --output text)"

SOURCE_CONFIG_JSON="$(
  IMAGE_URI="$IMAGE_URI" \
  ROLE_ARN="$ROLE_ARN" \
  GEMINI_API_KEY="$GEMINI_API_KEY" \
  GEMINI_MODEL="$GEMINI_MODEL" \
  AGENT_DOMAIN="$AGENT_DOMAIN" \
  TRACING_ENABLED="$TRACING_ENABLED" \
  PHOENIX_COLLECTOR_ENDPOINT="$PHOENIX_COLLECTOR_ENDPOINT" \
  PHOENIX_PROJECT_NAME="$PHOENIX_PROJECT_NAME" \
  CHECKPOINT_DB_URL="$CHECKPOINT_DB_URL" \
  python3 - <<'PY'
import json
import os

env_vars = {
    "GEMINI_API_KEY": os.environ["GEMINI_API_KEY"],
    "GEMINI_MODEL": os.environ["GEMINI_MODEL"],
    "AGENT_DOMAIN": os.environ["AGENT_DOMAIN"],
    "TRACING_ENABLED": os.environ["TRACING_ENABLED"],
    "PHOENIX_PROJECT_NAME": os.environ["PHOENIX_PROJECT_NAME"],
    "PORT": "8000",
}
if os.environ.get("CHECKPOINT_DB_URL"):
    env_vars["CHECKPOINT_DB_URL"] = os.environ["CHECKPOINT_DB_URL"]
if os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"):
    env_vars["PHOENIX_COLLECTOR_ENDPOINT"] = os.environ["PHOENIX_COLLECTOR_ENDPOINT"]

config = {
    "AuthenticationConfiguration": {"AccessRoleArn": os.environ["ROLE_ARN"]},
    "AutoDeploymentsEnabled": False,
    "ImageRepository": {
        "ImageIdentifier": os.environ["IMAGE_URI"],
        "ImageRepositoryType": "ECR",
        "ImageConfiguration": {
            "Port": "8000",
            "RuntimeEnvironmentVariables": env_vars,
        },
    },
}
print(json.dumps(config))
PY
)"

HEALTH_CHECK_JSON='{
  "Protocol": "HTTP",
  "Path": "/health",
  "Interval": 10,
  "Timeout": 5,
  "HealthyThreshold": 1,
  "UnhealthyThreshold": 5
}'

EXISTING_SERVICE_ARN="$(
  aws apprunner list-services --region "$AWS_REGION" \
    --query "ServiceSummaryList[?ServiceName=='${SERVICE_NAME}'].ServiceArn | [0]" \
    --output text
)"

if [[ -n "$EXISTING_SERVICE_ARN" && "$EXISTING_SERVICE_ARN" != "None" ]]; then
  echo "==> Updating existing App Runner service '${SERVICE_NAME}'..."
  aws apprunner update-service \
    --region "$AWS_REGION" \
    --service-arn "$EXISTING_SERVICE_ARN" \
    --source-configuration "$SOURCE_CONFIG_JSON" \
    --health-check-configuration "$HEALTH_CHECK_JSON" >/dev/null
  SERVICE_ARN="$EXISTING_SERVICE_ARN"
else
  echo "==> Creating App Runner service '${SERVICE_NAME}'..."
  SERVICE_ARN="$(
    aws apprunner create-service \
      --region "$AWS_REGION" \
      --service-name "$SERVICE_NAME" \
      --source-configuration "$SOURCE_CONFIG_JSON" \
      --health-check-configuration "$HEALTH_CHECK_JSON" \
      --instance-configuration '{"Cpu":"1024","Memory":"2048"}' \
      --query 'Service.ServiceArn' \
      --output text
  )"
fi

echo "==> Waiting for App Runner service to become RUNNING..."
while true; do
  STATUS="$(
    aws apprunner describe-service \
      --region "$AWS_REGION" \
      --service-arn "$SERVICE_ARN" \
      --query 'Service.Status' \
      --output text
  )"
  echo "    status: ${STATUS}"
  case "$STATUS" in
    RUNNING)
      break
      ;;
    CREATE_FAILED|UPDATE_FAILED|DELETED|DELETE_FAILED)
      echo "ERROR: App Runner deployment entered failed state '${STATUS}'." >&2
      exit 1
      ;;
    *)
      sleep 10
      ;;
  esac
done

SERVICE_URL="$(
  aws apprunner describe-service \
    --region "$AWS_REGION" \
    --service-arn "$SERVICE_ARN" \
    --query 'Service.ServiceUrl' \
    --output text
)"
BASE_URL="https://${SERVICE_URL}"

cat <<EOF

Deployment complete!
- Swagger UI: ${BASE_URL}/docs
- Health:     ${BASE_URL}/health

3-command HITL demo:
1) Start run (pauses for human approval before cancelling):
   curl -s -X POST "${BASE_URL}/runs" \\
     -H "Content-Type: application/json" \\
     -d '{"message": "Please cancel my pending order #W2611340 for user noah_patel_6978@example.com because I ordered by mistake."}' | jq

2) Approve the pending action (replace <THREAD_ID> from step 1):
   curl -s -X POST "${BASE_URL}/runs/<THREAD_ID>/decision" \\
     -H "Content-Type: application/json" \\
     -d '{"action": "approve", "reviewer": "hiring-manager", "reason": "Verified customer request"}' | jq

3) Inspect final thread state:
   curl -s "${BASE_URL}/runs/<THREAD_ID>" | jq
EOF
