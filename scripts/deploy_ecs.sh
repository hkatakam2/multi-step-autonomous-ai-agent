#!/usr/bin/env bash
set -euo pipefail

# Idempotent deployment script for AWS ECS Fargate via Amazon ECR.
# Builds/pushes a linux/amd64 Docker image (or reuses an existing ECR image
# with SKIP_BUILD=true) and deploys a public-IP Fargate service on port 8000.

AWS_REGION="${AWS_REGION:-us-east-1}"
CLUSTER_NAME="${CLUSTER_NAME:-tau2-retail-agent-cluster}"
SERVICE_NAME="${SERVICE_NAME:-tau2-retail-agent}"
TASK_FAMILY="${TASK_FAMILY:-tau2-retail-agent}"
ECR_REPO="${ECR_REPO:-tau2-retail-agent}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
SKIP_BUILD="${SKIP_BUILD:-false}"
GEMINI_MODEL="${GEMINI_MODEL:-gemini-2.5-flash}"
AGENT_DOMAIN="${AGENT_DOMAIN:-retail}"
PHOENIX_PROJECT_NAME="${PHOENIX_PROJECT_NAME:-tau2-retail-agent}"
PHOENIX_COLLECTOR_ENDPOINT="${PHOENIX_COLLECTOR_ENDPOINT:-}"
CHECKPOINT_DB_URL="${CHECKPOINT_DB_URL:-}"
EXECUTION_ROLE_NAME="${EXECUTION_ROLE_NAME:-ecsTaskExecutionRole}"

if [[ -n "$PHOENIX_COLLECTOR_ENDPOINT" ]]; then
  TRACING_ENABLED="${TRACING_ENABLED:-true}"
else
  TRACING_ENABLED="${TRACING_ENABLED:-false}"
fi

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "ERROR: GEMINI_API_KEY must be set in your environment before deploying." >&2
  exit 1
fi

for cmd in aws python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: Required command '$cmd' is not installed or not on PATH." >&2
    exit 1
  fi
done

if [[ "$SKIP_BUILD" != "true" ]] && ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: Required command 'docker' is not installed or not on PATH." >&2
  exit 1
fi

if [[ -z "$CHECKPOINT_DB_URL" ]]; then
  echo "WARNING: CHECKPOINT_DB_URL is not set. ECS Fargate will fall back to local SQLite," >&2
  echo "         which is ephemeral across task restarts or horizontal scaling." >&2
fi

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
IMAGE_URI="${ECR_REGISTRY}/${ECR_REPO}:${IMAGE_TAG}"
LOG_GROUP="/ecs/${SERVICE_NAME}"
SG_NAME="${SERVICE_NAME}-sg"

echo "==> Account: ${AWS_ACCOUNT_ID} | Region: ${AWS_REGION} | Image: ${IMAGE_URI}"

if [[ "$SKIP_BUILD" != "true" ]]; then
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
else
  echo "==> SKIP_BUILD=true: reusing existing image ${IMAGE_URI}"
fi

# Ensure CloudWatch log group exists.
if ! aws logs describe-log-groups \
  --log-group-name-prefix "$LOG_GROUP" \
  --region "$AWS_REGION" \
  --query "logGroups[?logGroupName=='${LOG_GROUP}'].logGroupName | [0]" \
  --output text | grep -qx "$LOG_GROUP"; then
  echo "==> Creating CloudWatch log group '${LOG_GROUP}'..."
  aws logs create-log-group --log-group-name "$LOG_GROUP" --region "$AWS_REGION"
fi

# Ensure ECS task execution role exists.
if ! aws iam get-role --role-name "$EXECUTION_ROLE_NAME" >/dev/null 2>&1; then
  echo "==> Creating IAM role '${EXECUTION_ROLE_NAME}'..."
  TRUST_POLICY='{
    "Version": "2012-10-17",
    "Statement": [
      {
        "Effect": "Allow",
        "Principal": {"Service": "ecs-tasks.amazonaws.com"},
        "Action": "sts:AssumeRole"
      }
    ]
  }'
  aws iam create-role \
    --role-name "$EXECUTION_ROLE_NAME" \
    --assume-role-policy-document "$TRUST_POLICY" >/dev/null
  aws iam attach-role-policy \
    --role-name "$EXECUTION_ROLE_NAME" \
    --policy-arn "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
  echo "==> Waiting 10s for IAM role propagation..."
  sleep 10
fi

EXECUTION_ROLE_ARN="$(aws iam get-role --role-name "$EXECUTION_ROLE_NAME" --query 'Role.Arn' --output text)"

# Ensure ECS cluster exists and is ACTIVE.
CLUSTER_STATUS="$(
  aws ecs describe-clusters \
    --clusters "$CLUSTER_NAME" \
    --region "$AWS_REGION" \
    --query 'clusters[0].status' \
    --output text 2>/dev/null || true
)"
if [[ "$CLUSTER_STATUS" != "ACTIVE" ]]; then
  echo "==> Creating ECS cluster '${CLUSTER_NAME}'..."
  aws ecs create-cluster --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" >/dev/null
fi

# Discover default VPC and public subnets.
VPC_ID="$(
  aws ec2 describe-vpcs \
    --filters "Name=isDefault,Values=true" \
    --region "$AWS_REGION" \
    --query 'Vpcs[0].VpcId' \
    --output text
)"
if [[ -z "$VPC_ID" || "$VPC_ID" == "None" ]]; then
  echo "ERROR: No default VPC found in region '${AWS_REGION}'." >&2
  exit 1
fi

SUBNET_IDS_CSV="$(
  aws ec2 describe-subnets \
    --filters "Name=vpc-id,Values=${VPC_ID}" "Name=default-for-az,Values=true" \
    --region "$AWS_REGION" \
    --query 'join(`,`, Subnets[?MapPublicIpOnLaunch==`true`].SubnetId)' \
    --output text
)"
if [[ -z "$SUBNET_IDS_CSV" ]]; then
  echo "ERROR: No public default subnets found in VPC '${VPC_ID}'." >&2
  exit 1
fi

# Ensure security group exists and allows inbound TCP/8000.
SG_ID="$(
  aws ec2 describe-security-groups \
    --filters "Name=vpc-id,Values=${VPC_ID}" "Name=group-name,Values=${SG_NAME}" \
    --region "$AWS_REGION" \
    --query 'SecurityGroups[0].GroupId' \
    --output text
)"
if [[ -z "$SG_ID" || "$SG_ID" == "None" ]]; then
  echo "==> Creating security group '${SG_NAME}' in ${VPC_ID}..."
  SG_ID="$(
    aws ec2 create-security-group \
      --group-name "$SG_NAME" \
      --description "Allow inbound HTTP port 8000 for ${SERVICE_NAME}" \
      --vpc-id "$VPC_ID" \
      --region "$AWS_REGION" \
      --query 'GroupId' \
      --output text
  )"
fi

if ! aws ec2 authorize-security-group-ingress \
  --group-id "$SG_ID" \
  --protocol tcp \
  --port 8000 \
  --cidr "0.0.0.0/0" \
  --region "$AWS_REGION" >/dev/null 2>&1; then
  : # Rule already exists (InvalidPermission.Duplicate)
fi

TASK_DEF_JSON="$(
  TASK_FAMILY="$TASK_FAMILY" \
  EXECUTION_ROLE_ARN="$EXECUTION_ROLE_ARN" \
  IMAGE_URI="$IMAGE_URI" \
  SERVICE_NAME="$SERVICE_NAME" \
  LOG_GROUP="$LOG_GROUP" \
  AWS_REGION="$AWS_REGION" \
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

env_map = {
    "GEMINI_API_KEY": os.environ["GEMINI_API_KEY"],
    "GEMINI_MODEL": os.environ["GEMINI_MODEL"],
    "AGENT_DOMAIN": os.environ["AGENT_DOMAIN"],
    "TRACING_ENABLED": os.environ["TRACING_ENABLED"],
    "PHOENIX_PROJECT_NAME": os.environ["PHOENIX_PROJECT_NAME"],
    "PORT": "8000",
}
if os.environ.get("CHECKPOINT_DB_URL"):
    env_map["CHECKPOINT_DB_URL"] = os.environ["CHECKPOINT_DB_URL"]
if os.environ.get("PHOENIX_COLLECTOR_ENDPOINT"):
    env_map["PHOENIX_COLLECTOR_ENDPOINT"] = os.environ["PHOENIX_COLLECTOR_ENDPOINT"]

task_def = {
    "family": os.environ["TASK_FAMILY"],
    "networkMode": "awsvpc",
    "requiresCompatibilities": ["FARGATE"],
    "cpu": "1024",
    "memory": "2048",
    "executionRoleArn": os.environ["EXECUTION_ROLE_ARN"],
    "runtimePlatform": {
        "cpuArchitecture": "X86_64",
        "operatingSystemFamily": "LINUX",
    },
    "containerDefinitions": [
        {
            "name": os.environ["SERVICE_NAME"],
            "image": os.environ["IMAGE_URI"],
            "essential": True,
            "portMappings": [
                {
                    "containerPort": 8000,
                    "hostPort": 8000,
                    "protocol": "tcp",
                }
            ],
            "environment": [
                {"name": k, "value": v} for k, v in env_map.items()
            ],
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": os.environ["LOG_GROUP"],
                    "awslogs-region": os.environ["AWS_REGION"],
                    "awslogs-stream-prefix": "ecs",
                },
            },
        }
    ],
}
print(json.dumps(task_def))
PY
)"

echo "==> Registering ECS task definition '${TASK_FAMILY}'..."
TASK_DEF_ARN="$(
  aws ecs register-task-definition \
    --region "$AWS_REGION" \
    --cli-input-json "$TASK_DEF_JSON" \
    --query 'taskDefinition.taskDefinitionArn' \
    --output text
)"

NETWORK_CONFIG="awsvpcConfiguration={subnets=[${SUBNET_IDS_CSV}],securityGroups=[${SG_ID}],assignPublicIp=ENABLED}"

SERVICE_STATUS="$(
  aws ecs describe-services \
    --cluster "$CLUSTER_NAME" \
    --services "$SERVICE_NAME" \
    --region "$AWS_REGION" \
    --query 'services[0].status' \
    --output text 2>/dev/null || true
)"

if [[ "$SERVICE_STATUS" == "ACTIVE" ]]; then
  echo "==> Updating ECS service '${SERVICE_NAME}'..."
  aws ecs update-service \
    --cluster "$CLUSTER_NAME" \
    --service "$SERVICE_NAME" \
    --task-definition "$TASK_DEF_ARN" \
    --network-configuration "$NETWORK_CONFIG" \
    --desired-count 1 \
    --force-new-deployment \
    --region "$AWS_REGION" >/dev/null
else
  echo "==> Creating ECS service '${SERVICE_NAME}'..."
  aws ecs create-service \
    --cluster "$CLUSTER_NAME" \
    --service-name "$SERVICE_NAME" \
    --task-definition "$TASK_DEF_ARN" \
    --launch-type FARGATE \
    --desired-count 1 \
    --network-configuration "$NETWORK_CONFIG" \
    --region "$AWS_REGION" >/dev/null
fi

echo "==> Waiting for ECS service '${SERVICE_NAME}' to stabilize..."
aws ecs wait services-stable \
  --cluster "$CLUSTER_NAME" \
  --services "$SERVICE_NAME" \
  --region "$AWS_REGION"

TASK_ARN="$(
  aws ecs list-tasks \
    --cluster "$CLUSTER_NAME" \
    --service-name "$SERVICE_NAME" \
    --desired-status RUNNING \
    --region "$AWS_REGION" \
    --query 'taskArns[0]' \
    --output text
)"
if [[ -z "$TASK_ARN" || "$TASK_ARN" == "None" ]]; then
  echo "ERROR: No RUNNING task found for service '${SERVICE_NAME}'." >&2
  exit 1
fi

ENI_ID="$(
  aws ecs describe-tasks \
    --cluster "$CLUSTER_NAME" \
    --tasks "$TASK_ARN" \
    --region "$AWS_REGION" \
    --query 'tasks[0].attachments[0].details[?name==`networkInterfaceId`].value | [0]' \
    --output text
)"
PUBLIC_IP="$(
  aws ec2 describe-network-interfaces \
    --network-interface-ids "$ENI_ID" \
    --region "$AWS_REGION" \
    --query 'NetworkInterfaces[0].Association.PublicIp' \
    --output text
)"
BASE_URL="http://${PUBLIC_IP}:8000"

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
