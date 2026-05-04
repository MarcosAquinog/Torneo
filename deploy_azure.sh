#!/usr/bin/env bash
# Deploy the fact-checking container to Azure Container Instances.
# Prerequisites: Azure CLI logged in, Docker installed, model/ directory present.
set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
RESOURCE_GROUP="factcheck-rg"
LOCATION="eastus"
ACR_NAME="factcheckacr$RANDOM"   # must be globally unique
IMAGE_NAME="factcheck-api"
IMAGE_TAG="latest"
CONTAINER_NAME="factcheck-container"
DNS_LABEL="factcheck-$RANDOM"    # must be globally unique
# ─────────────────────────────────────────────────────────────────────────────

echo "==> Creating resource group: $RESOURCE_GROUP"
az group create --name "$RESOURCE_GROUP" --location "$LOCATION"

echo "==> Creating Azure Container Registry: $ACR_NAME"
az acr create --resource-group "$RESOURCE_GROUP" \
              --name "$ACR_NAME" \
              --sku Basic \
              --admin-enabled true

echo "==> Logging Docker into ACR"
az acr login --name "$ACR_NAME"

ACR_LOGIN_SERVER=$(az acr show --name "$ACR_NAME" --query loginServer --output tsv)
FULL_IMAGE="$ACR_LOGIN_SERVER/$IMAGE_NAME:$IMAGE_TAG"

echo "==> Building Docker image"
docker build -t "$FULL_IMAGE" .

echo "==> Pushing image to ACR"
docker push "$FULL_IMAGE"

ACR_PASSWORD=$(az acr credential show --name "$ACR_NAME" --query "passwords[0].value" --output tsv)

echo "==> Deploying to Azure Container Instances"
az container create \
  --resource-group "$RESOURCE_GROUP" \
  --name "$CONTAINER_NAME" \
  --image "$FULL_IMAGE" \
  --registry-login-server "$ACR_LOGIN_SERVER" \
  --registry-username "$ACR_NAME" \
  --registry-password "$ACR_PASSWORD" \
  --cpu 2 \
  --memory 4 \
  --ports 8000 \
  --dns-name-label "$DNS_LABEL" \
  --os-type Linux \
  --restart-policy Always

FQDN=$(az container show \
  --resource-group "$RESOURCE_GROUP" \
  --name "$CONTAINER_NAME" \
  --query ipAddress.fqdn \
  --output tsv)

echo ""
echo "========================================="
echo "  Deployment complete!"
echo "  Endpoint: http://$FQDN:8000"
echo "  Health:   http://$FQDN:8000/health"
echo "  Predict:  POST http://$FQDN:8000/predict"
echo "========================================="
