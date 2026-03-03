#!/bin/bash
# =============================================================================
# Azure Infrastructure Deployment Script
# =============================================================================
# Deploy all Azure resources for the Churn Prediction platform
#
# Usage:
#   ./deploy.sh [environment] [location]
#   ./deploy.sh dev eastus
#   ./deploy.sh prod westus2
# =============================================================================

set -e

# Default values
ENVIRONMENT=${1:-dev}
LOCATION=${2:-eastus}
PROJECT_NAME="churnpred"

echo "=============================================="
echo "Telecom Churn Prediction - Azure Deployment"
echo "=============================================="
echo "Environment: $ENVIRONMENT"
echo "Location: $LOCATION"
echo "=============================================="

# Check if Azure CLI is installed
if ! command -v az &> /dev/null; then
    echo "Error: Azure CLI is not installed. Please install it first."
    exit 1
fi

# Check if logged in
if ! az account show &> /dev/null; then
    echo "Please log in to Azure..."
    az login
fi

# Get current subscription
SUBSCRIPTION=$(az account show --query name -o tsv)
echo "Using subscription: $SUBSCRIPTION"
echo ""

# Prompt for SQL password
echo "Enter SQL Admin Password (or press Enter to generate):"
read -s SQL_PASSWORD
if [ -z "$SQL_PASSWORD" ]; then
    SQL_PASSWORD=$(openssl rand -base64 16)
    echo "Generated password (save this): $SQL_PASSWORD"
fi
echo ""

# Create deployment
echo "Starting deployment..."

az deployment sub create \
    --name "churn-prediction-${ENVIRONMENT}-$(date +%Y%m%d%H%M%S)" \
    --location "$LOCATION" \
    --template-file azure/main.bicep \
    --parameters \
        environment="$ENVIRONMENT" \
        location="$LOCATION" \
        projectName="$PROJECT_NAME" \
        sqlAdminPassword="$SQL_PASSWORD" \
        acrSku="Basic" \
        enableMLWorkspace=true \
        enableEventHub=true

# Get outputs
echo ""
echo "=============================================="
echo "Deployment Complete!"
echo "=============================================="

RESOURCE_GROUP="rg-${PROJECT_NAME}-${ENVIRONMENT}"

echo ""
echo "Resource Group: $RESOURCE_GROUP"
echo ""
echo "Resources created:"
az resource list --resource-group "$RESOURCE_GROUP" --query "[].{Name:name, Type:type}" -o table

echo ""
echo "Getting connection strings..."

# Storage Account
STORAGE_NAME=$(az storage account list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
STORAGE_KEY=$(az storage account keys list -g "$RESOURCE_GROUP" -n "$STORAGE_NAME" --query "[0].value" -o tsv)
echo "Storage Account: $STORAGE_NAME"

# SQL Server
SQL_SERVER=$(az sql server list -g "$RESOURCE_GROUP" --query "[0].fullyQualifiedDomainName" -o tsv)
echo "SQL Server: $SQL_SERVER"

# ACR
ACR_NAME=$(az acr list -g "$RESOURCE_GROUP" --query "[0].name" -o tsv)
ACR_SERVER=$(az acr list -g "$RESOURCE_GROUP" --query "[0].loginServer" -o tsv)
echo "ACR: $ACR_SERVER"

echo ""
echo "=============================================="
echo "Next Steps:"
echo "=============================================="
echo "1. Build and push Docker images to ACR:"
echo "   az acr login --name $ACR_NAME"
echo "   docker build -t $ACR_SERVER/churn-prediction-api:latest ."
echo "   docker push $ACR_SERVER/churn-prediction-api:latest"
echo ""
echo "2. Update ACI containers to use the new images"
echo ""
echo "3. Configure GitHub Actions secrets:"
echo "   - AZURE_CREDENTIALS"
echo "   - ACR_LOGIN_SERVER=$ACR_SERVER"
echo "   - ACR_USERNAME"
echo "   - ACR_PASSWORD"
echo ""
echo "=============================================="
