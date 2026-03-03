// =============================================================================
// Telecom Churn Prediction - Azure Infrastructure
// =============================================================================
// Main Bicep template for deploying all Azure resources
// 
// Usage:
//   az deployment sub create --location eastus --template-file main.bicep --parameters @parameters.json
// =============================================================================

targetScope = 'subscription'

// =============================================================================
// Parameters
// =============================================================================

@description('Environment name (dev, staging, prod)')
@allowed(['dev', 'staging', 'prod'])
param environment string = 'dev'

@description('Azure region for resources')
param location string = 'eastus'

@description('Project name prefix for resources')
param projectName string = 'churnpred'

@description('Tags to apply to all resources')
param tags object = {
  project: 'telecom-churn-prediction'
  environment: environment
  managedBy: 'bicep'
  team: 'depi'
}

@description('SQL Server administrator login')
param sqlAdminLogin string = 'sqladmin'

@secure()
@description('SQL Server administrator password')
param sqlAdminPassword string

@description('Container registry SKU')
@allowed(['Basic', 'Standard', 'Premium'])
param acrSku string = 'Basic'

@description('Enable ML Workspace')
param enableMLWorkspace bool = true

@description('Enable Event Hub for streaming')
param enableEventHub bool = true

// =============================================================================
// Variables
// =============================================================================

var resourceGroupName = 'rg-${projectName}-${environment}'
var uniqueSuffix = uniqueString(subscription().subscriptionId, resourceGroupName)

// =============================================================================
// Resource Group
// =============================================================================

resource resourceGroup 'Microsoft.Resources/resourceGroups@2021-04-01' = {
  name: resourceGroupName
  location: location
  tags: tags
}

// =============================================================================
// Module Deployments
// =============================================================================

// Storage Account
module storage 'modules/storage.bicep' = {
  name: 'storage-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
    uniqueSuffix: uniqueSuffix
  }
}

// Azure SQL Database
module sql 'modules/sql.bicep' = {
  name: 'sql-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
    adminLogin: sqlAdminLogin
    adminPassword: sqlAdminPassword
  }
}

// Azure Container Registry
module acr 'modules/acr.bicep' = {
  name: 'acr-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
    sku: acrSku
    uniqueSuffix: uniqueSuffix
  }
}

// Azure Container Instances
module aci 'modules/aci.bicep' = {
  name: 'aci-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
    acrLoginServer: acr.outputs.loginServer
    storageAccountName: storage.outputs.storageAccountName
    storageAccountKey: storage.outputs.storageAccountKey
  }
  dependsOn: [
    acr
    storage
  ]
}

// Azure ML Workspace (optional)
module ml 'modules/ml.bicep' = if (enableMLWorkspace) {
  name: 'ml-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
    storageAccountId: storage.outputs.storageAccountId
    uniqueSuffix: uniqueSuffix
  }
  dependsOn: [
    storage
  ]
}

// Azure Event Hub (optional)
module eventhub 'modules/eventhub.bicep' = if (enableEventHub) {
  name: 'eventhub-deployment'
  scope: resourceGroup
  params: {
    projectName: projectName
    environment: environment
    location: location
    tags: tags
  }
}

// =============================================================================
// Outputs
// =============================================================================

output resourceGroupName string = resourceGroup.name
output storageAccountName string = storage.outputs.storageAccountName
output storageBlobEndpoint string = storage.outputs.blobEndpoint
output sqlServerFqdn string = sql.outputs.serverFqdn
output sqlDatabaseName string = sql.outputs.databaseName
output acrLoginServer string = acr.outputs.loginServer
output acrName string = acr.outputs.name
output apiUrl string = aci.outputs.apiUrl
output dashboardUrl string = aci.outputs.dashboardUrl
output mlWorkspaceId string = enableMLWorkspace ? ml.outputs.workspaceId : ''
output eventHubNamespace string = enableEventHub ? eventhub.outputs.namespaceName : ''
