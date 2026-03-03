// =============================================================================
// Azure Machine Learning Workspace Module
// =============================================================================

@description('Project name prefix')
param projectName string

@description('Environment name')
param environment string

@description('Azure region')
param location string

@description('Resource tags')
param tags object

@description('Storage account resource ID')
param storageAccountId string

@description('Unique suffix for globally unique names')
param uniqueSuffix string

// =============================================================================
// Variables
// =============================================================================

var workspaceName = 'mlw-${projectName}-${environment}'
var keyVaultName = 'kv-${projectName}-${take(uniqueSuffix, 8)}'
var appInsightsName = 'appi-${projectName}-${environment}'

// =============================================================================
// Resources
// =============================================================================

// Key Vault for ML Workspace
resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: keyVaultName
  location: location
  tags: tags
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    accessPolicies: []
    enableSoftDelete: true
    softDeleteRetentionInDays: 7
    enableRbacAuthorization: true
    publicNetworkAccess: 'Enabled'
  }
}

// Application Insights
resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: appInsightsName
  location: location
  tags: tags
  kind: 'web'
  properties: {
    Application_Type: 'web'
    publicNetworkAccessForIngestion: 'Enabled'
    publicNetworkAccessForQuery: 'Enabled'
  }
}

// ML Workspace
resource mlWorkspace 'Microsoft.MachineLearningServices/workspaces@2023-10-01' = {
  name: workspaceName
  location: location
  tags: tags
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    friendlyName: 'Churn Prediction ML Workspace'
    description: 'Azure ML workspace for telecom churn prediction models'
    storageAccount: storageAccountId
    keyVault: keyVault.id
    applicationInsights: appInsights.id
    publicNetworkAccess: 'Enabled'
  }
}

// Compute Cluster for Training
resource computeCluster 'Microsoft.MachineLearningServices/workspaces/computes@2023-10-01' = {
  parent: mlWorkspace
  name: 'cpu-cluster'
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: environment == 'prod' ? 'Standard_DS3_v2' : 'Standard_DS2_v2'
      scaleSettings: {
        minNodeCount: 0
        maxNodeCount: environment == 'prod' ? 4 : 2
        nodeIdleTimeBeforeScaleDown: 'PT5M'
      }
      vmPriority: environment == 'prod' ? 'Dedicated' : 'LowPriority'
    }
  }
}

// Inference Cluster (for production)
resource inferenceCluster 'Microsoft.MachineLearningServices/workspaces/computes@2023-10-01' = if (environment == 'prod') {
  parent: mlWorkspace
  name: 'inference-cluster'
  location: location
  properties: {
    computeType: 'AmlCompute'
    properties: {
      vmSize: 'Standard_DS3_v2'
      scaleSettings: {
        minNodeCount: 1
        maxNodeCount: 3
        nodeIdleTimeBeforeScaleDown: 'PT15M'
      }
      vmPriority: 'Dedicated'
    }
  }
}

// =============================================================================
// Outputs
// =============================================================================

output workspaceId string = mlWorkspace.id
output workspaceName string = mlWorkspace.name
output keyVaultName string = keyVault.name
output appInsightsName string = appInsights.name
output computeClusterName string = computeCluster.name
