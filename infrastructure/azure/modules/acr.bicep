// =============================================================================
// Azure Container Registry Module
// =============================================================================

@description('Project name prefix')
param projectName string

@description('Environment name')
param environment string

@description('Azure region')
param location string

@description('Resource tags')
param tags object

@description('ACR SKU')
@allowed(['Basic', 'Standard', 'Premium'])
param sku string

@description('Unique suffix for globally unique names')
param uniqueSuffix string

// =============================================================================
// Variables
// =============================================================================

var acrName = 'acr${projectName}${environment}${take(uniqueSuffix, 8)}'

// =============================================================================
// Resources
// =============================================================================

resource containerRegistry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: acrName
  location: location
  tags: tags
  sku: {
    name: sku
  }
  properties: {
    adminUserEnabled: true
    publicNetworkAccess: 'Enabled'
    networkRuleBypassOptions: 'AzureServices'
    policies: {
      quarantinePolicy: {
        status: 'disabled'
      }
      trustPolicy: {
        type: 'Notary'
        status: 'disabled'
      }
      retentionPolicy: {
        days: 7
        status: sku == 'Premium' ? 'enabled' : 'disabled'
      }
    }
  }
}

// Webhook for CI/CD (optional)
resource webhook 'Microsoft.ContainerRegistry/registries/webhooks@2023-07-01' = if (environment == 'prod') {
  parent: containerRegistry
  name: 'deployWebhook'
  location: location
  properties: {
    serviceUri: 'https://placeholder-webhook-url.com'
    status: 'disabled'
    scope: 'churn-api:*'
    actions: [
      'push'
    ]
  }
}

// =============================================================================
// Outputs
// =============================================================================

output id string = containerRegistry.id
output name string = containerRegistry.name
output loginServer string = containerRegistry.properties.loginServer
output adminUsername string = containerRegistry.listCredentials().username
output adminPassword string = containerRegistry.listCredentials().passwords[0].value
