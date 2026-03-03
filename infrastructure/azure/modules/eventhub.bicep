// =============================================================================
// Azure Event Hub Module
// =============================================================================

@description('Project name prefix')
param projectName string

@description('Environment name')
param environment string

@description('Azure region')
param location string

@description('Resource tags')
param tags object

// =============================================================================
// Variables
// =============================================================================

var namespaceName = 'evhns-${projectName}-${environment}'
var eventHubName = 'evh-churn-events'
var consumerGroupName = 'cg-churn-processor'

// =============================================================================
// Resources
// =============================================================================

// Event Hub Namespace
resource eventHubNamespace 'Microsoft.EventHub/namespaces@2023-01-01-preview' = {
  name: namespaceName
  location: location
  tags: tags
  sku: {
    name: environment == 'prod' ? 'Standard' : 'Basic'
    tier: environment == 'prod' ? 'Standard' : 'Basic'
    capacity: 1
  }
  properties: {
    isAutoInflateEnabled: environment == 'prod'
    maximumThroughputUnits: environment == 'prod' ? 10 : 0
    kafkaEnabled: environment == 'prod'
    zoneRedundant: environment == 'prod'
    publicNetworkAccess: 'Enabled'
    minimumTlsVersion: '1.2'
  }
}

// Event Hub
resource eventHub 'Microsoft.EventHub/namespaces/eventhubs@2023-01-01-preview' = {
  parent: eventHubNamespace
  name: eventHubName
  properties: {
    messageRetentionInDays: environment == 'prod' ? 7 : 1
    partitionCount: environment == 'prod' ? 4 : 2
  }
}

// Consumer Group for Processing
resource consumerGroup 'Microsoft.EventHub/namespaces/eventhubs/consumergroups@2023-01-01-preview' = {
  parent: eventHub
  name: consumerGroupName
  properties: {}
}

// Authorization Rules
resource sendRule 'Microsoft.EventHub/namespaces/eventhubs/authorizationRules@2023-01-01-preview' = {
  parent: eventHub
  name: 'SendRule'
  properties: {
    rights: [
      'Send'
    ]
  }
}

resource listenRule 'Microsoft.EventHub/namespaces/eventhubs/authorizationRules@2023-01-01-preview' = {
  parent: eventHub
  name: 'ListenRule'
  properties: {
    rights: [
      'Listen'
    ]
  }
}

resource manageRule 'Microsoft.EventHub/namespaces/authorizationRules@2023-01-01-preview' = {
  parent: eventHubNamespace
  name: 'ManageRule'
  properties: {
    rights: [
      'Manage'
      'Send'
      'Listen'
    ]
  }
}

// =============================================================================
// Outputs
// =============================================================================

output namespaceId string = eventHubNamespace.id
output namespaceName string = eventHubNamespace.name
output eventHubName string = eventHub.name
output consumerGroupName string = consumerGroup.name
output sendConnectionString string = sendRule.listKeys().primaryConnectionString
output listenConnectionString string = listenRule.listKeys().primaryConnectionString
output manageConnectionString string = manageRule.listKeys().primaryConnectionString
