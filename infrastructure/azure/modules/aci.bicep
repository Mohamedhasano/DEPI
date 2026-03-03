// =============================================================================
// Azure Container Instances Module
// =============================================================================

@description('Project name prefix')
param projectName string

@description('Environment name')
param environment string

@description('Azure region')
param location string

@description('Resource tags')
param tags object

@description('ACR login server')
param acrLoginServer string

@description('Storage account name')
param storageAccountName string

@secure()
@description('Storage account key')
param storageAccountKey string

// =============================================================================
// Variables
// =============================================================================

var apiContainerGroupName = 'aci-${projectName}-api-${environment}'
var dashboardContainerGroupName = 'aci-${projectName}-dashboard-${environment}'
var dnsLabelApi = '${projectName}-api-${environment}'
var dnsLabelDashboard = '${projectName}-dashboard-${environment}'

// =============================================================================
// Resources
// =============================================================================

// API Container Group
resource apiContainerGroup 'Microsoft.ContainerInstance/containerGroups@2023-05-01' = {
  name: apiContainerGroupName
  location: location
  tags: tags
  properties: {
    containers: [
      {
        name: 'churn-api'
        properties: {
          image: '${acrLoginServer}/churn-prediction-api:latest'
          resources: {
            requests: {
              cpu: environment == 'prod' ? 2 : 1
              memoryInGB: environment == 'prod' ? 4 : 2
            }
            limits: {
              cpu: environment == 'prod' ? 4 : 2
              memoryInGB: environment == 'prod' ? 8 : 4
            }
          }
          ports: [
            {
              port: 8000
              protocol: 'TCP'
            }
          ]
          environmentVariables: [
            {
              name: 'ENVIRONMENT'
              value: environment
            }
            {
              name: 'LOG_LEVEL'
              value: environment == 'prod' ? 'WARNING' : 'INFO'
            }
            {
              name: 'AZURE_STORAGE_ACCOUNT'
              value: storageAccountName
            }
            {
              name: 'AZURE_STORAGE_KEY'
              secureValue: storageAccountKey
            }
          ]
          volumeMounts: [
            {
              name: 'data-volume'
              mountPath: '/app/data'
            }
          ]
          livenessProbe: {
            httpGet: {
              path: '/health'
              port: 8000
            }
            initialDelaySeconds: 30
            periodSeconds: 10
          }
          readinessProbe: {
            httpGet: {
              path: '/health'
              port: 8000
            }
            initialDelaySeconds: 5
            periodSeconds: 5
          }
        }
      }
    ]
    osType: 'Linux'
    restartPolicy: 'Always'
    ipAddress: {
      type: 'Public'
      dnsNameLabel: dnsLabelApi
      ports: [
        {
          port: 8000
          protocol: 'TCP'
        }
      ]
    }
    volumes: [
      {
        name: 'data-volume'
        azureFile: {
          shareName: 'data'
          storageAccountName: storageAccountName
          storageAccountKey: storageAccountKey
        }
      }
    ]
  }
}

// Dashboard Container Group
resource dashboardContainerGroup 'Microsoft.ContainerInstance/containerGroups@2023-05-01' = {
  name: dashboardContainerGroupName
  location: location
  tags: tags
  properties: {
    containers: [
      {
        name: 'churn-dashboard'
        properties: {
          image: '${acrLoginServer}/churn-prediction-dashboard:latest'
          resources: {
            requests: {
              cpu: 1
              memoryInGB: 2
            }
            limits: {
              cpu: 2
              memoryInGB: 4
            }
          }
          ports: [
            {
              port: 8501
              protocol: 'TCP'
            }
          ]
          environmentVariables: [
            {
              name: 'API_URL'
              value: 'http://${dnsLabelApi}.${location}.azurecontainer.io:8000'
            }
            {
              name: 'ENVIRONMENT'
              value: environment
            }
          ]
          volumeMounts: [
            {
              name: 'data-volume'
              mountPath: '/app/data'
              readOnly: true
            }
          ]
        }
      }
    ]
    osType: 'Linux'
    restartPolicy: 'Always'
    ipAddress: {
      type: 'Public'
      dnsNameLabel: dnsLabelDashboard
      ports: [
        {
          port: 8501
          protocol: 'TCP'
        }
      ]
    }
    volumes: [
      {
        name: 'data-volume'
        azureFile: {
          shareName: 'data'
          storageAccountName: storageAccountName
          storageAccountKey: storageAccountKey
          readOnly: true
        }
      }
    ]
  }
}

// =============================================================================
// Outputs
// =============================================================================

output apiContainerGroupId string = apiContainerGroup.id
output apiUrl string = 'http://${apiContainerGroup.properties.ipAddress.fqdn}:8000'
output dashboardContainerGroupId string = dashboardContainerGroup.id
output dashboardUrl string = 'http://${dashboardContainerGroup.properties.ipAddress.fqdn}:8501'
