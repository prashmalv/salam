// ============================================================
//  MSME-SLM core Azure infrastructure (starter IaC)
//  Deploys: Azure OpenAI, PostgreSQL Flexible Server (pgvector),
//           Container Registry, Log Analytics, Container Apps env + app.
//  This is a STARTER. For a government prod deployment add: Private
//  Endpoints, VNet integration, Key Vault, and disable public network access.
// ============================================================

@description('Base name prefix for all resources')
param namePrefix string = 'msmeslm'

@description('Azure region')
param location string = resourceGroup().location

@description('PostgreSQL admin username')
param pgAdminUser string = 'msme_admin'

@secure()
@description('PostgreSQL admin password')
param pgAdminPassword string

@description('Container image, e.g. <registry>.azurecr.io/msme-slm:latest')
param containerImage string

var openAiName = '${namePrefix}-openai'
var pgName = '${namePrefix}-pg'
var acrName = replace('${namePrefix}acr', '-', '')
var logName = '${namePrefix}-logs'
var caeName = '${namePrefix}-cae'
var appName = '${namePrefix}-api'

// ---------- Azure OpenAI ----------
resource openai 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: openAiName
  location: location
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: openAiName
    publicNetworkAccess: 'Enabled' // TODO: set 'Disabled' + Private Endpoint for prod
  }
}

resource chatDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: openai
  name: 'gpt-4o-mini'
  sku: { name: 'GlobalStandard', capacity: 20 }
  properties: {
    model: { format: 'OpenAI', name: 'gpt-4o-mini', version: '2024-07-18' }
  }
}

resource embedDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = {
  parent: openai
  name: 'text-embedding-3-large'
  dependsOn: [ chatDeployment ]
  sku: { name: 'Standard', capacity: 50 }
  properties: {
    model: { format: 'OpenAI', name: 'text-embedding-3-large', version: '1' }
  }
}

// ---------- PostgreSQL Flexible Server (pgvector) ----------
resource pg 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' = {
  name: pgName
  location: location
  sku: { name: 'Standard_D2ds_v5', tier: 'GeneralPurpose' }
  properties: {
    version: '16'
    administratorLogin: pgAdminUser
    administratorLoginPassword: pgAdminPassword
    storage: { storageSizeGB: 32 }
    highAvailability: { mode: 'Disabled' }
    network: { publicNetworkAccess: 'Enabled' } // TODO: VNet + Private DNS for prod
  }
}

// Allow the vector extension (required for pgvector)
resource pgVectorConfig 'Microsoft.DBforPostgreSQL/flexibleServers/configurations@2024-08-01' = {
  parent: pg
  name: 'azure.extensions'
  properties: { value: 'VECTOR', source: 'user-override' }
}

resource pgDb 'Microsoft.DBforPostgreSQL/flexibleServers/databases@2024-08-01' = {
  parent: pg
  name: 'msme_vectors'
}

// ---------- Container Registry ----------
resource acr 'Microsoft.ContainerRegistry/registries@2023-11-01-preview' = {
  name: acrName
  location: location
  sku: { name: 'Standard' }
  properties: { adminUserEnabled: true }
}

// ---------- Log Analytics ----------
resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: logName
  location: location
  properties: { sku: { name: 'PerGB2018' } }
}

// ---------- Container Apps environment ----------
resource cae 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: caeName
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

// ---------- The API container app (with system-assigned identity) ----------
resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: { type: 'SystemAssigned' }
  properties: {
    managedEnvironmentId: cae.id
    configuration: {
      ingress: { external: true, targetPort: 8000 }
      secrets: [
        { name: 'pg-password', value: pgAdminPassword }
      ]
      registries: [
        { server: acr.properties.loginServer, identity: 'system' }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: containerImage
          resources: { cpu: json('1.0'), memory: '2Gi' }
          env: [
            { name: 'AZURE_OPENAI_ENDPOINT', value: openai.properties.endpoint }
            { name: 'USE_MANAGED_IDENTITY', value: 'true' }
            { name: 'AZURE_OPENAI_CHAT_DEPLOYMENT', value: 'gpt-4o-mini' }
            { name: 'AZURE_OPENAI_EMBED_DEPLOYMENT', value: 'text-embedding-3-large' }
            { name: 'EMBED_DIM', value: '3072' }
            { name: 'PGVECTOR_HOST', value: pg.properties.fullyQualifiedDomainName }
            { name: 'PGVECTOR_DB', value: 'msme_vectors' }
            { name: 'PGVECTOR_USER', value: pgAdminUser }
            { name: 'PGVECTOR_PASSWORD', secretRef: 'pg-password' }
            { name: 'PGVECTOR_SSLMODE', value: 'require' }
          ]
        }
      ]
      scale: { minReplicas: 1, maxReplicas: 3 }
    }
  }
}

output apiUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output openAiEndpoint string = openai.properties.endpoint
output postgresFqdn string = pg.properties.fullyQualifiedDomainName
output openAiPrincipalNote string = 'Grant the app identity the "Cognitive Services OpenAI User" role on the OpenAI resource.'
