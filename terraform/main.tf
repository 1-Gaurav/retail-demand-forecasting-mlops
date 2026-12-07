terraform {
  required_version = ">= 1.9, < 2.0"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  features {}

  # A plan must not register or change subscription-level resource providers.
  resource_provider_registrations = "none"
  storage_use_azuread             = true
}

data "azurerm_resource_group" "existing" {
  name = "rg-azure-mlops"
}

data "azurerm_virtual_network" "aks" {
  name                = var.aks_virtual_network_name
  resource_group_name = var.aks_network_resource_group
}

data "azurerm_subnet" "aks_nodes" {
  name                 = var.aks_node_subnet_name
  virtual_network_name = data.azurerm_virtual_network.aks.name
  resource_group_name  = data.azurerm_virtual_network.aks.resource_group_name
}

locals {
  location           = "southindia"
  vm_name            = "vm-mlflow"
  mlflow_vnet_cidr   = "10.20.0.0/24"
  mlflow_subnet_cidr = "10.20.0.0/27"
  mlflow_private_ip  = cidrhost(local.mlflow_subnet_cidr, 4)
  tags = {
    project    = "azure-mlops"
    workload   = "mlflow"
    managed_by = "terraform"
  }
  models_container_id = "${data.azurerm_resource_group.existing.id}/providers/Microsoft.Storage/storageAccounts/mlopsstoragegaurav2026/blobServices/default/containers/models"
}

# Read existing AKS networking; manage only the new peering child on that VNet.
resource "azurerm_virtual_network" "mlflow" {
  name                = "vnet-mlflow"
  location            = local.location
  resource_group_name = data.azurerm_resource_group.existing.name
  address_space       = [local.mlflow_vnet_cidr]
  tags                = local.tags
}

resource "azurerm_subnet" "mlflow" {
  name                            = "snet-mlflow"
  resource_group_name             = data.azurerm_resource_group.existing.name
  virtual_network_name            = azurerm_virtual_network.mlflow.name
  address_prefixes                = [local.mlflow_subnet_cidr]
  default_outbound_access_enabled = false
}

resource "azurerm_network_security_group" "mlflow" {
  name                = "nsg-mlflow"
  location            = local.location
  resource_group_name = data.azurerm_resource_group.existing.name
  tags                = local.tags

  # Azure CNI Overlay translates traffic leaving AKS to the node's private IP.
  security_rule {
    name                       = "allow_https_from_aks_nodes"
    priority                   = 100
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "443"
    source_address_prefixes    = data.azurerm_subnet.aks_nodes.address_prefixes
    destination_address_prefix = local.mlflow_private_ip
  }

  security_rule {
    name                       = "deny_all_inbound"
    priority                   = 200
    direction                  = "Inbound"
    access                     = "Deny"
    protocol                   = "*"
    source_port_range          = "*"
    destination_port_range     = "*"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  # AzurePlatformDNS supports Deny only; keep the DNS exception on its IP address.
  security_rule {
    name                       = "allow_azure_dns"
    priority                   = 100
    direction                  = "Outbound"
    access                     = "Allow"
    protocol                   = "*"
    source_port_range          = "*"
    destination_port_range     = "53"
    source_address_prefix      = local.mlflow_subnet_cidr
    destination_address_prefix = "168.63.129.16"
  }

  security_rule {
    name                         = "allow_vm_agent_and_identity"
    priority                     = 110
    direction                    = "Outbound"
    access                       = "Allow"
    protocol                     = "Tcp"
    source_port_range            = "*"
    destination_port_ranges      = ["80", "32526"]
    source_address_prefix        = local.mlflow_subnet_cidr
    destination_address_prefixes = ["168.63.129.16", "169.254.169.254"]
  }

  # Package repositories use HTTP/HTTPS; Run Command and registries need HTTPS.
  security_rule {
    name                       = "allow_web_outbound"
    priority                   = 120
    direction                  = "Outbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_ranges    = ["80", "443"]
    source_address_prefix      = local.mlflow_subnet_cidr
    destination_address_prefix = "Internet"
  }

  # Peering expands VirtualNetwork defaults; block VM-initiated lateral traffic.
  security_rule {
    name                       = "deny_other_outbound"
    priority                   = 200
    direction                  = "Outbound"
    access                     = "Deny"
    protocol                   = "*"
    source_port_range          = "*"
    destination_port_range     = "*"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }
}

resource "azurerm_subnet_network_security_group_association" "mlflow" {
  subnet_id                 = azurerm_subnet.mlflow.id
  network_security_group_id = azurerm_network_security_group.mlflow.id
}

# This public IP belongs only to NAT, never to the VM NIC or an inbound listener.
resource "azurerm_public_ip" "mlflow_egress" {
  name                = "pip-mlflow-egress"
  location            = local.location
  resource_group_name = data.azurerm_resource_group.existing.name
  allocation_method   = "Static"
  sku                 = "Standard"
  tags                = local.tags
}

resource "azurerm_nat_gateway" "mlflow" {
  name                = "nat-mlflow"
  location            = local.location
  resource_group_name = data.azurerm_resource_group.existing.name
  sku_name            = "Standard"
  tags                = local.tags
}

resource "azurerm_nat_gateway_public_ip_association" "mlflow" {
  nat_gateway_id       = azurerm_nat_gateway.mlflow.id
  public_ip_address_id = azurerm_public_ip.mlflow_egress.id
}

resource "azurerm_subnet_nat_gateway_association" "mlflow" {
  subnet_id      = azurerm_subnet.mlflow.id
  nat_gateway_id = azurerm_nat_gateway.mlflow.id

  depends_on = [azurerm_nat_gateway_public_ip_association.mlflow]
}

resource "azurerm_virtual_network_peering" "mlflow_to_aks" {
  name                         = "mlflow-to-aks"
  resource_group_name          = data.azurerm_resource_group.existing.name
  virtual_network_name         = azurerm_virtual_network.mlflow.name
  remote_virtual_network_id    = data.azurerm_virtual_network.aks.id
  allow_virtual_network_access = true
  allow_forwarded_traffic      = false
  allow_gateway_transit        = false
  use_remote_gateways          = false
}

resource "azurerm_virtual_network_peering" "aks_to_mlflow" {
  name                         = "aks-to-mlflow"
  resource_group_name          = data.azurerm_virtual_network.aks.resource_group_name
  virtual_network_name         = data.azurerm_virtual_network.aks.name
  remote_virtual_network_id    = azurerm_virtual_network.mlflow.id
  allow_virtual_network_access = true
  allow_forwarded_traffic      = false
  allow_gateway_transit        = false
  use_remote_gateways          = false

  depends_on = [azurerm_virtual_network_peering.mlflow_to_aks]
}

resource "azurerm_private_dns_zone" "mlflow" {
  name                = var.mlflow_private_dns_zone_name
  resource_group_name = data.azurerm_resource_group.existing.name
  tags                = local.tags
}

resource "azurerm_private_dns_zone_virtual_network_link" "mlflow" {
  name                  = "mlflow-vnet"
  resource_group_name   = data.azurerm_resource_group.existing.name
  private_dns_zone_name = azurerm_private_dns_zone.mlflow.name
  virtual_network_id    = azurerm_virtual_network.mlflow.id
  registration_enabled  = false
  tags                  = local.tags
}

resource "azurerm_private_dns_zone_virtual_network_link" "aks" {
  name                  = "aks-vnet"
  resource_group_name   = data.azurerm_resource_group.existing.name
  private_dns_zone_name = azurerm_private_dns_zone.mlflow.name
  virtual_network_id    = data.azurerm_virtual_network.aks.id
  registration_enabled  = false
  tags                  = local.tags
}

resource "azurerm_private_dns_a_record" "mlflow" {
  name                = "tracking"
  zone_name           = azurerm_private_dns_zone.mlflow.name
  resource_group_name = data.azurerm_resource_group.existing.name
  ttl                 = 300
  records             = [local.mlflow_private_ip]
  tags                = local.tags
}

resource "azurerm_network_interface" "mlflow" {
  name                = "nic-mlflow"
  location            = local.location
  resource_group_name = data.azurerm_resource_group.existing.name
  tags                = local.tags

  ip_configuration {
    name                          = "private"
    subnet_id                     = azurerm_subnet.mlflow.id
    private_ip_address_allocation = "Static"
    private_ip_address            = local.mlflow_private_ip
  }

  depends_on = [
    azurerm_subnet_network_security_group_association.mlflow,
    azurerm_subnet_nat_gateway_association.mlflow,
  ]
}

resource "azurerm_linux_virtual_machine" "mlflow" {
  name                            = local.vm_name
  location                        = local.location
  resource_group_name             = data.azurerm_resource_group.existing.name
  size                            = "Standard_B2als_v2"
  admin_username                  = var.admin_username
  disable_password_authentication = true
  provision_vm_agent              = true
  allow_extension_operations      = true
  network_interface_ids           = [azurerm_network_interface.mlflow.id]
  secure_boot_enabled             = true
  vtpm_enabled                    = true
  tags                            = local.tags

  admin_ssh_key {
    username   = var.admin_username
    public_key = trimspace(var.admin_ssh_public_key)
  }

  identity {
    type = "SystemAssigned"
  }

  os_disk {
    name                 = "disk-mlflow-os"
    caching              = "ReadWrite"
    storage_account_type = "StandardSSD_LRS"
    disk_size_gb         = 32
  }

  source_image_reference {
    publisher = "Canonical"
    offer     = "0001-com-ubuntu-server-jammy"
    sku       = "22_04-lts-gen2"
    version   = "latest"
  }
}

resource "azurerm_managed_disk" "postgres" {
  name                          = "disk-mlflow-postgres"
  location                      = local.location
  resource_group_name           = data.azurerm_resource_group.existing.name
  storage_account_type          = "StandardSSD_LRS"
  create_option                 = "Empty"
  disk_size_gb                  = 64
  network_access_policy         = "DenyAll"
  public_network_access_enabled = false
  tags                          = local.tags

  lifecycle {
    prevent_destroy = true
  }
}

resource "azurerm_virtual_machine_data_disk_attachment" "postgres" {
  managed_disk_id    = azurerm_managed_disk.postgres.id
  virtual_machine_id = azurerm_linux_virtual_machine.mlflow.id
  lun                = 0
  caching            = "None"
}

resource "azurerm_role_assignment" "models_blob_contributor" {
  scope                            = local.models_container_id
  role_definition_name             = "Storage Blob Data Contributor"
  principal_id                     = azurerm_linux_virtual_machine.mlflow.identity[0].principal_id
  principal_type                   = "ServicePrincipal"
  skip_service_principal_aad_check = true
}
