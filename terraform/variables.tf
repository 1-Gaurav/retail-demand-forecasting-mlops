variable "admin_username" {
  description = "Linux administrator name. This does not enable inbound SSH access."
  type        = string
  default     = "mlflowadmin"
}

variable "admin_ssh_public_key" {
  description = "Existing SSH public key supplied through TF_VAR_admin_ssh_public_key; never supply a private key."
  type        = string
  sensitive   = true

  validation {
    condition     = can(regex("^ssh-(rsa|ed25519) ", trimspace(var.admin_ssh_public_key)))
    error_message = "Supply an OpenSSH RSA or Ed25519 public key."
  }
}

variable "aks_network_resource_group" {
  description = "Existing AKS node resource group, read only except for the new peering child."
  type        = string
  default     = "MC_rg-azure-mlops_aks-azure-mlops_southindia"
}

variable "aks_virtual_network_name" {
  description = "Existing AKS VNet; Terraform does not manage or replace the VNet."
  type        = string
  default     = "aks-vnet-10239837"
}

variable "aks_node_subnet_name" {
  description = "Existing Azure CNI Overlay node subnet used as the HTTPS source range."
  type        = string
  default     = "aks-subnet"
}

variable "mlflow_private_dns_zone_name" {
  description = "Private DNS zone for tracking.<zone>; an internal CA must issue its TLS certificate."
  type        = string
  default     = "mlflow.internal"
}
