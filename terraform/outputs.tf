output "vm_name" {
  description = "Name of the new MLflow VM."
  value       = azurerm_linux_virtual_machine.mlflow.name
}

output "private_ip" {
  description = "Private VM address; no public IP is created."
  value       = azurerm_network_interface.mlflow.private_ip_address
}

output "resource_group" {
  description = "Existing resource group, read without taking ownership."
  value       = data.azurerm_resource_group.existing.name
}

output "mlflow_https_url" {
  description = "Planned private URL; usable only after a separate TLS/authentication and Compose deployment."
  value       = "https://${azurerm_private_dns_a_record.mlflow.name}.${azurerm_private_dns_zone.mlflow.name}"
}

output "egress_public_ip" {
  description = "NAT outbound source address; not a public endpoint for VM administration or MLflow."
  value       = azurerm_public_ip.mlflow_egress.ip_address
}

output "resource_ids" {
  description = "New resource IDs and the existing container scope used by the new role assignment."
  value = {
    vm                 = azurerm_linux_virtual_machine.mlflow.id
    os_disk            = azurerm_linux_virtual_machine.mlflow.os_disk[0].id
    virtual_network    = azurerm_virtual_network.mlflow.id
    subnet             = azurerm_subnet.mlflow.id
    network_interface  = azurerm_network_interface.mlflow.id
    security_group     = azurerm_network_security_group.mlflow.id
    postgres_disk      = azurerm_managed_disk.postgres.id
    blob_role          = azurerm_role_assignment.models_blob_contributor.id
    models_container   = local.models_container_id
    identity_principal = azurerm_linux_virtual_machine.mlflow.identity[0].principal_id
    nat_gateway        = azurerm_nat_gateway.mlflow.id
    egress_public_ip   = azurerm_public_ip.mlflow_egress.id
    mlflow_to_aks      = azurerm_virtual_network_peering.mlflow_to_aks.id
    aks_to_mlflow      = azurerm_virtual_network_peering.aks_to_mlflow.id
    private_dns_zone   = azurerm_private_dns_zone.mlflow.id
  }
}
