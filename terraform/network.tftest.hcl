# Mocked plan only: no Azure authentication, resources, or containers are needed.
mock_provider "azurerm" {
  mock_data "azurerm_resource_group" {
    defaults = {
      name = "rg-azure-mlops"
      id   = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/rg-azure-mlops"
    }
  }

  mock_data "azurerm_virtual_network" {
    defaults = {
      name                = "aks-vnet-10239837"
      resource_group_name = "MC_rg-azure-mlops_aks-azure-mlops_southindia"
      id                  = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/MC_rg-azure-mlops_aks-azure-mlops_southindia/providers/Microsoft.Network/virtualNetworks/aks-vnet-10239837"
    }
  }

  mock_data "azurerm_subnet" {
    defaults = {
      address_prefixes = ["10.224.0.0/16"]
    }
  }
}

variables {
  # Synthetic public-key bytes for provider validation; there is no private key.
  admin_ssh_public_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f"
}

run "private_network_security" {
  command = plan

  assert {
    condition = (
      length([for rule in azurerm_network_security_group.mlflow.security_rule : rule
        if rule.direction == "Inbound" && rule.access == "Allow"
      ]) == 1 &&
      alltrue([for rule in azurerm_network_security_group.mlflow.security_rule : (
        rule.priority == 100 && rule.protocol == "Tcp" &&
        rule.destination_port_range == "443" &&
        rule.destination_address_prefix == "10.20.0.4" &&
        rule.source_address_prefixes == toset(["10.224.0.0/16"])
      ) if rule.direction == "Inbound" && rule.access == "Allow"])
    )
    error_message = "Only TCP 443 from AKS node addresses may enter the MLflow VM."
  }

  assert {
    condition = anytrue([for rule in azurerm_network_security_group.mlflow.security_rule : (
      rule.direction == "Inbound" && rule.access == "Deny" &&
      rule.priority == 200 && rule.protocol == "*" &&
      rule.source_address_prefix == "*" && rule.destination_address_prefix == "*" &&
      rule.destination_port_range == "*"
    )])
    error_message = "Other inbound traffic, including SSH, MLflow HTTP, and PostgreSQL, must be denied."
  }

  assert {
    condition = anytrue([for rule in azurerm_network_security_group.mlflow.security_rule : (
      rule.direction == "Outbound" && rule.access == "Deny" &&
      rule.priority == 200 && rule.protocol == "*" &&
      rule.source_address_prefix == "*" && rule.destination_address_prefix == "*" &&
      rule.destination_port_range == "*"
    )])
    error_message = "A custom outbound deny must override the default VirtualNetwork allow after peering."
  }

  assert {
    condition = length([for rule in azurerm_network_security_group.mlflow.security_rule : rule
      if rule.direction == "Outbound" && rule.access == "Allow"
      ]) == 3 && alltrue([for rule in azurerm_network_security_group.mlflow.security_rule : (
        rule.priority < 200 && rule.source_address_prefix == "10.20.0.0/27" &&
        (
          (rule.name == "allow_azure_dns" && rule.protocol == "*" &&
          rule.destination_address_prefix == "168.63.129.16" && rule.destination_port_range == "53") ||
          (rule.name == "allow_vm_agent_and_identity" && rule.protocol == "Tcp" &&
            rule.destination_address_prefixes == toset(["168.63.129.16", "169.254.169.254"]) &&
          rule.destination_port_ranges == toset(["80", "32526"])) ||
          (rule.name == "allow_web_outbound" && rule.protocol == "Tcp" &&
            rule.destination_address_prefix == "Internet" &&
          rule.destination_port_ranges == toset(["80", "443"]))
        )
    ) if rule.direction == "Outbound" && rule.access == "Allow"])
    error_message = "Outbound exceptions must be limited to DNS, VM platform access, and HTTP/HTTPS."
  }

  assert {
    condition = (
      azurerm_network_interface.mlflow.ip_configuration[0].private_ip_address_allocation == "Static" &&
      azurerm_network_interface.mlflow.ip_configuration[0].private_ip_address == "10.20.0.4" &&
      azurerm_network_interface.mlflow.ip_configuration[0].public_ip_address_id == null &&
      !azurerm_subnet.mlflow.default_outbound_access_enabled &&
      azurerm_linux_virtual_machine.mlflow.provision_vm_agent &&
      azurerm_linux_virtual_machine.mlflow.allow_extension_operations &&
      azurerm_linux_virtual_machine.mlflow.disable_password_authentication
    )
    error_message = "The VM must remain private and support VM Agent administration without password login."
  }

  assert {
    condition = alltrue([for peering in [
      azurerm_virtual_network_peering.mlflow_to_aks,
      azurerm_virtual_network_peering.aks_to_mlflow,
      ] : (
      peering.allow_virtual_network_access && !peering.allow_forwarded_traffic &&
      !peering.allow_gateway_transit && !peering.use_remote_gateways
    )])
    error_message = "Both peering directions must allow direct VNet access without forwarding or gateway transit."
  }

  assert {
    condition = (
      azurerm_private_dns_a_record.mlflow.records == toset(["10.20.0.4"]) &&
      azurerm_private_dns_a_record.mlflow.ttl == 300 &&
      !azurerm_private_dns_zone_virtual_network_link.mlflow.registration_enabled &&
      !azurerm_private_dns_zone_virtual_network_link.aks.registration_enabled &&
      output.mlflow_https_url == "https://tracking.mlflow.internal"
    )
    error_message = "Private DNS must point at the static VM address without registering AKS nodes."
  }

  assert {
    condition = (
      azurerm_managed_disk.postgres.network_access_policy == "DenyAll" &&
      !azurerm_managed_disk.postgres.public_network_access_enabled
    )
    error_message = "The PostgreSQL disk must not permit public exports."
  }
}
