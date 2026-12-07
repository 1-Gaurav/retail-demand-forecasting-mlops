#!/bin/sh
# The host login is read-only; CLI writes and token refreshes stay in tmpfs.
set -eu
umask 077

if [ "$(id -u)" = 0 ] || [ "$#" = 0 ]; then
    echo "Run as the host login owner and provide a task command" >&2
    exit 1
fi
for name in azureProfile.json msal_token_cache.json; do
    if [ ! -r "/run/azure-login/$name" ]; then
        echo "Azure developer login unavailable; sign in on the host first" >&2
        exit 1
    fi
done

AZURE_CONFIG_DIR=$(mktemp -d /run/azure-cli/login.XXXXXXXX)
export AZURE_CONFIG_DIR
for name in azureProfile.json msal_token_cache.json msal_http_cache.bin clouds.config; do
    if [ -f "/run/azure-login/$name" ]; then
        cp "/run/azure-login/$name" "$AZURE_CONFIG_DIR/$name"
        chmod 0600 "$AZURE_CONFIG_DIR/$name"
    fi
done
export AZURE_TOKEN_CREDENTIALS=AzureCliCredential
export AZURE_CORE_COLLECT_TELEMETRY=no
export AZURE_CORE_ONLY_SHOW_ERRORS=yes
export AZURE_EXTENSION_USE_DYNAMIC_INSTALL=no
exec "$@"
