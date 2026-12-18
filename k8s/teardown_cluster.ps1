# Teardown script ONLY for the dedicated cc-gpu-cluster test cluster.
# Preserves all existing clusters (developer-platform, ecommerce-cluster) and %USERPROFILE%\.kube\config.

$ErrorActionPreference = "Stop"

$K8sDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$KubeConfigPath = Join-Path $K8sDir ".cc-kubeconfig.yaml"
$KindExe = "C:\Users\PowerX\AppData\Local\Microsoft\WinGet\Links\kind.exe"

Write-Host "Deleting isolated cluster 'cc-gpu-cluster'..."
& $KindExe delete cluster --name cc-gpu-cluster
if (Test-Path $KubeConfigPath) {
    Remove-Item -Path $KubeConfigPath -Force
}
Write-Host "Removed cc-gpu-cluster and $KubeConfigPath."
