# Reproducible setup script for the isolated cc-gpu-cluster kind cluster (3 nodes: 1 control-plane, 2 GPU workers)
# Usage (PowerShell): powershell -ExecutionPolicy Bypass -File k8s\setup_cluster.ps1
# Does NOT modify %USERPROFILE%\.kube\config or existing clusters (developer-platform, ecommerce-cluster).

$ErrorActionPreference = "Stop"

$K8sDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoDir = Split-Path -Parent $K8sDir
$KubeConfigPath = Join-Path $K8sDir ".cc-kubeconfig.yaml"
$ClusterConfig = Join-Path $K8sDir "kind-cc-cluster.yaml"
$ClusterName = "cc-gpu-cluster"

$RealDocker = "C:\Users\PowerX\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe"
$KindExe = "C:\Users\PowerX\AppData\Local\Microsoft\WinGet\Links\kind.exe"
$KubectlExe = "C:\Users\PowerX\AppData\Local\Programs\DockerDesktop\resources\bin\kubectl.exe"
$CscExe = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path $RealDocker)) { throw "Docker CLI not found at $RealDocker" }
if (-not (Test-Path $KindExe)) { throw "kind CLI not found at $KindExe" }
if (-not (Test-Path $KubectlExe)) { throw "kubectl CLI not found at $KubectlExe" }

$existing = & $KindExe get clusters 2>$null
if ($existing -contains $ClusterName) {
    Write-Host "Cluster '$ClusterName' already exists. Refreshing dedicated kubeconfig at $KubeConfigPath"
    & $KindExe export kubeconfig --name $ClusterName --kubeconfig $KubeConfigPath
    & $KubectlExe --kubeconfig $KubeConfigPath get nodes -o wide
    exit 0
}

$ShimDir = Join-Path $env:TEMP ("cc-kind-docker-shim-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $ShimDir -Force | Out-Null

$CsSource = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

class DockerGpuShim {
    static string QuoteArg(string a) {
        if (a.Length == 0) return "\"\"";
        bool need = false;
        foreach (char c in a) {
            if (c == ' ' || c == '\t' || c == '"') { need = true; break; }
        }
        if (!need) return a;
        var sb = new StringBuilder("\"");
        int bs = 0;
        foreach (char c in a) {
            if (c == '\\') {
                bs++;
            } else if (c == '"') {
                sb.Append('\\', bs * 2 + 1);
                sb.Append('"');
                bs = 0;
            } else {
                sb.Append('\\', bs);
                sb.Append(c);
                bs = 0;
            }
        }
        sb.Append('\\', bs * 2);
        sb.Append('"');
        return sb.ToString();
    }

    static int Main(string[] args) {
        string realDocker = @"C:\Users\PowerX\AppData\Local\Programs\DockerDesktop\resources\bin\docker.exe";
        var outArgs = new List<string>();
        bool isWorkerRun = args.Length > 0 && args[0] == "run";
        bool targetsWorker = false;
        if (isWorkerRun) {
            foreach (string a in args) {
                if (a.Contains("cc-gpu-cluster-worker")) {
                    targetsWorker = true;
                    break;
                }
            }
        }
        for (int i = 0; i < args.Length; i++) {
            outArgs.Add(args[i]);
            if (i == 0 && targetsWorker) {
                outArgs.Add("--gpus");
                outArgs.Add("all");
            }
        }
        var psi = new ProcessStartInfo();
        psi.FileName = realDocker;
        var quoted = new List<string>(outArgs.Count);
        foreach (string a in outArgs) quoted.Add(QuoteArg(a));
        psi.Arguments = string.Join(" ", quoted.ToArray());
        psi.UseShellExecute = false;
        using (var p = Process.Start(psi)) {
            p.WaitForExit();
            return p.ExitCode;
        }
    }
}
'@

$PrevPath = $env:PATH
try {
    $CsFile = Join-Path $ShimDir "docker_shim.cs"
    $ShimExe = Join-Path $ShimDir "docker.exe"
    Set-Content -Path $CsFile -Value $CsSource -Encoding ASCII
    & $CscExe /nologo /out:$ShimExe $CsFile | Out-Null
    if (-not (Test-Path $ShimExe)) { throw "Failed to compile temporary docker GPU shim." }

    $env:PATH = "$ShimDir;$PrevPath"
    $env:KUBECONFIG = $KubeConfigPath

    Write-Host "Creating isolated kind cluster '$ClusterName' with GPU passthrough on worker nodes..."
    & $KindExe create cluster --name $ClusterName --config $ClusterConfig --kubeconfig $KubeConfigPath
    if ($LASTEXITCODE -ne 0) { throw "kind create cluster failed with exit code $LASTEXITCODE" }
}
finally {
    $env:PATH = $PrevPath
    Remove-Item -Path $ShimDir -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "Cluster '$ClusterName' created cleanly. Verifying nodes:"
& $KubectlExe --kubeconfig $KubeConfigPath get nodes -o wide
