#!/usr/bin/env bash
# Install the package from a folder into an empty project, and run the quick start with it.
set -euo pipefail
packages=$(realpath "$1")
root=$(realpath "$(dirname "$0")/..")
version=$(dotnet msbuild "$root/src/ChebyshevSharp/ChebyshevSharp.csproj" -getProperty:Version)
app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT

cp "$root/examples/QuickStart/Program.cs" "$app"
sed "s|<ProjectReference .*/>|<PackageReference Include=\"ChebyshevSharp\" Version=\"$version\" />|" \
  "$root/examples/QuickStart/QuickStart.csproj" > "$app/QuickStart.csproj"
# ChebyshevSharp may only come from the folder, and not from an earlier download.
cat > "$app/nuget.config" <<EOF
<configuration>
  <config><add key="globalPackagesFolder" value="$app/packages" /></config>
  <packageSources>
    <clear />
    <add key="local" value="$packages" />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="local"><package pattern="ChebyshevSharp" /></packageSource>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
EOF
cd "$app"
dotnet run --configuration Release
