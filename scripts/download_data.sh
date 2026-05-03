#!/usr/bin/env bash
# download_data.sh — Download official IPCC AR6 PDFs into data/
# Usage: bash download_data.sh

set -e

mkdir -p data

echo "Downloading IPCC AR6 PDFs..."
echo ""

download() {
  local name="$1"
  local url="$2"
  local out="$3"
  if [ -f "$out" ]; then
    echo "[skip] $name — already exists at $out"
  else
    echo "[↓] $name"
    curl -L --progress-bar -o "$out" "$url"
    echo "[✓] Saved to $out"
  fi
  echo ""
}

download \
  "WGI Summary for Policymakers" \
  "https://www.ipcc.ch/report/ar6/wg1/downloads/report/IPCC_AR6_WGI_SPM.pdf" \
  "data/IPCC_AR6_WGI_SPM.pdf"

download \
  "AR6 Synthesis Report — SPM" \
  "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_SPM.pdf" \
  "data/IPCC_AR6_SYR_SPM.pdf"

echo "Optional: Full Synthesis Report (~220 MB). Download? [y/N]"
read -r ans
if [[ "$ans" =~ ^[Yy]$ ]]; then
  download \
    "AR6 Synthesis Report — Full Volume" \
    "https://www.ipcc.ch/report/ar6/syr/downloads/report/IPCC_AR6_SYR_FullVolume.pdf" \
    "data/IPCC_AR6_SYR_FullVolume.pdf"
fi

echo "Done. Files in data/:"
ls -lh data/*.pdf 2>/dev/null || echo "(none yet)"
