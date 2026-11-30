$ErrorActionPreference = "Stop"

Write-Host "Sincronizando dependencias..."
uv sync --group dev

Write-Host "Gerando pasta distribuivel (--onedir) via PyInstaller..."
uv run pyinstaller --noconfirm --clean packaging/csv_ml_analyzer.spec

$exePath = "dist\csv-ml-analyzer\csv-ml-analyzer.exe"
if (-not (Test-Path $exePath)) {
    throw "Executavel nao encontrado em $exePath"
}

Write-Host "Executando smoke test no executavel gerado..."
$env:QT_QPA_PLATFORM = "offscreen"
$proc = Start-Process -FilePath $exePath -ArgumentList "--smoke-test" -Wait -PassThru
if ($proc.ExitCode -ne 0) {
    throw "Smoke test do executavel falhou com codigo $($proc.ExitCode)"
}

Write-Host "Build e smoke test concluidos com sucesso: $exePath"
