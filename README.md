# CSV ML Analyzer

Programa em Python para análise exploratória/estatística de arquivos CSV, geração de gráficos estatísticos interativos e treinamento de modelos de machine learning para previsões, disponível via **Interface Desktop (Windows)** e **CLI**.

## Uso com `uv`

```bash
# Instalar dependências (inclui PySide6; adicione --group dev para testes e PyInstaller)
uv sync --group dev

# Abrir a interface desktop
uv run python -m csv_ml_analyzer.gui

# Executar CLI com dataset sintético de exemplo
uv run python -m csv_ml_analyzer.cli --generate-sample --output-dir outputs

# Executar CLI com seu próprio CSV
uv run python -m csv_ml_analyzer.cli --csv caminho/dados.csv --target coluna_alvo --output-dir outputs

# Gerar previsões para novos registros pela CLI
uv run python -m csv_ml_analyzer.cli --csv caminho/dados.csv --target coluna_alvo --predict-csv caminho/novos.csv --output-dir outputs

# Rodar todos os testes automatizados (headless)
$env:QT_QPA_PLATFORM="offscreen"; uv run pytest -v
```

## Gerar pasta distribuível `.exe` (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File packaging/build_exe.ps1
```

O pacote standalone será gerado em `dist\csv-ml-analyzer\` contendo `csv-ml-analyzer.exe` e suas dependências em `_internal\`.
