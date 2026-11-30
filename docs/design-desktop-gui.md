# Design da Interface Desktop — CSV ML Analyzer

**Data:** 2026-11-26  
**Status:** Validado via brainstorming (pronto para planejamento de implementação)

---

## 1. Resumo do Entendimento (Understanding Summary)

- **O que será construído:** Um aplicativo desktop nativo para Windows (janela própria, sem navegador) integrado ao pacote `csv-ml-analyzer`, estruturado em seleção/pré-visualização de CSV, painel de análises estatísticas configuráveis, aba interativa de gráficos (plots) e aba de Machine Learning & Previsões reaproveitando `modeling.py`.
- **Objetivo e público-alvo:** Permitir que usuários finais no Windows — inclusive pessoas que não utilizam linha de comando e não possuem Python instalado — carreguem arquivos CSV, executem análises estatísticas, explorem gráficos interativos e treinem/apliquem modelos de previsão localmente.
- **Escopo funcional:**
  1. **Seleção e Pré-visualização de CSV:** abertura de arquivo local, configuração de separador, separador decimal e codificação, geração/carga do dataset de exemplo (`sample_housing.csv`), visualização tabular e resumo de tipos/nulos.
  2. **Análises Estatísticas Configuráveis:** manutenção das análises existentes em `analysis.py` (resumo descritivo, ausentes, assimetria, curtose, Shapiro-Wilk, correlação com o alvo) somadas a opções selecionáveis de dispersão/variabilidade (variância, desvio padrão, amplitude, IQR, coeficiente de variação), resumo categórico (contagem, únicos, moda, frequências), detecção de outliers (IQR e Z-score), matriz de correlação completa (Pearson, Spearman, Kendall), regressão linear estatística ($R^2$, inclinação, intercepto, p-valor) e testes de hipótese (teste t, Mann-Whitney U, ANOVA, qui-quadrado).
  3. **Aba Interativa de Plots:** construtor de gráficos (histograma/KDE, boxplot, dispersão com linha de regressão, barras categóricas, heatmap de correlação e diagnóstico de ML) com seleção de eixos X/Y/grupo, zoom/pan nativos e exportação em PNG.
  4. **Aba de ML & Previsões:** seleção de coluna alvo, tipo de tarefa (`auto`, regressão ou classificação), `test_size` e `cv_folds`, treinamento e comparação por validação cruzada, métricas de teste, visualização do diagnóstico na aba Plots, carga de novos CSVs para predição e exportação do modelo (`.joblib`) e previsões (`.csv`).
- **Restrições-chave:**
  - Execução 100% local e offline no Windows.
  - Suporte confortável a CSVs pequenos e médios (até ~100 mil linhas / ~50 MB) sem congelar a interface.
  - Preservação da CLI existente (`src/csv_ml_analyzer/cli.py`) e dos testes automatizados atuais.
  - Distribuição standalone para Windows em pasta distribuível com executável `.exe` e dependências (`--onedir`).
- **Não-objetivos explícitos (Non-goals):**
  - Aplicação web ou servidor multi-usuário com autenticação.
  - Edição manual de células do CSV estilo planilha.
  - Conexão com bancos de dados externos ou APIs remotas.
  - Deep learning, AutoML avançado ou processamento distribuído para big data (>100 MB / milhões de linhas).

---

## 2. Premissas e Requisitos Não-Funcionais (Assumptions & NFRs)

- **Desempenho:** Análises estatísticas comuns em CSVs de até ~100 mil linhas devem concluir em poucos segundos; operações mais pesadas (carga de CSV, cálculos estatísticos extensos, treino de ML com validação cruzada e geração de PDF) executam em threads de fundo (`QThreadPool`) com indicador de progresso, mantendo a UI responsiva.
- **Escala:** Uso individual local (single-user), com datasets carregados em memória via `pandas` (até ~100 mil linhas / ~50 MB).
- **Segurança e Privacidade:** Operação 100% offline; nenhum dado de CSV, métrica ou modelo treinado sai da máquina do usuário.
- **Confiabilidade:** Erros de entrada ou limitações estatísticas (CSV malformado, separador incorreto, coluna constante, amostras insuficientes para Shapiro-Wilk/ANOVA/ML) são tratados graciosamente com mensagens claras na UI, sem encerrar o aplicativo nem corromper o estado atual.
- **Manutenção:** O núcleo científico (`analysis.py`, `modeling.py`, `plotting.py`, `reporting.py`) permanece em `src/csv_ml_analyzer/`, desacoplado da GUI e compartilhado entre CLI e aplicativo desktop, gerenciado com `uv` e com build `.exe` reproduzível.
- **Premissas funcionais confirmadas:**
  - O seletor de CSV suporta ajuste de separador (`,`, `;`, `\t`), separador decimal (`.` ou `,`) e codificação (`utf-8`, `latin-1`), além de preview e carregamento do dataset de exemplo.
  - Todas as análises originais de `analysis.py` continuam disponíveis de forma selecionável junto às novas opções.
  - Exportação suportada em **CSV** (tabelas/previsões), **JSON** (relatório estruturado), **PNG** (gráficos em 180 dpi), **HTML** (relatório autocontido) e **PDF** (relatório formatado em A4).
  - Empacotamento via **pasta distribuível com `.exe` + dependências** (`PyInstaller --onedir`).

---

## 3. Decision Log

| # | Decisão | Alternativas consideradas | Motivo da escolha |
|---|---|---|---|
| 1 | **App desktop nativo Windows** (janela própria, sem navegador) | Web local (`localhost`) / Web multi-usuário | Experiência direta em janela própria para uso local offline sem depender de navegador |
| 2 | **Empacotamento em pasta distribuível (`--onedir`)** | Execução apenas via `uv` / `.exe` único (`--onefile`) | Distribuição para usuários sem Python instalado com inicialização rápida (sem descompressão a cada abertura) |
| 3 | **Escopo em 4 abas incluindo ML & Previsões** | Apenas CSV + Estatística + Plots / Wrapper simples da CLI | Reaproveita `modeling.py` já existente e entrega fluxo analítico completo ponta a ponta |
| 4 | **Exportação em CSV, JSON, PNG, HTML e PDF** | Apenas CSV, JSON e PNG | Atende tanto reuso tabular/programático quanto entrega de relatórios compartilháveis prontos para leitura/impressão |
| 5 | **Stack GUI em PySide6 (Qt 6)** | CustomTkinter / PyWebView | Suporte nativo maduro a tabelas grandes (`QTableView`), threads, canvas Matplotlib embarcado, impressão PDF e licença LGPLv3 |
| 6 | **Refatorar `plotting.py` para builders OO de `matplotlib.figure.Figure`** | Manter `matplotlib.use("Agg")` global e gerar PNG temporário | Elimina conflito de backend entre CLI e GUI, reduz I/O em disco e habilita zoom/pan nativo via `NavigationToolbar2QT` |
| 7 | **Tabelas virtualizadas (`QTableView` + `QAbstractTableModel`) e `QThreadPool`** | Popular widgets de tabela linha a linha / chamadas síncronas na thread da UI | Evita cópia de até 100k linhas para memória de widgets e impede congelamento da janela durante cálculos e treino |
| 8 | **Fonte única HTML (`reporting.py`) → PDF via `QTextDocument` + `QPrinter`** | `WeasyPrint` / `ReportLab` ou `fpdf2` com layout separado | Reutiliza exatamente o mesmo gerador HTML para exportar `.html` e `.pdf`, sem DLLs externas extras no Windows |
| 9 | **PyInstaller `--onedir` excluindo módulos Qt não utilizados** | `--onefile` / Nuitka | Build previsível com `uv`, abertura instantânea e redução do tamanho da pasta removendo `QtWebEngine`, `QtQuick`, `Qt3D`, etc. |

---

## 4. Design Final

### 4.1 Arquitetura e Estrutura de Módulos

O projeto mantém uma fronteira estrita entre o **núcleo científico/exportação** (100% independente de GUI, reutilizado pela CLI e testável headless) e a **camada de interface desktop em PySide6**:

```text
src/csv_ml_analyzer/
├── __init__.py          # API pública do pacote
├── analysis.py          # Núcleo estatístico (API atual preservada + novas análises opcionais)
├── modeling.py          # Pipeline ML existente (reaproveitado por CLI e GUI)
├── plotting.py          # Builders OO de matplotlib.figure.Figure + exportação PNG
├── reporting.py         # Exportação unificada: CSV, JSON e HTML autocontido
├── cli.py               # CLI atual preservada sem quebras
└── gui/
    ├── __init__.py
    ├── __main__.py      # Entrypoint: uv run python -m csv_ml_analyzer.gui
    ├── app.py           # Inicialização QApplication, tema Fusion e launcher do .exe
    ├── main_window.py   # Janela principal, SessionState, cabeçalho e QStatusBar
    ├── models.py        # QAbstractTableModel virtualizado para pd.DataFrame
    ├── workers.py       # QRunnable/QThreadPool para carga CSV, estatística, treino ML e PDF
    ├── pdf_export.py    # Converte HTML de reporting.py para PDF A4 via QTextDocument + QPrinter
    └── tabs/
        ├── __init__.py
        ├── data_tab.py  # Aba 1: Seleção/configuração de CSV, preview tabular e resumo de colunas
        ├── stats_tab.py # Aba 2: Seleção/parâmetros de análises estatísticas e sub-abas de saída
        ├── plots_tab.py # Aba 3: Construtor interativo de plots + FigureCanvasQTAgg + Toolbar
        └── ml_tab.py    # Aba 4: Configuração de treino, métricas CV/teste, predição e exportação
packaging/
└── csv_ml_analyzer.spec # Receita PyInstaller (--onedir) para gerar pasta distribuível Windows
```

**Ajuste essencial em `plotting.py`:**
- Atualmente `plotting.py` chama `matplotlib.use("Agg")` no nível do módulo. Na refatoração, todas as funções de plotagem construirão instâncias de `matplotlib.figure.Figure` diretamente via API orientada a objetos (sem estado global de `pyplot`).
- Na CLI e exportações em disco, `FigureCanvasAgg(fig)` renderiza o PNG em `180 dpi`.
- Na GUI, o mesmo `Figure` é exibido em `FigureCanvasQTAgg(fig)` acoplado à `NavigationToolbar2QT`.

**Dependências previstas em `pyproject.toml`:**
- **Runtime:** adicionar `PySide6`.
- **Grupo `dev`:** adicionar `pyinstaller` e `pytest-qt`.

---

### 4.2 Componentes da Interface e Fluxo de Dados

**Estrutura da `MainWindow`:**
- **Cabeçalho compacto:** exibe arquivo carregado, dimensões (`linhas × colunas`) e ações rápidas (`Abrir CSV`, `Dataset de Exemplo`, `Exportar Relatório`).
- **Corpo central (`QTabWidget` com 4 abas):**
  1. **Dados (CSV):** seletor nativo de arquivo + controles de leitura (`separador`, `decimal`, `codificação`), botão de carregar dataset de exemplo (`sample_housing.csv`), visualização virtualizada (`QTableView` + `DataFrameTableModel`) e tabela resumida de colunas (nome, tipo inferido, contagem de nulos, valores únicos).
  2. **Análises Estatísticas:** painel esquerdo com checkboxes das análises desejadas e parâmetros contextuais (seleção de colunas, método de correlação, parâmetros de outliers, par X/Y de regressão, teste de hipótese e variáveis/grupos); botão `Executar`. Painel direito com sub-abas para as tabelas de resultado e botão `Exportar Tabela (CSV)`.
  3. **Plots:** painel esquerdo como construtor interativo (tipo de gráfico, coluna X, coluna Y, coluna de grupo/cor, opções como KDE, linha de regressão e top-N) + botões `Gerar Gráfico`, `Salvar PNG` e checkbox `Incluir no Relatório`. Painel direito com `FigureCanvasQTAgg` e `NavigationToolbar2QT` (zoom, pan, reset e salvar).
  4. **ML & Previsões:** seleção de coluna alvo, tarefa (`auto`, `regression`, `classification`), `test_size`, `cv_folds` e botão `Treinar`. Exibe ranking de validação cruzada, métricas no conjunto de teste, atalho para abrir o diagnóstico de modelo na aba Plots, além de carga de novo CSV para gerar/exportar previsões (`.csv`) e salvar o modelo treinado (`.joblib`).
- **Rodapé (`QStatusBar`):** mensagens de estado e barra de progresso para tarefas em execução.

**Estado Compartilhado e Concorrência:**
- Um objeto `SessionState` centralizado na `MainWindow` mantém o `DataFrame` ativo, metadados do CSV, dicionário de resultados estatísticos executados, lista de gráficos marcados para o relatório e o último `TrainingResult`.
- Ao carregar um novo CSV com sucesso, um sinal Qt atualiza todos os seletores de colunas nas 4 abas e limpa resultados/modelos desatualizados.
- Leitura de CSV, execução de análises estatísticas, treinamento/previsão ML e renderização de PDF executam em `QThreadPool` via `QRunnable` com sinais de conclusão e erro, evitando bloqueio da thread principal da UI.

---

### 4.3 Engine Estatística (`analysis.py`)

A função `analyze_dataframe(df, target=None)` e os dataclasses atuais (`DatasetSummary`, `NumericColumnStats`, `TargetCorrelation`) permanecem compatíveis. Novas funções independentes e dataclasses estruturados suportam execução sob demanda a partir da GUI (e futuro uso em relatórios):

1. **Estatística Descritiva, Dispersão e Variabilidade:**
   - Métricas existentes: contagem válida, ausentes, média, desvio padrão, mínimo, Q25, mediana, Q75, máximo, assimetria (`skewness`), curtose (`kurtosis`) e normalidade (`Shapiro-Wilk` para `3 <= n <= 5000` e `std > 0`).
   - Novas métricas de dispersão/variabilidade: **variância amostral**, **amplitude (`max - min`)**, **IQR (`Q75 - Q25`)** e **coeficiente de variação (`std / mean`, `None` quando `mean == 0`)**.
2. **Resumo de Colunas Categóricas:**
   - Contagem de válidos, quantidade de ausentes, valores únicos (`nunique`), moda, frequência e percentual da moda, além da distribuição das top-N categorias.
3. **Detecção de Outliers:**
   - **Método IQR:** multiplicador configurável (padrão `1.5`), informando limite inferior, limite superior, contagem e percentual de outliers por coluna numérica selecionada.
   - **Método Z-score:** limiar configurável (padrão `3.0`), informando contagem e percentual de outliers por coluna numérica (quando `std > 0`).
4. **Matriz de Correlação Completa e Correlação com Alvo:**
   - Matriz completa entre colunas numéricas com método selecionável: **Pearson**, **Spearman** ou **Kendall**, retornando matriz de coeficientes e matriz de p-valores.
   - Mantém a correlação ranqueada com a coluna alvo (`TargetCorrelation`).
5. **Regressão Linear Estatística ($X \to Y$):**
   - Via `scipy.stats.linregress` sobre pares válidos (`dropna`), retornando **$R^2$**, **inclinação (`slope`)**, **intercepto (`intercept`)**, **erro padrão (`stderr`)**, **p-valor** e `n` de observações válidas.
6. **Testes de Hipótese** ($\alpha$ configurável, padrão `0.05`):
   - **Teste t (Welch)** e **Mann-Whitney U:** comparação entre 2 grupos definidos por coluna categórica binária (ou seleção de 2 níveis) sobre variável numérica, ou comparação entre 2 colunas numéricas.
   - **ANOVA one-way (`f_oneway`):** comparação de variável numérica entre 3 ou mais grupos de uma coluna categórica.
   - **Qui-quadrado de independência (`chi2_contingency`):** associação entre 2 colunas categóricas, reportando estatística $\chi^2$, graus de liberdade, p-valor e conclusão objetiva face a $\alpha$.

---

### 4.4 Catálogo de Plots (`plotting.py`)

Todos os builders retornam um `matplotlib.figure.Figure` pronto para ser exibido na GUI ou salvo em PNG:

1. **Histograma / KDE:** para uma coluna numérica selecionada ou grade automática com todas as colunas numéricas (reaproveitando o layout atual com indicadores de média e mediana).
2. **Boxplot:** distribuição de uma coluna numérica (simples) ou comparada por categorias de uma coluna de agrupamento (top-N categorias).
3. **Dispersão (Scatter) com Linha de Regressão:** eixo X numérico vs. eixo Y numérico, agrupamento opcional por cor categórica e sobreposição opcional da reta de regressão linear exibindo equação e $R^2$ na legenda.
4. **Barras Categóricas:** contagem ou percentual das top-N categorias de uma coluna categórica.
5. **Heatmap de Correlação:** matriz anotada para Pearson, Spearman ou Kendall sobre colunas numéricas.
6. **Diagnóstico de ML:** painel Real vs. Previsto + Resíduos (regressão) ou Matriz de Confusão (classificação) a partir de `TrainingResult`.

---

### 4.5 Pipeline de Exportação (`reporting.py` + `gui/pdf_export.py`)

- **Exportação Tabular / Artefatos:**
  - Tabelas estatísticas individuais em **CSV**.
  - Previsões geradas na aba ML em **CSV**.
  - Modelo treinado em **`.joblib`**.
  - Resumo estruturado completo em **JSON** (`report.json`).
  - Gráficos individuais em **PNG** (`180 dpi`).
- **Relatório Unificado HTML e PDF (fonte única):**
  - `reporting.py` compõe um **HTML autocontido** com CSS conservador inline (compatível tanto com navegadores quanto com o motor `QTextDocument` do Qt), contendo metadados do dataset, resultados das análises estatísticas executadas, resumo/métricas do modelo ML (quando treinado) e os gráficos marcados para o relatório embutidos em base64 (`data:image/png;base64,...`).
  - **Exportação HTML:** grava diretamente o documento gerado em disco.
  - **Exportação PDF (`gui/pdf_export.py`):** carrega exatamente o mesmo HTML em `QTextDocument` e imprime em formato A4 via `QPrinter(QPrinter.PrinterMode.HighResolution)` com `OutputFormat.PdfFormat`, garantindo geração 100% offline sem bibliotecas externas pesadas.

---

### 4.6 Tratamento de Erros e Casos de Borda

- **Leitura de CSV:** erros de decodificação ou parsing capturados e apresentados com sugestão prática (testar outro separador `;`/`\t` ou encoding `latin-1`); arquivos vazios ou sem colunas válidas são rejeitados preservando o estado anterior carregado na sessão.
- **Estatística:**
  - Colunas constantes (`std == 0`) ou com `mean == 0` não geram exceção (`CV = None`, Z-score/Shapiro-Wilk marcados como não aplicáveis com justificativa).
  - Shapiro-Wilk aplica guarda explícita `3 <= n <= 5000`.
  - Testes de hipótese validam previamente número mínimo de observações por grupo e número mínimo de grupos distintos (2 para Teste t/Mann-Whitney, $\ge 2$ ou $\ge 3$ para ANOVA, tabela de contingência não degenerada para Qui-quadrado), exibindo mensagem explicativa clara antes de executar.
- **Plots:** colunas categóricas com alta cardinalidade são limitadas a top-N configurável; gráficos de dispersão/KDE em datasets maiores aplicam amostragem controlada opcional com aviso explícito no título para manter fluidez.
- **Threads e UI:** toda exceção em `QRunnable` é capturada e encaminhada via sinal Qt para `QMessageBox.warning`/`critical`, sempre restaurando cursor, barra de progresso e estado habilitado dos botões em bloco `finally`.

---

### 4.7 Empacotamento `.exe` (`--onedir`)

- Receita em `packaging/csv_ml_analyzer.spec` configurada no modo **`--onedir`**, com `console=False` (sem janela de terminal em segundo plano) e ponto de entrada em `src/csv_ml_analyzer/gui/__main__.py`.
- Exclusão explícita de submódulos Qt não utilizados (`QtWebEngine*`, `QtQuick*`, `QtQml*`, `Qt3D*`, `QtMultimedia*`, `QtBluetooth`, `QtSensors`, etc.) para reduzir tamanho da pasta distribuível e tempo de empacotamento.
- Inclusão explícita de hidden imports necessários de `scipy` / `sklearn` / `joblib` caso detectados na validação do bundle.
- Build reproduzível via `uv run pyinstaller packaging/csv_ml_analyzer.spec`, gerando `dist/csv-ml-analyzer/` contendo `csv-ml-analyzer.exe` e `_internal/`.
- Smoke test obrigatório executando o `.exe` gerado a partir de `dist/csv-ml-analyzer/` (ex.: com flag de verificação/inicialização headless ou inspeção de arranque limpo).

---

### 4.8 Estratégia de Testes

1. **Núcleo Científico e Reporting (headless, `pytest`):**
   - Preservar todos os testes existentes em `tests/test_pipeline.py` garantindo zero regressão na CLI e no pipeline ML.
   - Adicionar testes unitários para: dispersão/variabilidade (`var`, `amplitude`, `IQR`, `CV` inclusive `mean == 0`), resumo categórico, outliers (`IQR` e `Z-score`), matrizes de correlação (`pearson`, `spearman`, `kendall`), regressão linear ($R^2$, slope), testes de hipótese (Welch t, Mann-Whitney, ANOVA, Qui-quadrado e casos inválidos), builders OO de `Figure` em `plotting.py` e geração HTML/CSV/JSON em `reporting.py`.
2. **Camada GUI (`pytest-qt` com `QT_QPA_PLATFORM=offscreen`):**
   - Validar `DataFrameTableModel` (contagem de linhas/colunas, cabeçalhos, valores nulos).
   - Validar carregamento de CSV/exemplo, atualização de seletores entre abas, execução de análise estatística, renderização de gráfico no `FigureCanvasQTAgg` e exportação real de arquivo PDF verificando a assinatura mágica `%PDF-`.
3. **Empacotamento:**
   - Validar geração da pasta `dist/csv-ml-analyzer/` via PyInstaller `--onedir` e execução de smoke test do `.exe`.

---

## 5. Riscos Reconhecidos e Mitigações

| Risco | Impacto | Mitigação |
|---|---|---|
| **Hidden imports faltantes** de `scipy` ou `scikit-learn` no PyInstaller | `.exe` falha ao iniciar ou ao rodar modelo/teste estatístico | Manter arquivo `.spec` versionado com `collect-submodules`/hidden imports verificados e executar smoke test no `.exe` gerado |
| **Limitações de CSS no `QTextDocument`** ao renderizar PDF | Tabelas quebradas ou gráficos desalinhados no PDF exportado | Utilizar HTML/CSS conservador (tabelas HTML simples com largura controlada e PNGs base64 dimensionados) e validar em teste automatizado com `pytest-qt` |
| **Tamanho da pasta distribuível** (~200–350 MB esperado com Qt + stack científica) | Pacote mais pesado para download/cópia | Excluir módulos Qt não utilizados (`QtWebEngine`, `QtQuick`, `Qt3D`, etc.) no `.spec` e manter distribuição `--onedir` zipável |
| **Regressão na CLI ou API existente** ao refatorar `plotting.py` / `analysis.py` | Quebra de scripts ou testes existentes | Manter assinaturas públicas atuais em `analysis.py`, `modeling.py` e `cli.py`, validando com a suíte `tests/test_pipeline.py` intacta |
