"""Command-line interface for CSV analysis, plotting, ML training, and prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analysis import analyze_dataframe, generate_sample_dataset, load_csv
from .modeling import predict_dataframe, train_and_evaluate
from .plotting import generate_all_plots


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="csv-ml-analyzer",
        description="Analisa um CSV, gera graficos estatisticos e treina um modelo de ML para previsoes.",
    )
    parser.add_argument("--csv", type=Path, help="Caminho para o arquivo CSV de entrada.")
    parser.add_argument("--target", type=str, default="preco_brl", help="Nome da coluna alvo.")
    parser.add_argument(
        "--task",
        choices=["auto", "regression", "classification"],
        default="auto",
        help="Tipo de tarefa de ML (padrao: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Diretorio para salvar relatorio JSON, graficos PNG e modelo treinado.",
    )
    parser.add_argument(
        "--predict-csv",
        type=Path,
        default=None,
        help="CSV opcional com novos registros para gerar previsoes.",
    )
    parser.add_argument(
        "--generate-sample",
        action="store_true",
        help="Gera um CSV sintetico de exemplo em data/sample_housing.csv e executa o pipeline nele.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    csv_path: Path | None = args.csv
    if args.generate_sample:
        csv_path = csv_path or Path("data/sample_housing.csv")
        generate_sample_dataset(csv_path)
    elif csv_path is None:
        parser.error("Informe --csv <caminho> ou use --generate-sample.")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_csv(csv_path)
    summary = analyze_dataframe(df, target=args.target)
    training = train_and_evaluate(
        df,
        target=args.target,
        task_type=args.task,
        model_output_path=output_dir / "best_model.joblib",
    )
    plots = generate_all_plots(df, training, output_dir / "plots")

    predictions_path: Path | None = None
    if args.predict_csv is not None:
        new_df = load_csv(args.predict_csv)
        preds_df = predict_dataframe(training.pipeline, new_df, training.feature_columns)
        predictions_path = output_dir / "predictions.csv"
        preds_df.to_csv(predictions_path, index=False)
    else:
        # Demonstrate prediction on the first 5 feature rows as a quick sanity preview
        sample_features = df[training.feature_columns].head(5)
        preds_df = predict_dataframe(training.pipeline, sample_features, training.feature_columns)
        predictions_path = output_dir / "sample_predictions.csv"
        preds_df.to_csv(predictions_path, index=False)

    report = {
        "input_csv": str(csv_path),
        "analysis": summary.to_dict(),
        "modeling": training.summary_dict(),
        "plots": {k: str(v) for k, v in plots.items()},
        "model_path": str(output_dir / "best_model.joblib"),
        "predictions_path": str(predictions_path),
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Dataset: {summary.n_rows} linhas x {summary.n_columns} colunas")
    print(f"Melhor modelo ({training.task_type}): {training.best_model_name}")
    print(f"Metricas em teste: {training.test_metrics}")
    print(f"Relatorio salvo em: {report_path}")
    print(f"Graficos gerados: {', '.join(str(p) for p in plots.values())}")
    print(f"Previsoes salvas em: {predictions_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
