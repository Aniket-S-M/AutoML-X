
from automl.config.settings import load_settings
from automl.engine import run_automl


def main():
    print("\n========== AUTOML PIPELINE ==========\n")

    settings = load_settings()
    result = run_automl(settings)

    print("========== AUTOML PIPELINE ==========")
    print("Source:", result.validation.metadata.source_path or "in-memory DataFrame")
    print("Task:", settings.training.task_type)
    print("Rows:", result.validation.metadata.row_count)
    print("Columns:", result.validation.metadata.column_count)
    print("Validation warnings:", result.validation.warnings)
    print("Train:", result.preprocessing.X_train.shape)
    print("Validation:", result.preprocessing.X_validation.shape)
    print("Test:", result.preprocessing.X_test.shape)

    print("\n========== VALIDATION RESULTS ==========")
    for name, metrics in result.training.validation_results.items():
        print(f"\n{name}")
        for metric, value in metrics.as_dict().items():
            print(f"  {metric}: {value:.4f}")

    print("\nSelected model:", result.training.best_model_name)

    print("\n========== TEST RESULTS ==========")
    for metric, value in result.training.test_metrics.as_dict().items():
        print(f"{metric}: {value:.4f}")

    print("\n========== PIPELINE COMPLETED ==========\n")


if __name__ == "__main__":
    main()
