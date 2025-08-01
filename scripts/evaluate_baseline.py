from llm_model import DomainNameLLM
from evaluation_framework import EvaluationFramework
import json

def evaluate_baseline_model():
    # Load the synthetic dataset
    try:
        with open("synthetic_dataset.json", "r") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print("synthetic_dataset.json not found. Please run generate_dataset.py first.")
        return

    # Use a smaller subset of the dataset for faster evaluation during development
    # In a real scenario, you would evaluate on the full dataset or a dedicated test set.
    subset_dataset = dataset[:10]  # Evaluate only the first 10 data points

    # Initialize the baseline model
    baseline_model = DomainNameLLM(model_name="baseline_llm")
    baseline_model.load_model("./models/baseline_llm_v1.pth")

    # Initialize the evaluation framework
    eval_framework = EvaluationFramework()

    # Evaluate the baseline model
    print("\nStarting evaluation of the baseline model...")
    evaluation_results = eval_framework.evaluate_model(baseline_model, subset_dataset, model_version="v1")

    # Save the evaluation results
    eval_framework.save_results("baseline_evaluation_results.json")

    print("\nBaseline model evaluation complete. Results saved to baseline_evaluation_results.json")

if __name__ == "__main__":
    evaluate_baseline_model()

