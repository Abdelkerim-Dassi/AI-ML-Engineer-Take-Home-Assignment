from llm_model import DomainNameLLM
from evaluation_framework import EvaluationFramework
import json

def evaluate_improved_model():
    # Load the synthetic dataset
    try:
        with open("synthetic_dataset.json", "r") as f:
            dataset = json.load(f)
    except FileNotFoundError:
        print("synthetic_dataset.json not found. Please run generate_dataset.py first.")
        return

    # Use a smaller subset of the dataset for faster evaluation during development
    subset_dataset = dataset[:10]  # Evaluate only the first 10 data points

    # Initialize the improved model
    improved_model = DomainNameLLM(model_name="improved_llm_v2")
    improved_model.load_model("./models/improved_llm_v2.pth")

    # Initialize the evaluation framework
    eval_framework = EvaluationFramework()

    # Evaluate the improved model
    print("\nStarting evaluation of the improved model...")
    evaluation_results = eval_framework.evaluate_model(improved_model, subset_dataset, model_version="v2")

    # Save the evaluation results
    eval_framework.save_results("improved_evaluation_results.json")

    print("\nImproved model evaluation complete. Results saved to improved_evaluation_results.json")

if __name__ == "__main__":
    evaluate_improved_model()

