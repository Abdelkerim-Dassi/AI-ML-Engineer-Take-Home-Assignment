from evaluation_framework import EvaluationFramework
import json

def compare_models():
    eval_framework = EvaluationFramework()
    
    # Load baseline model evaluation results
    eval_framework.load_results("baseline_evaluation_results.json")
    
    # Load improved model evaluation results
    eval_framework.load_results("improved_evaluation_results.json")
    
    # Compare models
    comparison = eval_framework.compare_models(model_versions=["v1", "v2"])
    
    with open("model_comparison_results.json", "w") as f:
        json.dump(comparison, f, indent=4)
        
    print("\nModel comparison complete. Results saved to model_comparison_results.json")
    print("\nComparison Summary:")
    print(json.dumps(comparison, indent=4))

if __name__ == "__main__":
    compare_models()

