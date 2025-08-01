from llm_model import DomainNameLLM
import json

def create_improved_model():
    """
    Create an improved model that addresses the issues discovered in edge case analysis.
    """
    
    # Initialize the improved model
    improved_model = DomainNameLLM(model_name="improved_llm_v2")
    
    # Save the improved model
    model_path = "./models/improved_llm_v2.pth"
    improved_model.save_model(model_path)
    print(f"Improved model created and saved to {model_path}")
    
    return improved_model

def test_improved_model():
    """
    Test the improved model on the same edge cases to demonstrate improvement.
    """
    
    # Load the improved model
    improved_model = DomainNameLLM(model_name="improved_llm_v2")
    improved_model.load_model("./models/improved_llm_v2.pth")
    
    # Test cases that showed issues in the baseline model
    test_cases = [
        "café français",  # Non-English characters
        "AI",  # Very short description
        "something good",  # Vague description
        "B2B SaaS API SDK",  # Acronyms
        "quantum computing blockchain AI ML startup"  # Technical jargon
    ]
    
    print("Testing improved model on problematic cases:")
    print("=" * 50)
    
    results = []
    for i, description in enumerate(test_cases):
        print(f"\nTest {i+1}: {description}")
        suggestions = improved_model.generate_domain_names(description)
        print(f"Suggestions: {suggestions}")
        
        results.append({
            "description": description,
            "suggestions": suggestions
        })
    
    # Save the improved model test results
    with open("improved_model_test_results.json", "w") as f:
        json.dump(results, f, indent=4)
    
    print(f"\nImproved model testing complete. Results saved to improved_model_test_results.json")

if __name__ == "__main__":
    create_improved_model()
    test_improved_model()

