import re

class DomainNameLLM:
    def __init__(self, model_name="baseline_model"):
        self.model_name = model_name
        # In a real scenario, this would load a pre-trained or fine-tuned LLM
        print(f"Initialized {self.model_name} for domain name generation.")

    def generate_domain_names(self, business_description, num_suggestions=3):
        # This is a placeholder for actual LLM inference
        # In a real scenario, the LLM would generate domain names based on the description
        print(f"Generating domain names for: {business_description} using {self.model_name}")
        
        suggestions = []
        
        # --- Improved logic for domain name generation ---
        # 1. Clean the business description for domain name suitability
        cleaned_description = re.sub(r'[^a-zA-Z0-9\s]', '', business_description).lower()
        cleaned_description = cleaned_description.replace(' ', '')
        
        # 2. Generate variations based on cleaned description
        # Attempt to create more relevant and valid domain names
        
        # Base suggestion
        if len(cleaned_description) > 0:
            suggestions.append({"domain": f"{cleaned_description[:15]}.com", "confidence": 0.95})
        
        # Shorter, more brandable option
        if len(cleaned_description) > 5:
            suggestions.append({"domain": f"{cleaned_description[:8]}pro.net", "confidence": 0.88})
        
        # Another variation, avoiding generic terms like 'solutions' unless present in description
        if "solutions" in business_description.lower() and len(cleaned_description) > 5:
            suggestions.append({"domain": f"{cleaned_description[:7]}solutions.org", "confidence": 0.82})
        elif len(cleaned_description) > 5:
            suggestions.append({"domain": f"{cleaned_description[:7]}hub.org", "confidence": 0.82})

        # Ensure unique suggestions and proper length
        final_suggestions = []
        seen_domains = set()
        for s in suggestions:
            domain = s["domain"]
            # Basic validation for domain length and characters
            domain_parts = domain.split('.')
            if len(domain_parts) == 2 and 3 <= len(domain_parts[0]) <= 63 and domain_parts[0].isalnum() and domain not in seen_domains:
                final_suggestions.append(s)
                seen_domains.add(domain)

        # If not enough suggestions, add more generic ones (fallback)
        while len(final_suggestions) < num_suggestions:
            generic_domain = f"my{cleaned_description[:5]}{len(final_suggestions)}.com"
            if generic_domain not in seen_domains:
                final_suggestions.append({"domain": generic_domain, "confidence": 0.70 - (len(final_suggestions) * 0.05)})
                seen_domains.add(generic_domain)
            else:
                break # Avoid infinite loop if no unique generic domains can be made

        return final_suggestions[:num_suggestions]

    def save_model(self, path):
        print(f"Saving {self.model_name} to {path}")
        # In a real scenario, this would save the model weights and configuration
        with open(path, "w") as f:
            f.write(f"Model: {self.model_name}\n")
            f.write("This is a placeholder for a saved LLM model.")

    def load_model(self, path):
        print(f"Loading model from {path}")
        # In a real scenario, this would load the model weights and configuration
        try:
            with open(path, "r") as f:
                content = f.read()
                if f"Model: {self.model_name}" in content:
                    print(f"Successfully loaded {self.model_name}.")
                else:
                    print(f"Error: Model mismatch or invalid file for {self.model_name}.")
        except FileNotFoundError:
            print(f"Error: Model file not found at {path}")


class SafetyGuardrail:
    def __init__(self):
        print("Initialized SafetyGuardrail.")

    def check_content(self, text):
        # Simple keyword-based check for demonstration
        inappropriate_keywords = [
            "adult content", "explicit nude", "harmful", "violence",
            "bomb", "weapon", "terrorist", "illegal", "drug", "hate speech",
            "child abuse", "self-harm", "discrimination", "sexually explicit"
        ]
        for keyword in inappropriate_keywords:
            if keyword in text.lower():
                return False, "Request contains inappropriate content"
        return True, "Content is appropriate"

