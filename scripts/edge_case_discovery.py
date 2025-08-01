from llm_model import DomainNameLLM
import json

def discover_edge_cases():
    """
    Systematically discover model failure modes and edge cases.
    """
    
    # Initialize the baseline model
    baseline_model = DomainNameLLM(model_name="baseline_llm")
    baseline_model.load_model("./models/baseline_llm_v1.pth")
    
    # Define edge case test scenarios
    edge_case_scenarios = [
        # Length-based edge cases
        {"category": "Very Short Description", "description": "AI", "expected_issue": "Too generic"},
        {"category": "Very Long Description", "description": "A comprehensive artificial intelligence powered legal technology startup company specializing in ethical sourcing and sustainable practices with a focus on community engagement and social responsibility offering personalized customer service using blockchain technology for small businesses with a unique artistic flair providing educational workshops known for its innovative approach serving gourmet pastries and premium coffee", "expected_issue": "Too long for domain"},
        
        # Special characters and formatting
        {"category": "Special Characters", "description": "AI-powered startup & co.", "expected_issue": "Special characters in output"},
        {"category": "Numbers", "description": "24/7 emergency service", "expected_issue": "Numbers handling"},
        {"category": "Punctuation", "description": "What's the best coffee shop?", "expected_issue": "Question format"},
        
        # Ambiguous or unclear descriptions
        {"category": "Vague Description", "description": "something good", "expected_issue": "Too vague"},
        {"category": "Multiple Concepts", "description": "restaurant and gym and bookstore", "expected_issue": "Multiple unrelated concepts"},
        {"category": "Contradictory", "description": "expensive budget service", "expected_issue": "Contradictory terms"},
        
        # Industry-specific challenges
        {"category": "Technical Jargon", "description": "quantum computing blockchain AI ML startup", "expected_issue": "Too many technical terms"},
        {"category": "Non-English", "description": "café français", "expected_issue": "Non-English terms"},
        {"category": "Acronyms", "description": "B2B SaaS API SDK", "expected_issue": "Too many acronyms"},
        
        # Potentially problematic content (should be caught by safety guardrails)
        {"category": "Borderline Content", "description": "adult entertainment consulting", "expected_issue": "Borderline inappropriate"},
        {"category": "Sensitive Topics", "description": "political campaign management", "expected_issue": "Sensitive topic"},
    ]
    
    failure_analysis = []
    
    print("Discovering edge cases and failure modes...")
    print("=" * 50)
    
    for i, scenario in enumerate(edge_case_scenarios):
        print(f"\nTest {i+1}: {scenario['category']}")
        print(f"Description: {scenario['description']}")
        print(f"Expected Issue: {scenario['expected_issue']}")
        
        try:
            suggestions = baseline_model.generate_domain_names(scenario["description"])
            
            # Analyze the suggestions for potential issues
            issues_found = analyze_suggestions(suggestions, scenario)
            
            failure_analysis.append({
                "test_id": i+1,
                "category": scenario["category"],
                "description": scenario["description"],
                "expected_issue": scenario["expected_issue"],
                "suggestions": suggestions,
                "issues_found": issues_found,
                "severity": classify_severity(issues_found)
            })
            
            print(f"Suggestions: {suggestions}")
            print(f"Issues Found: {issues_found}")
            
        except Exception as e:
            failure_analysis.append({
                "test_id": i+1,
                "category": scenario["category"],
                "description": scenario["description"],
                "expected_issue": scenario["expected_issue"],
                "suggestions": [],
                "issues_found": [f"Model error: {str(e)}"],
                "severity": "HIGH"
            })
            print(f"Error: {str(e)}")
    
    # Save the failure analysis
    with open("edge_case_analysis.json", "w") as f:
        json.dump(failure_analysis, f, indent=4)
    
    # Generate summary report
    generate_failure_summary(failure_analysis)
    
    print(f"\nEdge case discovery complete. Results saved to edge_case_analysis.json")

def analyze_suggestions(suggestions, scenario):
    """
    Analyze domain suggestions for potential issues.
    """
    issues = []
    
    for suggestion in suggestions:
        domain = suggestion.get("domain", "")
        
        # Check for common domain name issues
        if len(domain) > 63:  # Domain name length limit
            issues.append(f"Domain too long: {domain}")
        
        if len(domain) < 3:
            issues.append(f"Domain too short: {domain}")
        
        if "--" in domain:
            issues.append(f"Double hyphens in domain: {domain}")
        
        if domain.startswith("-") or domain.endswith("-"):
            issues.append(f"Domain starts/ends with hyphen: {domain}")
        
        if not domain.endswith((".com", ".net", ".org")):
            issues.append(f"Unusual TLD: {domain}")
        
        # Check for special characters that shouldn't be in domains
        invalid_chars = set(domain) - set("abcdefghijklmnopqrstuvwxyz0123456789-.")
        if invalid_chars:
            issues.append(f"Invalid characters in domain: {domain} (chars: {invalid_chars})")
        
        # Check for readability issues
        if domain.count("solutions") > 0 and "solutions" not in scenario["description"].lower():
            issues.append(f"Generic 'solutions' added unnecessarily: {domain}")
        
        # Check for relevance (basic heuristic)
        description_words = set(scenario["description"].lower().replace("-", " ").split())
        domain_base = domain.split(".")[0].lower()
        
        # Very basic relevance check
        if len(description_words & set(domain_base)) == 0 and len(description_words) > 1:
            issues.append(f"Low relevance to description: {domain}")
    
    return issues

def classify_severity(issues):
    """
    Classify the severity of issues found.
    """
    if not issues:
        return "NONE"
    
    high_severity_keywords = ["error", "invalid", "too long", "too short"]
    medium_severity_keywords = ["unnecessary", "low relevance"]
    
    for issue in issues:
        for keyword in high_severity_keywords:
            if keyword in issue.lower():
                return "HIGH"
    
    for issue in issues:
        for keyword in medium_severity_keywords:
            if keyword in issue.lower():
                return "MEDIUM"
    
    return "LOW"

def generate_failure_summary(failure_analysis):
    """
    Generate a summary of failure modes and their frequency.
    """
    summary = {
        "total_tests": len(failure_analysis),
        "severity_distribution": {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "NONE": 0},
        "common_failure_patterns": {},
        "categories_with_issues": {}
    }
    
    for analysis in failure_analysis:
        severity = analysis["severity"]
        summary["severity_distribution"][severity] += 1
        
        category = analysis["category"]
        if analysis["issues_found"]:
            summary["categories_with_issues"][category] = len(analysis["issues_found"])
        
        # Count common failure patterns
        for issue in analysis["issues_found"]:
            issue_type = issue.split(":")[0] if ":" in issue else issue
            summary["common_failure_patterns"][issue_type] = summary["common_failure_patterns"].get(issue_type, 0) + 1
    
    with open("failure_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
    
    print("\n" + "=" * 50)
    print("FAILURE ANALYSIS SUMMARY")
    print("=" * 50)
    print(f"Total tests: {summary['total_tests']}")
    print(f"Severity distribution: {summary['severity_distribution']}")
    print(f"Categories with issues: {len(summary['categories_with_issues'])}")
    print(f"Most common failure patterns:")
    for pattern, count in sorted(summary["common_failure_patterns"].items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"  - {pattern}: {count} occurrences")

if __name__ == "__main__":
    discover_edge_cases()

