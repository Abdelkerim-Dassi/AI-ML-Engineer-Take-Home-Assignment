import json
import openai
import os
from typing import List, Dict, Any


class LLMJudge:
    def __init__(self, model="gemini-2.5-flash"):
        self.model = model
        self.client = openai.OpenAI()
        print(f"Initialized LLM Judge with model: {self.model}")

    def evaluate_domain_suggestions(self, business_description: str, domain_suggestions: List[Dict]) -> Dict[str, Any]:
        """
        Evaluate domain name suggestions using LLM-as-a-Judge approach.
        """
        prompt = f"""
        You are an expert domain name evaluator. Please evaluate the following domain name suggestions for a business.

        Business Description: {business_description}

        Domain Suggestions:
        {json.dumps(domain_suggestions, indent=2)}

        Please evaluate each domain suggestion on the following criteria (scale 1-10):
        1. Relevance: How well does the domain relate to the business description?
        2. Memorability: How easy is it to remember and type?
        3. Brandability: How suitable is it for branding purposes?
        4. Availability: How likely is it to be available (based on common patterns)?
        5. Overall Quality: Overall assessment of the domain name

        Provide your response in the following JSON format:
        {{
            "evaluations": [
                {{
                    "domain": "example.com",
                    "relevance": 8,
                    "memorability": 7,
                    "brandability": 9,
                    "availability": 6,
                    "overall_quality": 7.5,
                    "reasoning": "Brief explanation of the scores"
                }}
            ],
            "overall_assessment": "Brief overall assessment of all suggestions"
        }}
        """

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            
            evaluation_text = response.choices[0].message.content
            # Attempt to extract JSON from a markdown code block if present
            if evaluation_text.startswith("```json") and evaluation_text.endswith("```"):
                evaluation_text = evaluation_text[len("```json\n"): -len("\n```")]

            try:
                evaluation = json.loads(evaluation_text)
                return evaluation
            except json.JSONDecodeError:
                # If JSON parsing fails, return a structured error
                return {
                    "error": "Failed to parse evaluation response",
                    "raw_response": evaluation_text
                }
        except Exception as e:
            return {
                "error": f"API call failed: {str(e)}",
                "raw_response": None
            }

    def batch_evaluate(self, test_cases: List[Dict]) -> List[Dict]:
        """
        Evaluate multiple test cases in batch.
        """
        results = []
        for i, test_case in enumerate(test_cases):
            print(f"Evaluating test case {i+1}/{len(test_cases)}")
            business_desc = test_case["business_description"]
            suggestions = test_case.get("suggestions", [])
            
            evaluation = self.evaluate_domain_suggestions(business_desc, suggestions)
            
            result = {
                "test_case": test_case,
                "evaluation": evaluation
            }
            results.append(result)
        
        return results


class EvaluationFramework:
    def __init__(self, judge_model="gemini-2.5-flash"):
        self.judge = LLMJudge(judge_model)
        self.results_history = []

    def evaluate_model(self, model, test_dataset: List[Dict], model_version: str = "v1") -> Dict[str, Any]:
        """
        Comprehensive evaluation of a domain name generation model.
        """
        print(f"Starting evaluation of {model.model_name} (version: {model_version})")
        
        # Generate suggestions for each test case
        test_cases_with_suggestions = []
        for test_case in test_dataset:
            business_desc = test_case["business_description"]
            suggestions = model.generate_domain_names(business_desc)
            
            test_case_with_suggestions = {
                "business_description": business_desc,
                "suggestions": suggestions,
                "expected_domains": test_case.get("expected_domains", [])
            }
            test_cases_with_suggestions.append(test_case_with_suggestions)
        
        # Evaluate using LLM Judge
        evaluations = self.judge.batch_evaluate(test_cases_with_suggestions)
        
        # Calculate aggregate metrics
        aggregate_metrics = self._calculate_aggregate_metrics(evaluations)
        
        evaluation_result = {
            "model_name": model.model_name,
            "model_version": model_version,
            "aggregate_metrics": aggregate_metrics,
            "detailed_evaluations": evaluations,
            "test_cases_count": len(test_dataset)
        }
        
        self.results_history.append(evaluation_result)
        return evaluation_result

    def _calculate_aggregate_metrics(self, evaluations: List[Dict]) -> Dict[str, float]:
        """
        Calculate aggregate metrics from individual evaluations.
        """
        metrics = {
            "avg_relevance": 0,
            "avg_memorability": 0,
            "avg_brandability": 0,
            "avg_availability": 0,
            "avg_overall_quality": 0,
            "successful_evaluations": 0
        }
        
        successful_count = 0
        for eval_result in evaluations:
            evaluation = eval_result.get("evaluation", {})
            if "evaluations" in evaluation and evaluation["evaluations"]:
                for domain_eval in evaluation["evaluations"]:
                    metrics["avg_relevance"] += domain_eval.get("relevance", 0)
                    metrics["avg_memorability"] += domain_eval.get("memorability", 0)
                    metrics["avg_brandability"] += domain_eval.get("brandability", 0)
                    metrics["avg_availability"] += domain_eval.get("availability", 0)
                    metrics["avg_overall_quality"] += domain_eval.get("overall_quality", 0)
                    successful_count += 1
        
        if successful_count > 0:
            for key in ["avg_relevance", "avg_memorability", "avg_brandability", "avg_availability", "avg_overall_quality"]:
                metrics[key] = metrics[key] / successful_count
        
        metrics["successful_evaluations"] = successful_count
        return metrics

    def compare_models(self, model_versions: List[str]) -> Dict[str, Any]:
        """
        Compare performance across different model versions.
        """
        if len(model_versions) < 2:
            return {"error": "Need at least 2 model versions to compare"}
        
        comparison_data = []
        for version in model_versions:
            version_results = [r for r in self.results_history if r["model_version"] == version]
            if version_results:
                latest_result = version_results[-1]  # Get the most recent result for this version
                comparison_data.append({
                    "version": version,
                    "metrics": latest_result["aggregate_metrics"]
                })
        
        return {
            "comparison_data": comparison_data,
            "improvement_analysis": self._analyze_improvements(comparison_data)
        }

    def _analyze_improvements(self, comparison_data: List[Dict]) -> Dict[str, Any]:
        """
        Analyze improvements between model versions.
        """
        if len(comparison_data) < 2:
            return {"error": "Need at least 2 versions to analyze improvements"}
        
        # Sort by version (assuming version format like v1, v2, etc.)
        sorted_data = sorted(comparison_data, key=lambda x: x["version"])
        
        improvements = {}
        for i in range(1, len(sorted_data)):
            current = sorted_data[i]["metrics"]
            previous = sorted_data[i-1]["metrics"]
            
            version_improvements = {}
            for metric in current:
                if metric in previous and isinstance(current[metric], (int, float)):
                    improvement = current[metric] - previous[metric]
                    improvement_pct = (improvement / previous[metric]) * 100 if previous[metric] != 0 else 0
                    version_improvements[metric] = {
                        "absolute_change": improvement,
                        "percentage_change": improvement_pct
                    }
            
            improvements["{}_to_{}".format(sorted_data[i-1]["version"], sorted_data[i]["version"])] = version_improvements
        
        return improvements

    def save_results(self, filepath: str):
        """
        Save evaluation results to a JSON file.
        """
        with open(filepath, "w") as f:
            json.dump(self.results_history, f, indent=4)
        print(f"Evaluation results saved to {filepath}")

    def load_results(self, filepath: str):
        """
        Load evaluation results from a JSON file.
        """
        try:
            with open(filepath, "r") as f:
                # Append to results_history instead of overwriting
                self.results_history.extend(json.load(f))
            print(f"Evaluation results loaded from {filepath}")
        except FileNotFoundError:
            print(f"File {filepath} not found. Starting with empty results history.")
        except json.JSONDecodeError:
            print(f"Error parsing {filepath}. Starting with empty results history.")

