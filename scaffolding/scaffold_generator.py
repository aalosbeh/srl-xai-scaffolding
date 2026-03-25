"""
LLM-based scaffold generation with post-processing filters.

Generates just-in-time metacognitive coaching messages using a constrained
LLM pipeline (GPT-4o) with bounded prompt policies and non-manipulation
filtering.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import json
import argparse
import time
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, ScaffoldConfig
from scaffolding.prompt_templates import build_prompt, get_default_scaffold
from scaffolding.post_processing import validate_scaffold, filter_scaffold


try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not installed. Using default scaffolds.")


class ScaffoldGenerator:
    """Generates metacognitive scaffolds using a constrained LLM pipeline."""

    def __init__(self, config: ScaffoldConfig = None):
        self.config = config or ScaffoldConfig()
        self.client = None

        if OPENAI_AVAILABLE:
            api_key = os.environ.get("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
            else:
                print("Warning: OPENAI_API_KEY not set. Using default scaffolds.")

        self.generation_stats = {
            "total_generated": 0,
            "filter_rejections": 0,
            "retries": 0,
            "fallbacks_used": 0,
        }

    def generate_single_scaffold(
        self,
        breakdown_key: str,
        context: str,
        shap_context: str,
    ) -> Tuple[str, Dict]:
        """Generate a single scaffold for one breakdown detection.

        Args:
            breakdown_key: Breakdown category key (e.g., "B1_time_management").
            context: General context string.
            shap_context: SHAP-derived behavioral context.

        Returns:
            Tuple of (scaffold_text, metadata_dict).
        """
        self.generation_stats["total_generated"] += 1

        if self.client is None:
            return get_default_scaffold(breakdown_key), {
                "source": "default",
                "attempts": 0,
            }

        messages = build_prompt(breakdown_key, context, shap_context)

        for attempt in range(self.config.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.config.model_name,
                    messages=messages,
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )

                scaffold_text = response.choices[0].message.content.strip()

                # Apply post-processing filter
                is_valid, violations = validate_scaffold(
                    scaffold_text, self.config.banned_phrases
                )

                if is_valid:
                    filtered_text = filter_scaffold(scaffold_text)
                    return filtered_text, {
                        "source": "llm",
                        "model": self.config.model_name,
                        "attempts": attempt + 1,
                        "temperature": self.config.temperature,
                    }

                # Scaffold failed validation, retry with constraint reminder
                self.generation_stats["filter_rejections"] += 1
                self.generation_stats["retries"] += 1

                constraint_reminder = (
                    f"\n\nIMPORTANT: Your previous response contained "
                    f"the following violations: {', '.join(violations)}. "
                    f"Please regenerate without any social comparison, "
                    f"guilt, shame, or urgency-based language."
                )
                messages.append({
                    "role": "user",
                    "content": constraint_reminder
                })

            except Exception as e:
                print(f"  API error on attempt {attempt + 1}: {e}")
                time.sleep(1)

        # All retries exhausted, use default
        self.generation_stats["fallbacks_used"] += 1
        return get_default_scaffold(breakdown_key), {
            "source": "default_fallback",
            "attempts": self.config.max_retries,
        }

    def generate_batch(
        self,
        detections: List[Dict],
        contexts: List[Dict],
    ) -> List[Dict]:
        """Generate scaffolds for a batch of detected breakdowns.

        Args:
            detections: List of dicts with 'student_idx', 'breakdown_key',
                       and 'confidence'.
            contexts: List of SHAP-derived context dicts per student.

        Returns:
            List of scaffold result dicts.
        """
        results = []

        for det in tqdm(detections, desc="Generating scaffolds"):
            student_idx = det["student_idx"]
            breakdown_key = det["breakdown_key"]
            confidence = det.get("confidence", 0.0)

            # Get SHAP context for this student and breakdown
            student_contexts = contexts[student_idx] if student_idx < len(contexts) else {}
            breakdown_label = {
                "B1_time_management": "B1: Poor Time Management",
                "B2_cramming": "B2: Assessment Cramming",
                "B3_monitoring": "B3: Weak Metacognitive Monitoring",
                "B4_persistence": "B4: Low Persistence After Errors",
                "B5_help_seeking": "B5: Insufficient Help-Seeking",
            }.get(breakdown_key, breakdown_key)

            shap_context = student_contexts.get(breakdown_label, "No specific context available.")
            context = f"Breakdown detected with {confidence:.2f} confidence."

            scaffold_text, metadata = self.generate_single_scaffold(
                breakdown_key, context, shap_context
            )

            results.append({
                "student_idx": student_idx,
                "breakdown_key": breakdown_key,
                "confidence": confidence,
                "scaffold_text": scaffold_text,
                "metadata": metadata,
            })

        return results

    def print_stats(self):
        """Print generation statistics."""
        stats = self.generation_stats
        total = stats["total_generated"]
        if total == 0:
            print("No scaffolds generated.")
            return

        print("\nScaffold Generation Statistics:")
        print(f"  Total generated: {total}")
        print(f"  Filter rejections: {stats['filter_rejections']} "
              f"({stats['filter_rejections'] / total * 100:.1f}%)")
        print(f"  Retries: {stats['retries']}")
        print(f"  Fallbacks used: {stats['fallbacks_used']} "
              f"({stats['fallbacks_used'] / total * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Generate LLM-based metacognitive scaffolds."
    )
    parser.add_argument(
        "--explanations_dir", type=str, default="results/shap",
        help="Directory containing SHAP analysis outputs."
    )
    parser.add_argument(
        "--predictions_dir", type=str, default="results/predictions",
        help="Directory containing model predictions."
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/scaffolds",
        help="Directory to store generated scaffolds."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = get_config()

    # Load SHAP contexts
    contexts_path = os.path.join(args.explanations_dir, "student_contexts.json")
    if os.path.exists(contexts_path):
        with open(contexts_path, "r") as f:
            contexts = json.load(f)
    else:
        contexts = []
        print("Warning: No SHAP contexts found. Using empty contexts.")

    # Load predictions (or create sample detections)
    preds_path = os.path.join(args.predictions_dir, "detections.json")
    if os.path.exists(preds_path):
        with open(preds_path, "r") as f:
            detections = json.load(f)
    else:
        print("No predictions file found. Creating sample detections.")
        detections = []
        breakdown_keys = [
            "B1_time_management", "B2_cramming", "B3_monitoring",
            "B4_persistence", "B5_help_seeking"
        ]
        for i in range(min(len(contexts), 120)):
            for key in breakdown_keys:
                detections.append({
                    "student_idx": i,
                    "breakdown_key": key,
                    "confidence": 0.85,
                })

    # Generate scaffolds
    generator = ScaffoldGenerator(config.scaffold)
    results = generator.generate_batch(detections, contexts)

    # Save results
    output_path = os.path.join(args.output_dir, "scaffolds.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    generator.print_stats()
    print(f"\nScaffolds saved to {output_path}")


if __name__ == "__main__":
    main()
