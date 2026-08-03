import logging
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dspy

from rag_dspy.app.dspy_modules.answer_generator import AnswerGenerator, GenerateAnswer

logger = logging.getLogger(__name__)


class AnswerGenerationMetric:
    @staticmethod
    def _normalize_text(value: str) -> str:
        normalized = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())
        return " ".join(normalized.split())

    def __call__(self, example: dspy.Example, pred: GenerateAnswer, trace=None) -> bool:
        if not pred.answer:
            return False

        expected = self._normalize_text(example.answer)
        actual = self._normalize_text(pred.answer)

        if not expected or not actual:
            return False

        if expected == actual:
            return True

        if expected in actual or actual in expected:
            return True

        expected_tokens = set(expected.split())
        actual_tokens = set(actual.split())
        if not expected_tokens or not actual_tokens:
            return False

        overlap = len(expected_tokens & actual_tokens) / len(expected_tokens | actual_tokens)
        return overlap >= 0.8


class OptimizedAnswerGenerator(dspy.Module):
    def __init__(self, base_module: Optional[dspy.Module] = None):
        super().__init__()
        self.base_module = base_module or AnswerGenerator()

    def forward(self, context: str, question: str) -> GenerateAnswer:
        return self.base_module.forward(context, question)


def build_default_examples() -> List[dspy.Example]:
    return [
        dspy.Example(
            context="The refund policy allows returns within 30 days.",
            question="What is the refund policy?",
            answer="Refunds are allowed within 30 days.",
        ).with_inputs("context", "question"),
        dspy.Example(
            context="The support team is available Monday to Friday from 9am to 5pm.",
            question="When is support available?",
            answer="Support is available Monday to Friday from 9am to 5pm.",
        ).with_inputs("context", "question"),
    ]


def evaluate_answer_generator(examples: List[dspy.Example], module: dspy.Module) -> Dict[str, Any]:
    logger.info("Evaluating %s examples", len(examples))
    metric = AnswerGenerationMetric()
    evaluator = dspy.Evaluate(
        devset=examples,
        metric=metric,
        num_threads=1,
        display_progress=False,
        max_errors=3,
    )
    score = evaluator(module)
    llm_configured = bool(getattr(dspy.settings, "lm", None))
    return {
        "score": float(score),
        "num_examples": len(examples),
        "optimized": False,
        "metric": "normalized_token_overlap",
        "llm_configured": llm_configured,
        "optimization_applied": False,
        "optimization_reason": "Evaluation only; no optimization run.",
    }


def optimize_answer_generator(examples: List[dspy.Example], module: dspy.Module) -> Tuple[dspy.Module, Dict[str, Any]]:
    logger.info("Optimizing with %s examples", len(examples))
    llm_configured = bool(getattr(dspy.settings, "lm", None))

    if not llm_configured:
        logger.warning("No DSPy LM is configured; skipping real optimization and keeping the deterministic module")
        evaluation_result = evaluate_answer_generator(examples, module)
        evaluation_result["optimized"] = True
        evaluation_result["optimization_applied"] = False
        evaluation_result["optimization_reason"] = "No DSPy LM is configured, so optimization was skipped."
        module_path = Path("data/optimized_answer_generator.pkl")
        module_path.parent.mkdir(parents=True, exist_ok=True)
        with module_path.open("wb") as handle:
            pickle.dump(module, handle)
        evaluation_result["module_path"] = str(module_path)
        return module, evaluation_result

    optimizer = dspy.teleprompt.BootstrapFewShot(
        metric=AnswerGenerationMetric(),
        max_bootstrapped_demos=2,
        max_labeled_demos=2,
    )
    optimized_module = optimizer.compile(module, trainset=examples)
    evaluation_result = evaluate_answer_generator(examples, optimized_module)
    evaluation_result["optimized"] = True
    evaluation_result["optimization_applied"] = True
    evaluation_result["optimization_reason"] = "BootstrapFewShot compiled with the provided examples."
    module_path = Path("data/optimized_answer_generator.pkl")
    module_path.parent.mkdir(parents=True, exist_ok=True)
    with module_path.open("wb") as handle:
        pickle.dump(optimized_module, handle)
    evaluation_result["module_path"] = str(module_path)
    return optimized_module, evaluation_result
