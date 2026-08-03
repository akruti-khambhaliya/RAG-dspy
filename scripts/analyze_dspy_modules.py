from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_dspy.app.dspy_modules.answer_generator import AnswerGenerator
from rag_dspy.app.dspy_modules.answer_verifier import AnswerVerifier
from rag_dspy.app.dspy_modules.query_rewriter import QueryRewriter


def describe_signature(signature: Any) -> dict[str, Any]:
    """Return a simple dict view of a DSPy signature-like object."""
    data = {}
    for key in getattr(signature, "__dict__", {}):
        if not key.startswith("_"):
            data[key] = getattr(signature, key)
    return data


def trace_module(label: str, module: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
    print(f"\n=== {label} ===")
    print("Input:")
    print(f"  args={args}")
    print(f"  kwargs={kwargs}")

    result = getattr(module, method_name)(*args, **kwargs)

    print("Output:")
    print(f"  {describe_signature(result)}")
    return result


def analyze_question(question: str, context: str) -> None:
    rewriter = QueryRewriter()
    generator = AnswerGenerator()
    verifier = AnswerVerifier()

    rewrite_result = trace_module("Query Rewriter", rewriter, "predict", question=question)
    search_query = rewrite_result.search_query or question

    print("\n=== Retrieval-style context ===")
    print(f"Search query used for retrieval: {search_query}")
    print(f"Retrieved context snippet: {context[:200]}")

    answer_result = trace_module(
        "Answer Generator",
        generator,
        "predict",
        context=context,
        question=question,
    )

    verify_result = trace_module(
        "Answer Verifier",
        verifier,
        "predict",
        question=question,
        context=context,
        answer=answer_result.answer,
    )

    print("\n=== Summary ===")
    print(f"Question: {question}")
    print(f"Search query: {search_query}")
    print(f"Generated answer: {answer_result.answer}")
    print(f"Verification supported: {verify_result.supported}")
    print(f"Explanation: {verify_result.explanation}")


if __name__ == "__main__":
    sample_question = "How do I get a refund?"
    sample_context = (
        "Refunds are allowed within 30 days of purchase. "
        "Customers must provide the order number and proof of purchase."
    )
    analyze_question(sample_question, sample_context)
