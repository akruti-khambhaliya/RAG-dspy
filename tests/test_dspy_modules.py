import dspy

from rag_dspy.app.dspy_modules.answer_generator import AnswerGenerator, GenerateAnswer
from rag_dspy.app.dspy_modules.answer_verifier import AnswerVerifier, VerifyAnswer
from rag_dspy.app.dspy_modules.query_rewriter import QueryRewriter, RewriteQuery
from rag_dspy.app.evaluation.dspy_evaluation import AnswerGenerationMetric


def test_query_rewriter_returns_search_query():
    rewriter = QueryRewriter()
    result = rewriter.predict(question="How do I get a refund?")
    assert "refund" in result.search_query


def test_answer_generator_returns_answer():
    generator = AnswerGenerator()
    result = generator.predict(context="refund policy is available.", question="What is the refund policy?")
    assert "refund policy" in result.answer.lower()


def test_answer_verifier_supported():
    verifier = AnswerVerifier()
    result = verifier.predict(question="What is refund?", context="refund policy details", answer="refund policy details")
    assert result.supported is True


def test_answer_verifier_unsupported():
    verifier = AnswerVerifier()
    result = verifier.predict(question="What is refund?", context="", answer="refund policy details")
    assert result.supported is False


def test_answer_generation_metric_ignores_punctuation_and_extra_whitespace():
    metric = AnswerGenerationMetric()
    example = dspy.Example(answer="Refunds are allowed within 30 days.").with_inputs("context", "question")
    prediction = GenerateAnswer(context="context", question="question", answer="refunds allowed within 30 days")

    assert metric(example, prediction) is True
