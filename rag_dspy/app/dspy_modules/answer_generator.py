import logging

import dspy

logger = logging.getLogger(__name__)


class GenerateAnswer(dspy.Signature):
    context: str = dspy.InputField()
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(default="")


class AnswerGenerator(dspy.Module):
    def __init__(self) -> None:
        super().__init__()
        self.predictor = dspy.Predict(GenerateAnswer)

    def predict(self, context: str, question: str) -> GenerateAnswer:
        return self.forward(context, question)

    def forward(self, context: str, question: str) -> GenerateAnswer:
        signature = GenerateAnswer(context=context, question=question)

        if not question.strip():
            signature.answer = "No question provided."
            logger.info("Answer generation skipped because no question was provided")
            return signature

        if not context.strip():
            signature.answer = "I could not find any relevant information in the documents."
            logger.info("Answer generation skipped because no context was available")
            return signature

        lm = getattr(dspy.settings, "lm", None)
        if lm is None:
            signature.answer = context[:500]
            logger.info("Generated answer from %s characters of context using deterministic fallback", len(context))
            return signature

        try:
            prediction = self.predictor(context=context, question=question)
            answer_text = str(getattr(prediction, "answer", "") or "").strip()
            if answer_text:
                signature.answer = answer_text
                logger.info("Generated answer through DSPy predictor")
                return signature
        except Exception as error:
            logger.warning("DSPy predictor failed; falling back to deterministic context excerpt: %s", error)

        signature.answer = context[:500]
        logger.info("Generated answer from %s characters of context after predictor fallback", len(context))
        return signature
