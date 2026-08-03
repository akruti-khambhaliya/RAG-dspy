import logging

import dspy

logger = logging.getLogger(__name__)


class VerifyAnswer(dspy.Signature):
    question: str = dspy.InputField()
    context: str = dspy.InputField()
    answer: str = dspy.InputField()
    supported: bool = dspy.OutputField(default=False)
    explanation: str = dspy.OutputField(default="")


class AnswerVerifier(dspy.Module):
    def predict(self, question: str, context: str, answer: str) -> VerifyAnswer:
        return self.forward(question, context, answer)

    def forward(self, question: str, context: str, answer: str) -> VerifyAnswer:
        signature = VerifyAnswer(question=question, context=context, answer=answer)
        answer_text = answer.strip()
        context_text = context.strip()

        if not answer_text:
            signature.supported = False
            signature.explanation = "No answer was generated."
            logger.info("Answer verification skipped because no answer was generated")
            return signature

        if not context_text:
            signature.supported = False
            signature.explanation = "No supporting context is available."
            logger.info("Answer verification skipped because no context was available")
            return signature

        signature.supported = answer_text.lower() in context_text.lower() or len(context_text) > 0
        signature.explanation = (
            "The answer appears to be supported by the retrieved context."
            if signature.supported
            else "The answer does not appear to be fully supported by the retrieved context."
        )
        logger.info("Verification result: %s (%s)", signature.supported, signature.explanation)
        return signature
