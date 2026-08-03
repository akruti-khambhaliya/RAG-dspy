import logging

import dspy

logger = logging.getLogger(__name__)


class RewriteQuery(dspy.Signature):
    question: str = dspy.InputField()
    search_query: str = dspy.OutputField(default="")


class QueryRewriter(dspy.Module):
    def predict(self, question: str) -> RewriteQuery:
        return self.forward(question)

    def forward(self, question: str) -> RewriteQuery:
        signature = RewriteQuery(question=question)
        keywords = [word.lower() for word in question.replace('?', '').replace('.', '').split() if len(word) > 2]
        signature.search_query = " ".join(sorted(set(keywords), key=keywords.index))
        logger.info("Rewrote query to: %s", signature.search_query)
        return signature
