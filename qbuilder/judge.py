"""RAGAS metrics, judged by the local models."""
import os

os.environ["RAGAS_DO_NOT_TRACK"] = "true"  # must be set before the import: nothing leaves this computer

from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import InstructorBaseRagasLLM
from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithoutReference, ContextRelevance,
                                       Faithfulness, ResponseGroundedness)

from . import ollama
from .embeddings import embed_query

MODEL = "qwen3:4b"
SYSTEM = "You are a careful evaluator. Follow the instructions exactly and reply in JSON."


class LocalJudge(InstructorBaseRagasLLM):
    """Sends RAGAS prompts through our own client, so every judge call is traced."""

    def generate(self, prompt, response_model):
        reply = ollama.chat_json(SYSTEM, prompt, response_model.model_json_schema(), MODEL, seed=0, temperature=0)
        return response_model.model_validate(reply)

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)


class LocalEmbedding(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return embed_query(text).tolist()

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


def ragas_metrics():
    """{name: function that scores a Sample from 0 to 1}."""
    judge = LocalJudge()
    # At temperature 0 a repeated call gives the same reply, so one question and one try are enough.
    answer_relevancy = AnswerRelevancy(llm=judge, embeddings=LocalEmbedding(), strictness=1)
    context_relevance = ContextRelevance(llm=judge, max_retries=1)
    groundedness = ResponseGroundedness(llm=judge, max_retries=1)
    context_precision = ContextPrecisionWithoutReference(llm=judge)
    faithfulness = Faithfulness(llm=judge)

    def full(metric):
        return lambda s: metric.score(user_input=s.question, response=s.answer, retrieved_contexts=s.contexts).value

    return {
        "answer_relevancy": lambda s: answer_relevancy.score(user_input=s.question, response=s.answer).value,
        "context_relevance": lambda s: context_relevance.score(user_input=s.question, retrieved_contexts=s.contexts).value,
        "context_precision": full(context_precision),
        "faithfulness": full(faithfulness),
        "groundedness": lambda s: groundedness.score(response=s.answer, retrieved_contexts=s.contexts).value,
    }
