from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from dotenv import load_dotenv
load_dotenv()

# Example function that calls your LLM
def generate_response(query: str) -> str:
    # In practice, call your LLM here
    if "capital of India" in query:
        return "The capital of India is New Delhi."
    return "I am not sure."

# Pytest test case using DeepEval
def test_response_relevance():
    query = "What is the capital of India?"
    response = generate_response(query)

    # Create an LLM test case
    test_case = LLMTestCase(
        input=query,
        actual_output=response,
        expected_output="New Delhi"
    )

    # Use the RelevanceMetric to evaluate
    metric = AnswerRelevancyMetric(threshold=0.7, model="gpt-4o-mini")  # threshold between 0 and 1
    metric.measure(test_case)
    print("metric.score:", metric.score)
    print("metric.reason:", metric.reason)
    # Assert the relevance meets threshold
    assert metric.score >= 0.7, "Response is not relevant enough!"
