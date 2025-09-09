from langchain_openai import ChatOpenAI
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

from dotenv import load_dotenv
load_dotenv()

# Initialize the model
chat = ChatOpenAI(model="gpt-4o-mini",temperature=0.7)

# Get response
query = "What is the capital of India?"
response = chat.invoke(query).content
print(f"User: {query} \nAssistant: {response}")

metric = AnswerRelevancyMetric(
    threshold=0.7,
    model="gpt-4o-mini",
    include_reason=True
)
test_case = LLMTestCase(
    input=query,
    actual_output=response
)

metric.measure(test_case)
print(metric.score)
print(metric.reason)