from deepeval.test_case import LLMTestCase
from deepeval.tracing import observe, update_current_span
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

client = OpenAI()

@observe(metric_collection="My Collection")
def llm_app(query: str) -> str:
    res = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "user", "content": query}
        ]
    ).choices[0].message.content

    update_current_span(test_case=LLMTestCase(input=query, actual_output=res))
    return res

llm_app("Write me a poem.")
