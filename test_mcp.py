from deepeval import evaluate
from deepeval.metrics import MCPUseMetric
from deepeval.test_case import LLMTestCase, MCPServer

from dotenv import load_dotenv
load_dotenv()

test_case = LLMTestCase(
    input="Hello", # Your input here
    actual_output="Hello", # Your LLM app's final output here
    mcp_servers=[MCPServer(server_name="Simple Echo Server")] # Your MCP server's data
    # MCP primitives used (if any)
)

metric = MCPUseMetric()

# To run metric as a standalone
# metric.measure(convo_test_case)
# print(metric.score, metric.reason)

evaluate([test_case], [metric])