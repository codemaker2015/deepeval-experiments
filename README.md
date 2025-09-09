# DeepEval Experiments 🚀

✨ Explore, evaluate, and improve your LLM workflows with DeepEval!
This repository contains hands-on experiments with **[DeepEval](https://docs.confident-ai.com/)**, an open-source evaluation framework for testing **Large Language Models (LLMs)**.  
The goal is to explore different evaluation metrics, benchmark custom LLMs, and integrate model testing into real-world workflows.

---

## 📌 What is DeepEval?
DeepEval is a framework designed to evaluate LLMs across multiple dimensions such as **accuracy, reasoning, coherence, relevance, and safety**.  
It supports real-time evaluation, custom metrics, synthetic dataset generation, and seamless integration with **pytest**.

---

## 🔑 Key Features
- ✅ Ready-to-use metrics (Answer Relevancy, Faithfulness, Hallucinations, Summarization, etc.)
- ✅ Custom metric creation
- ✅ Synthetic dataset generation
- ✅ Pytest integration
- ✅ Benchmarking support (MMLU, HumanEval)
- ✅ Works with **any LLM** (OpenAI, Hugging Face, or custom models)

---

## ⚙️ Getting Started

### 1. Install dependencies
We recommend using [uv](https://docs.astral.sh/uv/) as the package manager:

```bash
# Create a new project
uv init deepeval_demo
cd deepeval_demo

# Create and activate virtual environment
uv venv
source .venv/bin/activate   # Linux / Mac
.venv\Scripts\activate      # Windows

# Install dependencies
uv add deepeval langchain-openai fastmcp transformers accelerate bitsandbytes datasets pandas python-dotenv
```

### 2. Set your API key
Create a `.env` file and add your OpenAI API key:

```
OPENAI_API_KEY=your_api_key_here
```

---

## 📊 Experiments

This repo covers the following evaluation tasks:

1. **Answer Relevancy Metric**  
2. **G-Eval Metric**  
3. **Prompt Alignment Metric**  
4. **JSON Correctness Metric**  
5. **Summarization Metric**  
6. **LLM Integration Example**  
7. **Hallucination Detection**  
8. **Faithfulness Metric**  
9. **Chatbot Evaluation (Multi-turn)**  
10. **LLM Tracing (@observe decorator)**  
11. **MCP Interactions**  
12. **MMLU Benchmarking with Custom LLMs**

---

## ▶️ Running Tests

Run evaluations with **pytest**:

```bash
deepeval test run test_name.py
```
---

## 📖 References
- [DeepEval Documentation](https://docs.confident-ai.com/)
- [MMLU Benchmark](https://arxiv.org/abs/2009.03300)
- [LangChain OpenAI Integration](https://python.langchain.com/)
