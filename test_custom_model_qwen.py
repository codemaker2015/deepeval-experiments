from deepeval.models.base_model import DeepEvalBaseLLM
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from deepeval.benchmarks import MMLU
from deepeval.benchmarks.tasks import MMLUTask
from typing import List

if torch.cuda.is_available():
    print(f"Using device: cudaa")


class QwenModel(DeepEvalBaseLLM):
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        prompt = prompt.replace("Output 'A', 'B', 'C', or 'D'. Full answer not needed.", "")
        model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
        
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=2,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
            temperature=0.1
        )
        
        prompt_length = model_inputs['input_ids'].shape[1]
        generated_tokens = generated_ids[0][prompt_length:]
        clean_output = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return clean_output.replace(".", "")

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def batch_generate(self, prompts: List[str]) -> List[str]:
        """Batch generate method required by MMLU benchmark"""
        results = []
        for prompt in prompts:
            try:
                result = self.generate(prompt)
                results.append(result)
            except Exception as e:
                print(f"Error generating for prompt: {e}")
                results.append("")  # Fallback empty response
        return results

    async def a_batch_generate(self, prompts: List[str]) -> List[str]:
        return self.batch_generate(prompts)

    def get_model_name(self):
        return "Qwen2.5-3B-Instruct"
    
def load_model(model_name: str):
    # Use 4-bit quantization to reduce memory usage
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True,
            dtype=torch.float16
        )
        model.config.use_cache = True
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True
        )

def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer

# Load Qwen 2.5 3B model from Hugging Face
qwen_model_name = "Qwen/Qwen2.5-3B-Instruct"

print("Loading tokenizer...")
tokenizer = load_tokenizer(qwen_model_name)

print("Loading model...")
model = load_model(qwen_model_name)

print("Creating custom model...")
custom_model = QwenModel(model, tokenizer)

# Test model generation
print("\nTesting model generation:")
prompt = """
The following are multiple choice questions (with answers) about abstract algebra.

Find all c in Z_3 such that Z_3[x]/(x^2 + c) is a field.
A. 0
B. 1
C. 2
D. 3
Answer:"""

test_output = custom_model.generate(prompt)
print(f"Generated output: '{test_output}'")

# Test batch generation
print("\nTesting batch generation...")
test_prompts = [
    prompt,
    "What is 2+2? A. 1 B. 2 C. 3 D. 4 Answer:",
    "Capital of France? A. London B. Berlin C. Paris D. Rome Answer:"
]

batch_outputs = custom_model.batch_generate(test_prompts)
for i, output in enumerate(batch_outputs):
    print(f"Batch output {i+1}: '{output}'")

# Run MMLU benchmark
print("\nRunning MMLU benchmark...")
benchmark = MMLU(
    tasks=[MMLUTask.HIGH_SCHOOL_COMPUTER_SCIENCE],  # Start with one task
    n_shots=3  # Reduce shots for faster testing
)

try:
    benchmark.evaluate(model=custom_model, batch_size=1)  # Use batch_size=1 for stability
    
    print("\nBenchmark Results:")
    print(f"Task Scores: {benchmark.task_scores}")
    print(f"Overall Score: {benchmark.overall_score}")
    
    # Print detailed predictions
    print("\nSample Predictions:")
    for i, (input_text, prediction) in enumerate(list(benchmark.predictions.items())[:3]):
        print(f"Prediction {i+1}:")
        print(f"Input: {input_text[:100]}...")
        print(f"Prediction: {prediction}")
        print("---")
        
except Exception as e:
    print(f"Error during benchmark evaluation: {e}")
    print("Trying with smaller batch size...")
    
    # Fallback: try with even smaller settings
    benchmark = MMLU(
        tasks=[MMLUTask.HIGH_SCHOOL_COMPUTER_SCIENCE],
        n_shots=1
    )
    benchmark.evaluate(model=custom_model, batch_size=1)
    print(f"Fallback overall score: {benchmark.overall_score}")