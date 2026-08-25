### This implementation guide walks through extracting continuous float scores from log probabilities using PyTorch and Hugging Face `transformers`, followed by an equivalent cloud API / vLLM approach.

---

### Implementation Workflow

```
[ Input Message ] 
       │
       ▼
[ Formatted Prompt ] ──► [ Model Forward Pass ] ──► [ Vocabulary Logits (Shape: V) ]
                                                            │
                                                            ▼
                                                [ Filter to IDs: '1','2','3','4','5' ]
                                                            │
                                                            ▼
                                                [ Softmax over 5 Candidate Logits ]
                                                            │
                                                            ▼
                                                [ Expected Value E = Σ (v * P(v)) ]
                                                            │
                                                            ▼
                                                [ Normalized Score: (E - 1) / 4 ]

```

---

### Step 1: Map Scale Target Tokens to Token IDs

Different tokenizers handle numbers differently (e.g., spaces or leading bytes). Always resolve the exact vocabulary IDs for `"1"` through `"5"` without adding special sequence-start tokens.

* Reference: [Hugging Face PreTrainedTokenizer.encode](https://www.google.com/search?q=https://huggingface.co/docs/transformers/main_classes/tokenizer%23transformers.PreTrainedTokenizerBase.encode)

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "meta-llama/Llama-3.1-8B-Instruct"  # or any local model
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Map string candidates to single token IDs
scale_strings = ["1", "2", "3", "4", "5"]
target_token_ids = [
    tokenizer.encode(s, add_special_tokens=False)[0] 
    for s in scale_strings
]

print(dict(zip(scale_strings, target_token_ids)))
# Example Output for Llama-3: {'1': 16, '2': 17, '3': 18, '4': 19, '5': 20}

```

---

### Step 2: Formulate the Prompt

End the prompt immediately where the target rating token should be generated so the very next position predicts the digit.

```python
def build_scoring_prompt(user_message: str) -> str:
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "You are an emotion analyzer. Rate the frustration/anger level of the user's message "
        "on a scale from 1 (completely calm) to 5 (extreme anger/rage). "
        "Respond ONLY with a single digit between 1 and 5.<|eot_id|>\n"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"Message: \"{user_message}\"<|eot_id|>\n"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        "Rating:"
    )

```

---

### Step 3: Run Model Forward Pass and Extract Logits

Perform a single forward pass over the prompt. No auto-regressive generation loop (`generate()`) is required—retrieve the logits of the last token in the prompt.

* Reference: [Hugging Face AutoModelForCausalLM Docs](https://www.google.com/search?q=https://huggingface.co/docs/transformers/model_doc/auto%23transformers.AutoModelForCausalLM)
* Reference: [PyTorch torch.softmax](https://pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id, 
    torch_dtype=torch.bfloat16, 
    device_map="auto"
)

def calculate_frustration_score(message: str) -> float:
    prompt = build_scoring_prompt(message)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        # Extract logits for the next predicted token (last position in sequence)
        next_token_logits = outputs.logits[0, -1, :]
    
    # Filter logits down to our candidate target IDs
    candidate_logits = next_token_logits[target_token_ids]
    
    # Apply Softmax across ONLY our 5 candidate tokens
    probabilities = torch.softmax(candidate_logits, dim=-1)
    
    # Calculate Expected Value E = Σ (v * P(v))
    scale_values = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=model.device)
    expected_value = torch.sum(probabilities * scale_values).item()
    
    # Normalize expected value from [1.0, 5.0] to [0.0, 1.0]
    normalized_score = (expected_value - 1.0) / 4.0
    return normalized_score

```

---

### Step 4: Test Expected Value Math

```python
calm_msg = "Hey, just checking in to see if the trail map update went through."
angry_msg = "THIS IS THE THIRD TIME THIS WEEK THE APP CRASHED MID-RIDE!! FIX THIS NOW!!"

print(f"Calm score:   {calculate_frustration_score(calm_msg):.4f}")
print(f"Angry score:  {calculate_frustration_score(angry_msg):.4f}")

# Example Outputs:
# Calm score:   0.0412
# Angry score:  0.9625

```

---

### API Alternative (vLLM / Groq / OpenAI)

When using serving engines like **vLLM** or **OpenAI-compatible APIs**, pass `logprobs=True` and `top_logprobs=20` to extract raw log-probabilities from the API response payload without local GPU execution.

* Reference: [vLLM Sampling Parameters](https://docs.vllm.ai/en/latest/dev/sampling_params.html)
* Reference: [OpenAI API Chat Completion Logprobs](https://www.google.com/search?q=https://platform.openai.com/docs/api-reference/chat/create%23chat-create-logprobs)

```python
import math
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="token")

def calculate_score_via_api(message: str) -> float:
    response = client.chat.completions.create(
        model="meta-llama/Llama-3.1-8B-Instruct",
        messages=[
            {"role": "system", "content": "Rate frustration from 1 to 5. Respond with a single digit."},
            {"role": "user", "content": message}
        ],
        max_tokens=1,
        temperature=0.0,
        logprobs=True,
        top_logprobs=20
    )
    
    # Extract logprobs dictionary for the first token
    top_logprobs = response.choices[0].logprobs.content[0].top_logprobs
    logprob_dict = {lp.token.strip(): lp.logprob for lp in top_logprobs}
    
    # Gather logits/logprobs for candidate digits
    scale = [1, 2, 3, 4, 5]
    unnormalized_probs = [math.exp(logprob_dict.get(str(i), -100.0)) for i in scale]
    
    # Renormalize probabilities across the candidate set
    total_p = sum(unnormalized_probs)
    probs = [p / total_p for p in unnormalized_probs]
    
    # Expected value & normalization
    expected_value = sum(v * p for v, p in zip(scale, probs))
    return (expected_value - 1.0) / 4.0

```
