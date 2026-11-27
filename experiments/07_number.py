"""
Generate a number value with and without constrained decoding.

Step 05 already picked the function. Now we ask the model for one
parameter. We run the same prompt twice: once letting the model pick
any token, once allowing only digits, "-", "." and the stop token.
The constrained answer can always be parsed as a float.
"""

import quiet
import json
from llm_sdk import Small_LLM_Model

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

DIGIT_IDS = [15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
MINUS_ID = 12
DOT_ID = 13
IM_END_ID = 151645

with open("data/input/functions_definition.json") as f:
    functions = json.load(f)

function = functions[0]
param_name = "a"
question = "What is the sum of 265 and 345?"

# We write the start of the answer ourselves. Set to "" to try without it.
PREFILL = f"{param_name} = "

# Build the signature: fn_add_numbers(a: float, b: float)
params = []
for name in function["parameters"]:
    param_type = function["parameters"][name]["type"]
    params.append(f"{name}: {param_type}")

signature = f"{function['name']}({', '.join(params)})"
print(f"{GREEN}signature: {signature}{RESET}")

system = (
    f"The function is {signature}.\n"
    f"{function['description']}\n"
    f'Give the value of parameter "{param_name}". '
    "Answer with the value only."
)

prompt = (
    f"<|im_start|>system\n{system}<|im_end|>\n"
    f"<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    f"{PREFILL}"
)

print(prompt)


def allowed_ids(text: str) -> list[int]:
    """Tokens that keep `text` on its way to a valid number."""
    allowed = list(DIGIT_IDS)
    if text == "":
        allowed.append(MINUS_ID)
    has_digit = text not in ["", "-"]
    if has_digit and "." not in text:
        allowed.append(DOT_ID)
    if has_digit and not text.endswith("."):
        allowed.append(IM_END_ID)
    return allowed


def generate_free(prompt_ids: list[int], max_steps: int = 20) -> str:
    """No constraint: the model can pick any token."""
    ids = list(prompt_ids)
    text = ""
    for step in range(1, max_steps + 1):
        logits = model.get_logits_from_input_ids(ids)
        best_id = max(range(len(logits)), key=lambda i: logits[i])
        if best_id == IM_END_ID:
            print(f"{GREEN}{step}: STOP{RESET}")
            return text
        ids.append(best_id)
        text += model.decode([best_id])
        print(f"{step}: {model.decode([best_id])!r:<8} -> {text!r}")
    print(f"{RED}max_steps reached{RESET}")
    return text


def generate_number(prompt_ids: list[int], max_steps: int = 20) -> str:
    """With constraint: only tokens that keep a valid number."""
    ids = list(prompt_ids)
    text = ""
    for step in range(1, max_steps + 1):
        logits = model.get_logits_from_input_ids(ids)
        best_id = None
        for token_id in allowed_ids(text):
            if best_id is None or logits[token_id] > logits[best_id]:
                best_id = token_id
        if best_id == IM_END_ID:
            print(f"{GREEN}{step}: STOP{RESET}")
            return text
        ids.append(best_id)
        text += model.decode([best_id])
        print(f"{step}: {model.decode([best_id])!r:<8} -> {text!r}")
    print(f"{RED}max_steps reached{RESET}")
    return text


model = Small_LLM_Model()
prompt_ids = model.encode(prompt)[0].tolist()

print("=== Without constraint ===")
free_text = generate_free(prompt_ids)

print("\n=== With constraint ===")
number_text = generate_number(prompt_ids)

print(f"\nwithout: {free_text!r}")
print(f"with:    {number_text!r}  -> float: {float(number_text)}")


# Not part of the project: what a real program would do next
a = float(number_text)
b = 345.0  # we will generate this one in the next experiment
print(f"fn_add_numbers({a}, {b}) = {a + b}")
