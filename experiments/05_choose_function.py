"""
Pick a function with constrained decoding.

The prompt lists the functions as 1-5. We run the model once and read
the scores for the next token. Left alone, the model could answer
anything ("fn", "The", ...). So we only compare the scores of "1".."5"
and take the highest one. The answer is always a real function.
"""

import quiet
import json
from llm_sdk import Small_LLM_Model

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

# Load the function definitions
with open("data/input/functions_definition.json") as f:
    functions = json.load(f)

print(f"{GREEN}function count: {len(functions)}{RESET}")

# Number the functions: 1, 2, 3, ...
lines = []
number = 1
for fn in functions:
    lines.append(f"{number}. {fn['name']}: {fn['description']}")
    number += 1

# Build the chat prompt
system = (
    "You pick the function that handles the user's request.\n"
    "Functions:\n"
    + "\n".join(lines)
    + "\nAnswer with the number of the function only."
)

question = "What is the sum of 2 and 3?"

prompt = (
    f"<|im_start|>system\n{system}<|im_end|>\n"
    f"<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

print(prompt)

model = Small_LLM_Model()

ids = model.encode(prompt)[0].tolist()
logits = model.get_logits_from_input_ids(ids)

# 1) Without constraint: top 5 tokens from the whole vocabulary
print("=== Without constraint ===")
top5 = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:5]
for token_id in top5:
    print(f"{token_id:<7} {model.decode([token_id])!r:<12} score={logits[token_id]:.2f}")

# 2) With constraint: only the tokens "1".."5" are allowed
allowed = {}  # token_id -> function number
for number in range(1, len(functions) + 1):
    token_id = model.encode(str(number))[0].tolist()[0]
    allowed[token_id] = number

best_id = None
for token_id in allowed:
    if best_id is None or logits[token_id] > logits[best_id]:
        best_id = token_id

print("\n=== With constraint (only 1..5) ===")
for token_id, number in allowed.items():
    color = GREEN if token_id == best_id else RED
    name = functions[number - 1]["name"]
    print(f"{color}{number} (id={token_id}) {name:<35} score={logits[token_id]:.2f}{RESET}")

chosen = functions[allowed[best_id] - 1]
print(f"\n{GREEN}-> {chosen['name']}{RESET}")
