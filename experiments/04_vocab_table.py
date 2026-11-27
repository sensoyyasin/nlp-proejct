import quiet
from llm_sdk import Small_LLM_Model

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

model = Small_LLM_Model()

# Vocabulary size: length of the logits list
vocab_size = len(model.get_logits_from_input_ids([0]))
print("SMALL LLM Vocab size:", vocab_size)

# Table: table[token_id] = text
table = []
for i in range(vocab_size):
    table.append(model.decode([i]))

# A few examples
for i in [0, 13, 785, 6722, 12095, 59604, 151645]:
    print(f"{i:<7} {table[i]!r}")

# Tokens that are exactly one ASCII digit: '0'..'9'
digit_tokens = []
for token_id in range(vocab_size):
    text = table[token_id].strip()
    if text in ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]:
        digit_tokens.append(token_id)

print(f"\n{GREEN}digit token count: {len(digit_tokens)}{RESET}")
print(digit_tokens)

# Other tokens a number needs
for symbol in ["-", "."]:
    for token_id in range(vocab_size):
        if table[token_id] == symbol:
            print(f"{symbol!r} -> {token_id}")
