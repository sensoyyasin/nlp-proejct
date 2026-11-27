# Analyzing the special word end tokens.
import quiet
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

IM_END_TEXT = "<|im_end|>"
IM_END_ID = 151645
EOT_TEXT = "<|endoftext|>"

GREEN = "\033[92m"
RED = "\033[91m"
RESET = "\033[0m"

# model.encode(prompt) ->  tensor([[151644, 872, 198, 3838, ...]]
# [0] -> tensor([151644, 872, 198, 3838, ...]) first line
# .tolist() -> [151644, 872, 198, 3838, ...]
def run(name: str, prompt: str, max_steps: int = 40) -> None:
    ids = model.encode(prompt)[0].tolist()
    reason = f"{RED}max_steps reached{RESET}"

    print(f"\n----- {name} -----")
    for step in range(1, max_steps + 1):
        logits = model.get_logits_from_input_ids(ids)
        token_id = max(range(len(logits)), key=lambda i: logits[i])

        if token_id == IM_END_ID:
            top5 = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)[:5]
            for t in top5:
                color = GREEN if t == token_id else RED
                print(f"{color}   candidate: {t:<7} {model.decode([t])!r:<12} score={logits[t]:.2f}{RESET}")
            reason = f"{GREEN}STOP (im_end){RESET}"
            break

        ids.append(token_id)
        print(step, token_id, repr(model.decode([token_id])))

    print("->", reason)

question = "What is the capital of France?"
run("Plain text", question)
run("Chat format", f"<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n")
