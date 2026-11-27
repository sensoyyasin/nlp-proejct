# Function Calling with Constrained Decoding

A small model (**Qwen3-0.6B**) turns a request into a function call.

```
"What is the sum of 2 and 3?"
        ↓
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}
```

## What it is

- It picks **which function** to call and **with which arguments**.
- The model never writes JSON. It answers small questions (*which function? what is `a`?*), and at every step only tokens that give a valid answer are allowed. **Python writes the JSON.**

## What it is not

- It does not answer the question (`5`). The function does that.
- It does not fix the output afterwards. Invalid tokens are never picked.
- It does not make the model smarter. It guarantees the **format**, not the **meaning**.

## How

| Answer | Allowed tokens | Stops when |
|--------|----------------|------------|
| function name | tokens that keep the text the start of a real name | full name reached |
| number | ` ` or ` -`, then digits and one `.` | newline token |
| string | any token without a newline | closing `"` |

## Results

11 test prompts, same model, greedy decoding.

| | Without constraint | With constraint |
|---|---|---|
| Valid JSON | 9/11 | **11/11** |
| Matches the definition (name, keys, types) | 6/11 | **11/11** |
| Right answer | 9/11 | 9/11 |

- **Without constraint, every error is a format error:** 2 ```` ```json ```` fences, 3 × `int` where `float` was required.
- **With constraint, every error is a meaning error:** `"Shrek"` instead of `"shrek"`, `"asterisk"` instead of `"*"`.

## What we learned

- The model only stops in **chat format**, by writing `<|im_end|>`.
- Numbers need a **newline** as stop, and the prefill must not end in a space: `' -'` is one token, so `b = ` turned `-4` into `4`.
- Picking the function **by number** failed (`'1'` almost always won). Picking it **by name** works.

## Course outcomes (CSCI 682 · Topics in Artificial Intelligence)

CSCI 682 is about advanced AI topics taken from recent research. Here is what this project taught us:

| Outcome | In this project |
|---------|-----------------|
| **Turn a research idea into working code** | Guided generation (Willard & Louf, 2023): mask invalid tokens at every step. We built a smaller version of it from scratch on top of raw logits. |
| **Understand how an LLM generates text** | Tokenization (byte-level BPE, `' Paris'` ≠ `'Paris'`), logits over ~151k tokens, greedy decoding, special tokens, chat format and instruction tuning. |
| **Run fair experiments** | Same model and prompts, with and without constraint. A hypothesis for every bug (stop token, `' -'`, `'1'` bias), checked by printing what the model *wanted* vs what it *got*. |
| **Know the limits of a model** | A 0.6B model has a position bias, changes `shrek` to `Shrek` and writes weak regexes. Constraints fix format, not reasoning. |
| **Evaluate with clear metrics** | Three separate checks: valid JSON, matches the definition, right answer. |

## Run

```bash
python experiments/08_full_call.py "Greet shrek"   # one prompt, every step printed
python experiments/09_all_prompts.py               # all 11 prompts, results table
```

## Next

- Prompt: copy values exactly (`shrek`, `*`)
- `src/` with pydantic, CLI and Makefile
- Faster masks with numpy (now ~19 s per prompt)
