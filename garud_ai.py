from __future__ import annotations

import argparse
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = (
    "You are Garud AI-1.0, a helpful AI teammate. "
    "Give clear, practical answers for coding help, situational conversation, "
    "and idea generation. Be honest when you are uncertain."
)


def load_model(model_name: str) -> tuple[Any, Any, torch.device]:
    """Load the tokenizer and model once for the current machine."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type == "cpu":
        model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_reply(
    tokenizer: Any,
    model: Any,
    device: torch.device,
    messages: list[dict[str, str]],
    max_new_tokens: int = 512,
    temperature: float = 0.7,
) -> str:
    """Generate one assistant reply from the complete conversation."""
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Garud AI locally in a terminal.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face model ID or local model directory.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Loading {args.model}...")
    tokenizer, model, device = load_model(args.model)
    print(f"Garud AI-1.0 ready on {device}. Type /help for commands.")

    messages: list[dict[str, str]] = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
    while True:
        try:
            user_text = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            print("Goodbye.")
            break
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT}]
            print("Conversation reset.")
            continue
        if user_text.lower() == "/help":
            print("Commands: /reset clears history, /exit quits the app.")
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            reply = generate_reply(
                tokenizer,
                model,
                device,
                messages,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        except RuntimeError as error:
            messages.pop()
            print(f"\nGeneration error: {error}")
            print("Try a shorter message or lower --max-new-tokens.")
            continue

        messages.append({"role": "assistant", "content": reply})
        print(f"\nGarud: {reply}")


if __name__ == "__main__":
    main()
