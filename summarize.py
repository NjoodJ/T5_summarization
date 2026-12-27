import argparse

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import MAX_SOURCE_TOKENS, MAX_TARGET_TOKENS, MODEL_DIR, NUM_BEAMS, TASK_PREFIX


def load_model(model_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device)
    return tokenizer, model, device


def summarize(texts, tokenizer, model, device, max_new_tokens=MAX_TARGET_TOKENS):
    inputs = tokenizer(
        [TASK_PREFIX + text for text in texts],
        max_length=MAX_SOURCE_TOKENS,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=NUM_BEAMS, early_stopping=True)

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", default=None)
    ap.add_argument("--file", "-f", default=None)
    ap.add_argument("--model", "-m", default=str(MODEL_DIR))
    args = ap.parse_args()

    if args.file:
        text = open(args.file, encoding="utf-8").read()
    elif args.text:
        text = args.text
    else:
        raise SystemExit("Pass a text or --file.")

    tokenizer, model, device = load_model(args.model)
    print(summarize([text], tokenizer, model, device)[0])


if __name__ == "__main__":
    main()
