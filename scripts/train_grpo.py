import argparse
import json
import random
from pathlib import Path
from statistics import mean

import torch

from weird_ai.config import PROJECT_ROOT, SAMPLE_LYRICS_FILE
from weird_ai.evaluate import evaluate_parody
from weird_ai.grpo import (
    mini_grpo_update,
    selected_token_logprobs,
    sequence_logprob_from_token_logprobs,
)
from weird_ai.model import WeirdAIModel
from weird_ai.tokenizer import SimpleCharacterTokenizer

SEEDS = ["I ", "Baby, ", "Tonight ", "You ", "We ", "Oh ", "My ", "When I "]


def load_policy(ckpt_path, tok, device):
    sd = torch.load(ckpt_path, map_location="cpu")["model_state_dict"]
    vocab, emb = sd["token_emb.weight"].shape
    ctx = sd["pos_emb.weight"].shape[0]
    layers = len({k.split(".")[1] for k in sd if k.startswith("transformer.")})
    assert vocab == len(tok.stoi), "lyrics file no longer matches the checkpoint vocab"
    model = WeirdAIModel(vocab, ctx, emb_dim=emb, layers=layers)
    model.load_state_dict(sd)
    model.to(device).eval()
    cfg = {
        "vocab_size": vocab,
        "context_length": ctx,
        "emb_dim": emb,
        "layers": layers,
        "drop_rate": 0.1,
        "qkv_bias": False,
    }
    return model, cfg


def make_generation_func(model, tok, device, ctx):
    def generate(prompt, temperature=1.0, top_p=None, max_new_tokens=110, **kwargs):
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        start = ids.shape[1]
        assert start + max_new_tokens <= ctx, "prompt + new tokens must fit the context window"
        model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(ids)[:, -1, :] / max(temperature, 1e-5)
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                ids = torch.cat([ids, nxt], dim=1)
        return tok.decode(ids[0, start:].tolist())

    return generate


def make_logprob_func(model, tok, device):
    def logprob(prompt, completion):
        p = tok.encode(prompt)
        c = tok.encode(completion)
        ids = torch.tensor([p + c], dtype=torch.long, device=device)
        logits = model(ids[:, :-1])
        tok_lp = selected_token_logprobs(logits, ids[:, 1:])
        comp_lp = tok_lp[0, len(p) - 1:]
        return sequence_logprob_from_token_logprobs(comp_lp, reduction="mean")

    return logprob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(PROJECT_ROOT / "models" / "lesson-05-pretrained" / "checkpoint.pt"))
    ap.add_argument("--out", default="models/weird-ai-final")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--rollouts", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=110)
    ap.add_argument("--target-lines", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = SimpleCharacterTokenizer(SAMPLE_LYRICS_FILE.read_text(encoding="utf-8"))
    model, cfg = load_policy(args.ckpt, tok, device)
    print(f"device: {device} | {cfg}")

    generation_func = make_generation_func(model, tok, device, cfg["context_length"])
    logprob_func = make_logprob_func(model, tok, device)
    evaluation_func = lambda t: evaluate_parody(t, target_line_count=args.target_lines)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    history = []
    try:
        for step in range(1, args.steps + 1):
            result = mini_grpo_update(
                prompt=random.choice(SEEDS),
                model=model,
                optimizer=optimizer,
                generation_func=generation_func,
                evaluation_func=evaluation_func,
                logprob_func=logprob_func,
                num_rollouts=args.rollouts,
                normalize_advantages=True,
                temperature=1.0,
                max_new_tokens=args.max_new_tokens,
                gradient_clip_norm=1.0,
            )
            history.append(result.reward_average)
            print(
                f"step {step}/{args.steps} | reward {result.reward_average:.3f} "
                f"| last-20 avg {mean(history[-20:]):.3f} | loss {result.loss:.4f}",
                flush=True,
            )
            if step % 25 == 0:
                best = max(result.rollouts, key=lambda r: r.reward)
                print(f"Best sample (reward {best.reward:.3f}):\n{result.prompt}{best.text}\n")
    except KeyboardInterrupt:
        print("Interrupted, saving...")
    finally:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model_state.pt")
        (out / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        (out / "tokenizer.json").write_text(json.dumps({"stoi": tok.stoi}), encoding="utf-8")
        print(f"Saved model_state.pt, model_config.json, tokenizer.json to {out}")
        if history:
            print(
                f"First-20 avg reward: {mean(history[:20]):.3f} | "
                f"last-20 avg reward: {mean(history[-20:]):.3f}"
            )


if __name__ == "__main__":
    main()