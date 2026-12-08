"""
Text generation utilities for Weird AI.

This module contains helper functions that convert between text and token IDs
and generate new text from a trained or partially trained model.
"""

import torch


def text_to_token_ids(text, tokenizer):
    """
    Convert text into a tensor of token IDs.

    Returns:
        A tensor of shape (1, num_tokens).
    """
    token_ids = tokenizer.encode(text)
    return torch.tensor(token_ids, dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    """
    Convert token IDs back into text.
    """
    batch_removed = token_ids.squeeze(0)
    return tokenizer.decode(batch_removed.tolist())


def generate_text_simple(model, input_ids, max_new_tokens, context_size):
    """
    Generate text one token at a time using greedy decoding.

    Returns:
        Tensor containing the original input IDs plus generated token IDs.
    """
    input_ids = input_ids.to(next(model.parameters()).device)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            cropped_input = input_ids[:, -context_size:]
            logits = model(cropped_input)
            last_logits = logits[:, -1, :]
            next_token_id = torch.argmax(last_logits, dim=-1, keepdim=True)
            input_ids = torch.cat((input_ids, next_token_id), dim=1)
    return input_ids


def generate_and_print_sample(model, tokenizer, device, start_context, context_size, max_new_tokens=50):
    """
    Generate and print a sample text output.
    """
    model.eval()
    start_context_ids = text_to_token_ids(start_context, tokenizer).to(device)
    generated_ids = generate_text_simple(model, start_context_ids, max_new_tokens, context_size)
    generated_text = token_ids_to_text(generated_ids, tokenizer)
    print(f"Generated text:\n{generated_text}")
