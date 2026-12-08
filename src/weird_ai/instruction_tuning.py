"""
Instruction fine-tuning helpers for Weird AI.
"""

import torch


def extract_response(generated_text, prompt_text):
    """
    Remove the prompt from generated text and return only the response.
    """

    # TODO:
    # Remove prompt_text from the beginning of generated_text.
    # Strip extra whitespace.
    prompt_length = len(prompt_text)
    response_text = generated_text[prompt_length:].strip()
    return response_text


def save_instruction_model(model, path):
    """
    Save instruction fine-tuned model weights.
    """

    # TODO:
    # Use torch.save with model.state_dict().
    torch.save({"model_state_dict": model.state_dict()}, path)


    


def load_instruction_model(model, path, device):
    """
    Load instruction fine-tuned model weights.
    """

    # TODO:
    # Use torch.load and model.load_state_dict.
    sd = torch.load(path, map_location=device)["model_state_dict"]
    model.load_state_dict(sd)


    
