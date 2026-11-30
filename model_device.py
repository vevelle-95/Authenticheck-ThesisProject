"""Shared CUDA or CPU selection for training and inference."""


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def empty_device_cache():
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
