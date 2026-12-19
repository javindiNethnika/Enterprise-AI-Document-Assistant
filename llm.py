"""Lazy Hugging Face text generation for CPU-friendly RAG answers."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class HuggingFaceGenerator:
    """Load a configurable Hugging Face model only when asked to generate."""

    def __init__(self, model_name: str, max_new_tokens: int = 256) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self._is_encoder_decoder = False

    def _load(self) -> None:
        if self._model is not None:
            return

        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        logger.info("Loading generation model %s", self.model_name)
        config = AutoConfig.from_pretrained(self.model_name)
        self._is_encoder_decoder = bool(config.is_encoder_decoder)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model_class = AutoModelForSeq2SeqLM if self._is_encoder_decoder else AutoModelForCausalLM
        self._model = model_class.from_pretrained(self.model_name)
        self._model.to("cpu")
        self._model.eval()

    def generate(self, prompt: str) -> str:
        """Generate a deterministic answer from the supplied prompt."""
        import torch

        self._load()
        assert self._tokenizer is not None
        assert self._model is not None

        model_input = self._prepare_input(prompt)
        model_input = {key: value.to("cpu") for key, value in model_input.items()}
        input_length = model_input["input_ids"].shape[-1]
        with torch.inference_mode():
            output = self._model.generate(
                **model_input,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        generated_tokens = output[0] if self._is_encoder_decoder else output[0][input_length:]
        return self._tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    def _prepare_input(self, prompt: str):
        assert self._tokenizer is not None
        if not self._is_encoder_decoder and getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        return self._tokenizer(prompt, return_tensors="pt")