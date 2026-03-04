from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from core.config import get_settings
from core.llm.prompt_builder import BuiltPrompt
from core.utils.logging import get_logger


logger = get_logger(__name__)


@dataclass
class LLMResponse:
    answer: str
    citations: List[Dict[str, Any]]
    retrieved_context_ids: List[str]
    latency_ms: float
    token_usage: Optional[Dict[str, int]]


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.model_name = settings.hf_model_name
        self.device = settings.hf_device
        self.max_new_tokens = settings.hf_max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            device_map="auto" if self.device != "cpu" else None,
        )
        if self.device == "cpu":
            self.model.to("cpu")
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_new_tokens,
            temperature=0.2,
            do_sample=False,
        )

    def chat(
        self,
        prompt: BuiltPrompt,
        citations: List[Dict[str, Any]],
        retrieved_context_ids: List[str],
    ) -> LLMResponse:
        """
        Run a local HF chat-style generation.
        We concatenate system + user content into a single prompt string.
        """
        # For instruct models, simple format: "<system>\n\n<user>"
        system = prompt.system_prompt.strip()
        user_msg = prompt.messages[0]["content"]
        full_prompt = f"{system}\n\n{user_msg}"

        inputs = self.tokenizer(
            full_prompt,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        if self.device != "cpu":
            input_ids = input_ids.to(self.model.device)
            attention_mask = attention_mask.to(self.model.device)

        start = datetime.utcnow()
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                generation_config=self.generation_config,
            )
        latency_ms = (datetime.utcnow() - start).total_seconds() * 1000

        # Strip the prompt from the generated text
        generated_ids = output_ids[0, input_ids.shape[1] :]
        answer = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        usage = {
            "input_tokens": int(input_ids.shape[1]),
            "output_tokens": int(generated_ids.shape[0]),
            "total_tokens": int(input_ids.shape[1] + generated_ids.shape[0]),
        }

        logger.info(
            "llm_call_completed",
            extra={
                "extra": {
                    "latency_ms": latency_ms,
                    "token_usage": usage,
                    "retrieved_ids": retrieved_context_ids,
                }
            },
        )

        return LLMResponse(
            answer=answer.strip(),
            citations=citations,
            retrieved_context_ids=retrieved_context_ids,
            latency_ms=latency_ms,
            token_usage=usage,
        )

