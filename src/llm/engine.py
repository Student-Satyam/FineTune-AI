from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.config import Settings

logger = logging.getLogger("fintune_ai")

SYSTEM_PROMPT = (
    "You are FinTune AI, a specialized banking and financial education assistant. "
    "Provide clear, accurate general financial and regulatory information "
    "(not personalized investment, legal, or tax advice)."
)

FINANCIAL_DISCLAIMER = (
    "Disclaimer: This response is for general financial and banking education only "
    "and does not constitute personalized investment, legal, or tax advice."
)


@dataclass
class GenerationResult:
    answer: str
    disclaimer: str
    model_id: str
    model_version: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float


class FinancialLLMEngine:
    """Manages base + LoRA adapter loading and text generation with a safe mock fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.backend = settings.inference_backend.lower().strip()
        self.model: Any = None
        self.tokenizer: Any = None
        self.is_ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        if self.backend == "mock":
            self.is_ready = True
            self.load_error = None
            logger.info("Initialized FinancialLLMEngine in mock mode")
            return

        if self.backend == "hf_peft":
            try:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

                adapter_dir = Path(self.settings.adapter_path)
                if not adapter_dir.exists():
                    raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

                use_cuda = torch.cuda.is_available()
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(adapter_dir), trust_remote_code=True
                )
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token

                if use_cuda:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                    )
                    base_model = AutoModelForCausalLM.from_pretrained(
                        self.settings.base_model_id,
                        quantization_config=bnb_config,
                        dtype=torch.float16,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                else:
                    base_model = AutoModelForCausalLM.from_pretrained(
                        self.settings.base_model_id,
                        dtype=torch.float32,
                        device_map="cpu",
                        trust_remote_code=True,
                    )

                self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
                self.model.eval()
                self.is_ready = True
                self.load_error = None
                logger.info(
                    "Loaded HF+PEFT model %s with adapter %s (cuda=%s)",
                    self.settings.base_model_id,
                    self.settings.model_version,
                    use_cuda,
                )
            except Exception as exc:
                self.is_ready = False
                self.load_error = str(exc)
                logger.exception("Failed to load hf_peft model: %s", exc)
                raise
        else:
            self.is_ready = False
            self.load_error = f"Unsupported INFERENCE_BACKEND: {self.backend}"
            raise ValueError(self.load_error)

    def generate(
        self,
        question: str,
        context: str | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
    ) -> GenerationResult:
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Model engine is not ready")

        max_tokens = min(
            max_new_tokens or self.settings.max_new_tokens_default,
            self.settings.max_new_tokens_limit,
        )
        temp = self.settings.temperature_default if temperature is None else temperature

        t0 = time.perf_counter()

        if self.backend == "mock":
            answer = self._mock_generate(question=question, context=context)
            prompt_tokens = max(12, len((SYSTEM_PROMPT + " " + question).split()))
            completion_tokens = max(8, len(answer.split()))
            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            return GenerationResult(
                answer=answer,
                disclaimer=FINANCIAL_DISCLAIMER,
                model_id=self.settings.base_model_id,
                model_version=self.settings.model_version,
                backend=self.backend,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_ms=latency_ms,
            )

        import torch

        user_content = question.strip()
        if context and context.strip():
            user_content += f"\nContext: {context.strip()}"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt_text, return_tensors="pt", truncation=True, max_length=512
        ).to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        do_sample = temp > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = 0.9

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][prompt_tokens:]
        completion_tokens = int(len(new_tokens))
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        return GenerationResult(
            answer=answer,
            disclaimer=FINANCIAL_DISCLAIMER,
            model_id=self.settings.base_model_id,
            model_version=self.settings.model_version,
            backend=self.backend,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _mock_generate(question: str, context: str | None = None) -> str:
        q_lower = question.lower()
        if "countercyclical" in q_lower or "buffer" in q_lower:
            base = (
                "Under Basel III prudential banking rules, the countercyclical capital buffer (CCyB) "
                "extends the capital conservation buffer and requires banks to hold additional Common Equity Tier 1 "
                "(CET1) capital during periods of excess aggregate credit growth to protect against systemic risk."
            )
        elif "cet1" in q_lower or "tier 1" in q_lower or "capital" in q_lower:
            base = (
                "Common Equity Tier 1 (CET1) represents the highest quality of regulatory capital—primarily "
                "common shares and retained earnings—used to absorb unexpected bank losses on a going-concern basis."
            )
        elif "liquidity" in q_lower or "lcr" in q_lower or "nsfr" in q_lower:
            base = (
                "The Liquidity Coverage Ratio (LCR) requires banks to hold sufficient high-quality liquid assets "
                "(HQLA) to survive a 30-day acute stress scenario, while the Net Stable Funding Ratio (NSFR) promotes "
                "longer-term funding stability over a one-year horizon."
            )
        else:
            base = (
                f"Regarding '{question.strip()}', banking and financial regulatory frameworks evaluate capital adequacy, "
                "liquidity coverage, credit counterparty exposure, and internal risk governance to maintain institutional solvency."
            )
        if context and context.strip():
            return f"{base} Based on the provided context ({context.strip()}), apply these definitions to the specific scenario."
        return base
