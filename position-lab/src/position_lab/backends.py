"""Greedy, single-request inference adapters. Optional ML imports stay lazy."""
from __future__ import annotations

import json
import time
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


def _limits(max_new_tokens, context_limit):
    if not 0 < max_new_tokens < context_limit:
        raise ValueError("Require 0 < max_new_tokens < context_limit")


def _check(prompt_tokens, max_new_tokens, context_limit):
    if prompt_tokens + max_new_tokens > context_limit:
        raise ValueError(
            f"{prompt_tokens} prompt + {max_new_tokens} reserved output tokens "
            f"exceed {context_limit}; refusing a truncated trial"
        )


def _result(data, chat, start, max_new_tokens, context_limit):
    choice = data["choices"][0]
    usage = data["usage"]
    n = usage["prompt_tokens"]
    _check(n, max_new_tokens, context_limit)
    text = choice["message"]["content"] if chat else choice["text"]
    return dict(
        text=text.strip(), prompt_tokens=n, completion_tokens=usage["completion_tokens"],
        latency_ms=round((time.perf_counter() - start) * 1000, 3),
        finish_reason=choice["finish_reason"],
    )


class GGUFBackend:
    """CPU llama.cpp with the GGUF chat template, or plain completions.

    Timing includes prompt formatting, tokenization and prefix-cache reuse.
    llama.cpp can reduce the output budget at the context boundary; check
    its actual prompt usage and reject those trials before returning a row.
    """
    def __init__(self, model, max_new_tokens=32, context_limit=None, chat=True, threads=6):
        from llama_cpp import Llama

        self.context_limit = 4096 if context_limit is None else context_limit
        _limits(max_new_tokens, self.context_limit)
        if threads < 1:
            raise ValueError("threads must be positive")
        self.max_new_tokens = max_new_tokens
        self.chat = chat
        self.llm = Llama(
            model_path=str(model), n_ctx=self.context_limit, n_threads=threads,
            n_threads_batch=threads, n_gpu_layers=0, seed=0, verbose=False,
        )
        if chat and not self.llm.metadata.get("tokenizer.chat_template"):
            raise ValueError("No GGUF chat template; use chat=False for raw prompts")

    def generate(self, prompt: str) -> dict:
        start = time.perf_counter()
        opts = dict(temperature=0.0, max_tokens=self.max_new_tokens, seed=0)
        if self.chat:
            data = self.llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}], **opts
            )
        else:
            data = self.llm.create_completion(prompt=prompt, **opts)
        return _result(data, self.chat, start, self.max_new_tokens, self.context_limit)


class HFBackend:
    """Hugging Face causal language model. Use a local snapshot for offline runs."""

    def __init__(self, model, max_new_tokens=32, context_limit=None, chat=True,
                 device="auto", revision=None, dtype="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.chat = chat
        self.device = device
        self.max_new_tokens = max_new_tokens
        opts = dict(revision=revision, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(model, **opts)
        if chat and not self.tokenizer.chat_template:
            raise ValueError("No chat template; use chat=False for raw prompts")
        self.model = AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=dtype, **opts
        ).to(device).eval()
        trained = getattr(self.model.config, "max_position_embeddings", None)
        self.context_limit = context_limit if context_limit is not None else (trained or 4096)
        if trained is not None and self.context_limit > trained:
            raise ValueError("Requested context exceeds model.config.max_position_embeddings")
        _limits(max_new_tokens, self.context_limit)

    def generate(self, prompt: str) -> dict:
        start = time.perf_counter()
        if self.chat:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True,
            )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=not self.chat, truncation=False,
        ).to(self.device)
        n = inputs["input_ids"].shape[1]
        _check(n, self.max_new_tokens, self.context_limit)
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=False, num_beams=1, return_dict_in_generate=False,
            )
        # Only score newly generated tokens, since the input contains the answer.
        ids = output[0, n:].tolist()
        text = self.tokenizer.decode(ids, skip_special_tokens=True)
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, (list, tuple)) else [eos]
        capped = len(ids) == self.max_new_tokens and ids[-1] not in eos
        return dict(
            text=text.strip(), prompt_tokens=n, completion_tokens=len(ids),
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
            finish_reason="length" if capped else "stop",
        )


class _NoRedirect(HTTPRedirectHandler):
    """Keep prompts on loopback, even if the server returns a redirect."""

    def redirect_request(self, *args, **kwargs):
        return None


class VLLMBackend:
    """Local OpenAI-compatible completions. No API keys, proxies or remote calls."""

    def __init__(self, model, max_new_tokens=32, context_limit=None, chat=True,
                 base_url="http://127.0.0.1:8000/v1", timeout=120):
        parsed = urlsplit(base_url)
        if (parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
                or parsed.username is not None or parsed.query or parsed.fragment
                or parsed.path.rstrip("/") != "/v1"):
            raise ValueError("Use an HTTP loopback endpoint such as http://127.0.0.1:8000/v1")
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.context_limit = 4096 if context_limit is None else context_limit
        _limits(max_new_tokens, self.context_limit)
        self.chat = chat
        self.timeout = timeout
        self.endpoint = base_url.rstrip("/") + ("/chat" if chat else "") + "/completions"
        self.opener = build_opener(ProxyHandler({}), _NoRedirect())

    def generate(self, prompt: str) -> dict:
        start = time.perf_counter()
        body = dict(model=self.model, max_tokens=self.max_new_tokens, temperature=0.0,
                    seed=0, stream=False)
        if self.chat:
            body["messages"] = [{"role": "user", "content": prompt}]
        else:
            body["prompt"] = prompt
        req = Request(self.endpoint, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.timeout) as response:
            data = json.load(response)
        return _result(data, self.chat, start, self.max_new_tokens, self.context_limit)
