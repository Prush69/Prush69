"""Contract tests run offline without GPU, model weights, or third-party imports."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from position_lab.backends import GGUFBackend, HFBackend, VLLMBackend


def response():
    return {
        "choices": [{"text": " raw ", "message": {"content": " chat "},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    }


class TestBackends(unittest.TestCase):
    def test_vllm_chat_and_raw(self):
        for chat in (True, False):
            engine = VLLMBackend("example", chat=chat, context_limit=12, max_new_tokens=2)
            engine.opener = MagicMock()
            engine.opener.open.return_value = io.BytesIO(json.dumps(response()).encode())
            result = engine.generate("hello")
            request = engine.opener.open.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["max_tokens"], 2)
            self.assertEqual("messages" in body, chat)
            self.assertEqual("/chat/" in request.full_url, chat)
            self.assertEqual(result["text"], "chat" if chat else "raw")
            self.assertEqual(result["completion_tokens"], 2)

    def test_vllm_bounds(self):
        for url in ("http://example.com/v1", "http://user@localhost/v1",
                    "http://127.0.0.1@example.org/v1", "file:///v1"):
            with self.assertRaises(ValueError):
                VLLMBackend("m", base_url=url)
        with self.assertRaises(ValueError):
            VLLMBackend("m", max_new_tokens=0)
        engine = VLLMBackend("m", context_limit=12, max_new_tokens=3)
        engine.opener = MagicMock()
        engine.opener.open.return_value = io.BytesIO(json.dumps(response()).encode())
        with self.assertRaisesRegex(ValueError, "truncated"):
            engine.generate("x")

    def test_gguf_contract(self):
        llama_cpp = MagicMock()
        llama = llama_cpp.Llama.return_value
        llama.metadata = {"tokenizer.chat_template": "template"}
        llama.create_chat_completion.return_value = response()
        with patch.dict("sys.modules", {"llama_cpp": llama_cpp}):
            engine = GGUFBackend("model.gguf", max_new_tokens=2)
            self.assertEqual(engine.generate("x")["text"], "chat")
            self.assertEqual(llama.create_chat_completion.call_args.kwargs["seed"], 0)
            llama.metadata = {}
            with self.assertRaisesRegex(ValueError, "template"):
                GGUFBackend("model.gguf")

    def test_hf_never_scores_input(self):
        hf = MagicMock()
        tok = hf.AutoTokenizer.from_pretrained.return_value
        tok.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 10))}
        tok.decode.return_value = " answer "
        model = hf.AutoModelForCausalLM.from_pretrained.return_value.to.return_value.eval.return_value
        model.config.max_position_embeddings = 1024
        model.generation_config.eos_token_id = [99, 100]
        output = model.generate.return_value
        output.__getitem__.return_value.tolist.return_value = [55, 99]
        with patch.dict("sys.modules", {"torch": MagicMock(), "transformers": hf}):
            engine = HFBackend("m", max_new_tokens=2, device="cpu")
            result = engine.generate("x")
            output.__getitem__.assert_called_once_with((0, slice(10, None)))
            tok.decode.assert_called_once_with([55, 99], skip_special_tokens=True)
            self.assertFalse(tok.call_args.kwargs["add_special_tokens"])
            self.assertFalse(tok.call_args.kwargs["truncation"])
            self.assertFalse(model.generate.call_args.kwargs["do_sample"])
            self.assertEqual(result["text"], "answer")
            self.assertEqual(result["finish_reason"], "stop")
            engine.context_limit = 11
            with self.assertRaisesRegex(ValueError, "truncated"):
                engine.generate("too long")
            model.generate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
