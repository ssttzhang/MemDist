"""Message budgeting counts token IDs rather than mapping keys."""

from collections.abc import Mapping

from memdist.benchmarks.automationbench.session import NativeTokenizerCounter


def test_mapping_default_tokenizer_gets_explicit_list_request():
    calls = []
    ids = list(range(37))

    class Tokenizer:
        def apply_chat_template(self, messages, *, return_dict=True, **kwargs):
            calls.append((messages, return_dict, kwargs))
            return {"input_ids": ids, "attention_mask": [1] * len(ids)} if return_dict else ids

    counter = NativeTokenizerCounter.__new__(NativeTokenizerCounter)
    counter.tokenizer = Tokenizer()
    messages = [{"role": "user", "content": "request"}]
    assert len(counter.tokenizer.apply_chat_template(messages)) == 2
    assert counter.count_messages(messages) == 37
    assert calls[-1] == (
        messages,
        False,
        {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
        },
    )


def test_real_hf_mapping_default_counts_exact_input_ids():
    import inspect

    import transformers
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template="{% for message in messages %}{{ message['content'] }} {% endfor %}",
    )
    messages = [{"role": "user", "content": "hello world hello world hello"}]
    default = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    assert (
        inspect.signature(tokenizer.apply_chat_template).parameters["return_dict"].default is True
    )
    assert isinstance(default, Mapping), transformers.__version__
    assert len(default) == 2
    counter = NativeTokenizerCounter.__new__(NativeTokenizerCounter)
    counter.tokenizer = tokenizer
    assert counter.count_messages(messages) == len(default["input_ids"]) == 5
