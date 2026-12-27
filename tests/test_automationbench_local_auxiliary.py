"""Local auxiliary routing and budget unit tests without model calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location('local_auxiliary_test', Path(__file__).resolve().parents[1] / 'scripts/automationbench/local_auxiliary.py')
aux = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aux)


class LocalAuxiliaryTests(unittest.TestCase):
    def make(self, root, *, finish='stop'):
        self.calls = []
        def create(**kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish,
                message=SimpleNamespace(content='generated fixture text'))],
                usage=SimpleNamespace(model_dump=lambda **kw: {'prompt_tokens': 12, 'completion_tokens': 3, 'total_tokens': 15}))
        def factory(**kwargs):
            self.configuration = kwargs
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None)
        self.state = {}
        return aux.LocalAuxiliaryTransport(base_url='http://127.0.0.1:19020/v1', model='current-student',
            api_key='private-local-key', max_tokens=4096, output_dir=root, state=self.state,
            seed=17, client_factory=factory, http_client=object())

    def test_current_model_native_prompt_and_bounded_budget(self):
        with tempfile.TemporaryDirectory() as root:
            transport = self.make(root)
            messages = [{'role': 'user', 'content': 'native helper prompt'}]
            result = transport.create(model='gpt-4o', messages=messages, max_completion_tokens=1000,
                                      response_format={'type': 'json_object'})
            call = self.calls[0]
            self.assertEqual(call['model'], 'current-student')
            self.assertEqual(call['messages'], messages)
            self.assertEqual(call['max_tokens'], 1000)
            self.assertNotIn('max_completion_tokens', call)
            self.assertFalse(call['extra_body']['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(call['response_format'], {'type': 'json_object'})
            self.assertEqual(result.choices[0].message.content, 'generated fixture text')
            record = self.state['auxiliary_calls'][0]
            self.assertEqual(record['requested_model'], 'gpt-4o')
            self.assertEqual(record['actual_model'], 'current-student')
            self.assertNotIn('private-local-key', json.dumps(record))
            transport.create(model='gpt-5-mini', messages=messages, max_tokens=9000)
            self.assertEqual(self.calls[1]['max_tokens'], 4096)
            transport.create(model='gpt-5-mini', messages=messages)
            self.assertEqual(self.calls[2]['max_tokens'], 4096)

    def test_budget_limited_auxiliary_text_keeps_native_semantics(self):
        with tempfile.TemporaryDirectory() as root:
            transport = self.make(root, finish='length')
            result = transport.create(model='gpt-4o', messages=[{'role': 'user', 'content': 'native'}])
            self.assertEqual(result.choices[0].message.content, 'generated fixture text')
            self.assertFalse(self.state['auxiliary_errors'])
            self.assertTrue(self.state['auxiliary_calls'][0]['truncated'])
            self.assertEqual(self.state['auxiliary_calls'][0]['finish_reason'], 'length')


if __name__ == '__main__':
    unittest.main()
