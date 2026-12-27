"""Redirect native synchronous auxiliary LLM transport to the current policy.

Native tool functions, prompts, parsers, model metadata and WorldState writes
remain upstream-owned. Auxiliary HTTP payloads never enter actor exchanges.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import importlib
import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace
import time
from uuid import uuid4


class LocalAuxiliaryError(RuntimeError):
    pass


class LocalAuxiliaryTransport:
    def __init__(self, *, base_url, model, api_key, max_tokens, output_dir, state,
                 seed=42, client_factory=None, http_client=None):
        self.base_url, self.model = base_url, model
        self.max_tokens, self.seed = int(max_tokens), int(seed)
        if self.max_tokens <= 0:
            raise ValueError('auxiliary output budget must be positive')
        self.output_dir, self.state = Path(output_dir), state
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state.setdefault('auxiliary_calls', [])
        self.state.setdefault('auxiliary_errors', [])
        self.active = ContextVar('automationbench_auxiliary_call', default=None)
        self.lock = Lock()
        if client_factory is None:
            from openai import OpenAI
            client_factory = OpenAI
        if http_client is None:
            import httpx
            http_client = httpx.Client(event_hooks={'request': [self._request],
                                                  'response': [self._response]})
        self.http_client = http_client
        self.client = client_factory(base_url=base_url, api_key=api_key,
                                     max_retries=0, timeout=180, http_client=http_client,
                                     default_headers={'X-AutomationBench-Role': 'auxiliary'})
        self.proxy = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self.create)))

    def _request(self, request):
        active = self.active.get()
        if active is not None:
            request.read()
            (active['directory'] / 'request.json').write_bytes(request.content)

    def _response(self, response):
        active = self.active.get()
        if active is not None:
            response.read()
            (active['directory'] / 'response.json').write_bytes(response.content)
            active['metadata']['http_status'] = response.status_code

    def create(self, **requested):
        actual = dict(requested)
        budget = actual.pop('max_completion_tokens', None)
        if budget is None:
            budget = actual.get('max_tokens')
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0):
            raise ValueError('native auxiliary output budget must be a positive integer')
        actual['model'] = self.model
        actual['max_tokens'] = min(budget, self.max_tokens) if budget is not None else self.max_tokens
        actual.setdefault('seed', self.seed)
        extra = dict(actual.get('extra_body') or {})
        extra['chat_template_kwargs'] = {**extra.get('chat_template_kwargs', {}), 'enable_thinking': False}
        actual['extra_body'] = extra
        directory = self.output_dir / uuid4().hex
        directory.mkdir()
        metadata = {'requested_model': requested.get('model'), 'actual_model': self.model,
                    'base_url': self.base_url, 'requested_max_tokens': budget,
                    'actual_max_tokens': actual['max_tokens'], 'thinking_enabled': False,
                    'request_path': str(directory / 'request.json'),
                    'response_path': str(directory / 'response.json'), 'status': 'started'}
        # This is auxiliary-only provenance. Do not add these prompts to actor data.
        (directory / 'requested-parameters.json').write_text(json.dumps(requested, ensure_ascii=False))
        started = time.monotonic()
        token = self.active.set({'directory': directory, 'metadata': metadata})
        try:
            response = self.client.chat.completions.create(**actual)
            if len(response.choices) != 1:
                raise LocalAuxiliaryError('auxiliary provider must return exactly one choice')
            choice = response.choices[0]
            metadata['finish_reason'] = choice.finish_reason
            metadata['truncated'] = choice.finish_reason == 'length'
            # Preserve native helper semantics: it consumes the provider's real
            # text (including a budget-limited result) and owns any JSON parsing.
            metadata['usage'] = response.usage.model_dump(mode='json') if response.usage else None
            metadata['status'] = 'completed'
            metadata['elapsed_seconds'] = time.monotonic() - started
            with self.lock:
                self.state['auxiliary_calls'].append(dict(metadata))
            return response
        except Exception as error:
            metadata.update(status='error', error_type=type(error).__name__, message=str(error),
                            elapsed_seconds=time.monotonic() - started)
            with self.lock:
                self.state['auxiliary_errors'].append(dict(metadata))
            raise
        finally:
            (directory / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
            self.active.reset(token)

    def close(self):
        self.client.close()


@contextmanager
def install_local_auxiliary(*, base_url, model, api_key, max_tokens, output_dir, state, seed=42):
    import openai
    # Load the native helpers before rebinding cached constructor imports. Their
    # function bodies and response-to-WorldState behavior are never replaced.
    for name in ('automationbench.tools.zapier.chatgpt.completions',
                 'automationbench.tools.api.impl.chatgpt',
                 'automationbench.tools.zapier.salesforce.query',
                 'automationbench.tools.zapier.salesforce.advanced'):
        importlib.import_module(name)
    original = openai.OpenAI
    transport = LocalAuxiliaryTransport(base_url=base_url, model=model, api_key=api_key,
                                        max_tokens=max_tokens, output_dir=output_dir,
                                        state=state, seed=seed, client_factory=original)
    def local_constructor(*args, **kwargs):
        return transport.proxy
    patched = []
    for module in list(sys.modules.values()):
        name = getattr(module, '__name__', '')
        if module is openai or name.startswith('automationbench.'):
            if getattr(module, 'OpenAI', None) is original:
                patched.append((module, original))
                module.OpenAI = local_constructor
    previous_key = os.environ.get('OPENAI_API_KEY')
    # Satisfy upstream's presence check with a non-secret local sentinel. The
    # real request key lives only in the explicitly configured local client.
    os.environ['OPENAI_API_KEY'] = 'automationbench-local-auxiliary'
    try:
        yield transport
    finally:
        for module, value in reversed(patched):
            module.OpenAI = value
        if previous_key is None:
            os.environ.pop('OPENAI_API_KEY', None)
        else:
            os.environ['OPENAI_API_KEY'] = previous_key
        transport.close()
