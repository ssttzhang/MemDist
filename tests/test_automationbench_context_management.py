"""Regression coverage for the optional native API history policy."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    'automationbench_context_management',
    Path(__file__).resolve().parents[1] / 'scripts/automationbench/context_management.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    definition = {'id': 'contact.read', 'method': 'GET', 'description': 'Read a contact.',
                  'url': '/contacts/{id}', 'parameters': {'id': {'type': 'string'}}}
    messages = [{'role': 'system', 'content': 'Native instructions'},
                {'role': 'system', 'content': '<automationbench_retrieved_memory>memory</automationbench_retrieved_memory>'},
                {'role': 'user', 'content': 'Task'}]
    for index in range(9):
        name = 'api_fetch' if index == 2 else 'api_search'
        messages.extend([
            {'role': 'assistant', 'content': f'Thought {index}', 'tool_calls': [
                {'id': str(index), 'type': 'function', 'function': {'name': name, 'arguments': '{"query":"contact"}'}}]},
            {'role': 'tool', 'tool_call_id': str(index),
             'content': json.dumps({'results': [definition], 'query': 'contact', 'total': 1})}])
    return {'messages': messages, 'temperature': .4, 'seed': 1001, 'max_tokens': 4096,
            'tools': [{'type': 'function', 'function': {'name': 'api_search'}}]}


class ContextManagementTests(unittest.TestCase):
    def test_only_old_search_bodies_change_and_recent_five_stay_full(self):
        original = fixture()
        saved = copy.deepcopy(original)
        result, stats = module.compact_api_search_history(original)
        self.assertEqual(original, saved)
        self.assertEqual({k: v for k, v in result.items() if k != 'messages'},
                         {k: v for k, v in original.items() if k != 'messages'})
        self.assertEqual(result['messages'][11:], original['messages'][11:])
        changed = []
        for index, (before, after) in enumerate(zip(original['messages'], result['messages'])):
            if before != after:
                changed.append(index)
                self.assertEqual({k: v for k, v in before.items() if k != 'content'},
                                 {k: v for k, v in after.items() if k != 'content'})
                payload = json.loads(after['content'])
                self.assertEqual(payload['query'], 'contact')
                self.assertEqual(payload['results'][0]['id'], 'contact.read')
        self.assertEqual(changed, [4, 6, 10])
        self.assertEqual(stats['deduplicated_definitions'], 2)
        self.assertEqual(stats['compacted_definitions'], 1)
        self.assertEqual(json.loads(result['messages'][4]['content'])['results'][0],
                         {'id': 'contact.read', 'method': 'GET', 'description': 'Read a contact.', 'url': '/contacts/{id}'})

    def test_changed_definition_is_not_treated_as_duplicate(self):
        original = fixture()
        payload = json.loads(original['messages'][6]['content'])
        payload['results'][0]['parameters']['id']['type'] = 'integer'
        original['messages'][6]['content'] = json.dumps(payload)
        result, stats = module.compact_api_search_history(original)
        self.assertEqual(stats['compacted_definitions'], 2)
        self.assertNotIn('summary', json.loads(result['messages'][6]['content'])['results'][0])

    def test_short_history_is_unchanged(self):
        original = fixture()
        original['messages'] = original['messages'][:11]
        result, stats = module.compact_api_search_history(original)
        self.assertEqual(result, original)
        self.assertEqual(stats['changed_search_messages'], 0)

    def test_unknown_search_payloads_are_kept(self):
        for content in ['not-json', '[]', '{"error":"query failed"}', None, '{"results":[42,{"name":"no id"}]}']:
            with self.subTest(content=content):
                original = fixture()
                original['messages'][4]['content'] = content
                result, _ = module.compact_api_search_history(original)
                self.assertEqual(result['messages'][4], original['messages'][4])

    def test_input_and_memory_are_not_mutated(self):
        original = fixture()
        result, _ = module.compact_api_search_history(original)
        result['messages'][0]['content'] = 'changed'
        self.assertEqual(original['messages'][0]['content'], 'Native instructions')


class AppendOnlyDeduplicationTests(unittest.TestCase):
    def test_each_appended_request_preserves_previously_sent_messages(self):
        original = fixture()
        previous = []
        for length in range(1, len(original['messages']) + 1):
            request = copy.deepcopy(original)
            request['messages'] = request['messages'][:length]
            result, _ = module.deduplicate_api_search_history(request)
            self.assertEqual(result['messages'][:len(previous)], previous)
            previous = result['messages']
        self.assertNotEqual(previous, original['messages'])

    def test_first_definition_and_non_search_messages_remain_complete(self):
        original = fixture()
        saved = copy.deepcopy(original)
        result, stats = module.deduplicate_api_search_history(original)
        self.assertEqual(original, saved)
        self.assertEqual(result['messages'][4], original['messages'][4])
        self.assertEqual(result['messages'][8], original['messages'][8])
        self.assertEqual(stats['deduplicated_definitions'], 7)
        self.assertGreater(stats['removed_characters'], 0)
        for before, after in zip(original['messages'], result['messages']):
            self.assertEqual({k: v for k, v in before.items() if k != 'content'},
                             {k: v for k, v in after.items() if k != 'content'})
            if before['role'] != 'tool':
                self.assertEqual(before, after)
        self.assertEqual({k: v for k, v in result.items() if k != 'messages'},
                         {k: v for k, v in original.items() if k != 'messages'})
        reference = json.loads(result['messages'][6]['content'])['results'][0]
        self.assertEqual(reference['id'], 'contact.read')
        self.assertIn('tool result 0, results[0]', reference['summary'])

    def test_modified_definition_is_full_and_later_original_points_to_first(self):
        original = fixture()
        payload = json.loads(original['messages'][6]['content'])
        payload['results'][0]['parameters']['id']['type'] = 'integer'
        original['messages'][6]['content'] = json.dumps(payload)
        result, stats = module.deduplicate_api_search_history(original)
        self.assertEqual(result['messages'][6], original['messages'][6])
        self.assertEqual(stats['deduplicated_definitions'], 6)
        self.assertIn('tool result 0, results[0]',
                      json.loads(result['messages'][10]['content'])['results'][0]['summary'])

    def test_retry_and_independent_episode_are_deterministic(self):
        original = fixture()
        first, _ = module.deduplicate_api_search_history(original)
        second, _ = module.deduplicate_api_search_history(original)
        self.assertEqual(first, second)
        original['messages'] = original['messages'][:5]
        third, stats = module.deduplicate_api_search_history(original)
        self.assertEqual(third, original)
        self.assertEqual(stats['deduplicated_definitions'], 0)

    def test_unknown_results_and_small_definitions_are_retained(self):
        for content in ['not-json', '[]', '{"error":"failed"}', None,
                        '{"results":[42,{"name":"no id"},{"id":"tiny"}]}']:
            with self.subTest(content=content):
                original = fixture()
                for index in [4, 6, 10]:
                    original['messages'][index]['content'] = content
                result, _ = module.deduplicate_api_search_history(original)
                for index in [4, 6, 10]:
                    self.assertEqual(result['messages'][index], original['messages'][index])


if __name__ == '__main__':
    unittest.main()
