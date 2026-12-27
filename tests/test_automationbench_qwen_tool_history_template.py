"""Semantic regression for Qwen3.5's assistant tool-history rendering."""

import importlib.util
import json
from pathlib import Path

import unittest
from jinja2 import Environment


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/automationbench/prepare_qwen_tool_history_template.py"
)
SPEC = importlib.util.spec_from_file_location("qwen_tool_history_template", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
helper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(helper)


class ToolHistoryTemplateTest(unittest.TestCase):
    def test_legacy_thinking_switch_and_target_content(self):
        source = (
            "{%- set ns = namespace(last_query_index=-1) %}"
            "{%- for message in messages %}"
            "{%- set content = message.content %}"
            "{%- set reasoning_content = '' %}"
            "{%- if '</think>' in content %}"
            "{%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1]|trim %}"
            "{%- set content = content.split('</think>')[-1]|trim %}"
            "{%- endif %}\n"
            + helper.LEGACY_ASSISTANT_BLOCK
            + "{{ message.action }}{{ '<|im_end|>\\n' }}{%- endfor %}\n"
            + helper.LEGACY_GENERATION_BLOCK
        )
        fixed = helper.repair_legacy_thinking_template(source)
        self.assertEqual(helper.repair_legacy_thinking_template(fixed), fixed)
        template = Environment(autoescape=False).from_string(fixed)
        closed = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertEqual(template.render(messages=[], add_generation_prompt=True,
                                         enable_thinking=False), closed)
        self.assertEqual(template.render(messages=[], add_generation_prompt=True,
                                         enable_thinking=True),
                         "<|im_start|>assistant\n<think>\n")
        action = "<tool_call>search(query=invoice)</tool_call>"
        ordinary = template.render(messages=[dict(role="assistant", content="Read the invoice first.",
                                                  action=action)], add_generation_prompt=False)
        self.assertEqual(ordinary, closed + "Read the invoice first." + action + "<|im_end|>\n")
        analysis = template.render(messages=[dict(role="assistant", content="<think>Check the date.</think>Ready.",
                                                  action=action)], add_generation_prompt=False)
        self.assertIn("<think>\nCheck the date.\n</think>\n\nReady." + action, analysis)

    def test_working_thinking_blocks_are_unchanged(self):
        source = helper.OFFICIAL_ASSISTANT_BLOCK + helper.OFFICIAL_GENERATION_BLOCK
        self.assertEqual(helper.repair_legacy_thinking_template(source), source)

    def test_partial_legacy_edit_is_reported(self):
        with self.assertRaisesRegex(ValueError, "partially edited"):
            helper.repair_legacy_thinking_template(helper.LEGACY_ASSISTANT_BLOCK)

    def test_argument_semantics(self):
        cases = [
            (None, "null"),
            (True, "true"),
            (False, "false"),
            ("None", "None"),
            ('{"q":"Jordan Lee"}', '{"q":"Jordan Lee"}'),
            ("null", "null"),
            (7, "7"),
            (1.5, "1.5"),
            ({"q": "Jordan Lee"}, '{"q": "Jordan Lee"}'),
            ([1, "x", None, False], '[1, "x", null, false]'),
        ]
        source = "{{ " + helper.ORIGINAL_EXPRESSION + " }}"
        fixed = helper.prepare_argument_template(source)
        environment = Environment(autoescape=False)
        environment.filters["tojson"] = json.dumps
        for value, expected in cases:
            with self.subTest(value=value):
                rendered = environment.from_string(fixed).render(args_value=value)
                self.assertEqual(rendered, expected)
                if value is not None and not isinstance(value, bool):
                    self.assertEqual(
                        rendered, environment.from_string(source).render(args_value=value)
                    )

    def test_already_corrected_template_is_unchanged(self):
        source = "prefix\n{{ " + helper.ORIGINAL_EXPRESSION + " }}\nsuffix"
        fixed = helper.prepare_argument_template(source)
        self.assertEqual(helper.prepare_argument_template(fixed), fixed)
        self.assertEqual(
            fixed, source.replace(helper.ORIGINAL_EXPRESSION, helper.CORRECTED_EXPRESSION)
        )

    def test_unrecognized_serializer_is_reported(self):
        with self.assertRaisesRegex(ValueError, "expected one"):
            helper.prepare_argument_template("{{ args_value }}")

    def test_leading_systems_preserve_single_and_reject_late_system(self):
        source = (
            "{%- macro render_content(content, do_vision_count, is_system=false) -%}{{ content }}{%- endmacro %}"
            "{%- if messages[0].role == 'system' %}{{ '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}{% endif %}"
            "{%- for message in messages %}\n" + helper.ORIGINAL_SYSTEM_BLOCK
            + "{%- else %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{% endif %}{% endfor %}"
            + "{{ " + helper.ORIGINAL_EXPRESSION + " }}"
        )
        fixed = helper.prepare_template(source)
        self.assertEqual(helper.prepare_template(fixed), fixed)
        def reject(message):
            raise ValueError(message)
        environment = Environment(autoescape=False)
        environment.globals["raise_exception"] = reject
        original = environment.from_string(source)
        corrected = environment.from_string(fixed)
        user = {"role": "user", "content": "Task"}
        system = {"role": "system", "content": "Original instruction"}
        memory = {"role": "system", "content": "Historical experience"}
        for messages in ([user], [system, user]):
            self.assertEqual(original.render(messages=messages, args_value=7),
                             corrected.render(messages=messages, args_value=7))
        multiple = corrected.render(messages=[system, memory, user], args_value=7)
        self.assertIn("<|im_start|>system\\nHistorical experience<|im_end|>\\n".replace("\\n", "\n"), multiple)
        with self.assertRaisesRegex(ValueError, "must be at the beginning"):
            corrected.render(messages=[system, user, memory], args_value=7)


if __name__ == "__main__":
    unittest.main()
