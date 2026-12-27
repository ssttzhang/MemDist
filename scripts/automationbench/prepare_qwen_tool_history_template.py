#!/usr/bin/env python3
"""Prepare Qwen3.5 thinking controls, JSON tool history and system Memory.

This corrects argument rendering and supports additional leading system turns.
It does not repair generated arguments, merge provider messages or change tools.
"""

from __future__ import annotations

import argparse
from pathlib import Path


ORIGINAL_EXPRESSION = (
    "args_value | tojson | safe if args_value is mapping or "
    "(args_value is sequence and args_value is not string) else args_value | string"
)
CORRECTED_EXPRESSION = (
    "args_value | tojson | safe if args_value is none or args_value is boolean or "
    "args_value is mapping or (args_value is sequence and args_value is not string) "
    "else args_value | string"
)
ORIGINAL_SYSTEM_BLOCK = '''    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {{- raise_exception('System message must be at the beginning.') }}
        {%- endif %}'''
CORRECTED_SYSTEM_BLOCK = '''    {%- if message.role == "system" %}
        {%- if not loop.first %}
            {%- if loop.previtem.role != "system" %}
                {{- raise_exception('System message must be at the beginning.') }}
            {%- endif %}
            {%- set system_content = render_content(message.content, false, true)|trim %}
            {{- '<|im_start|>system\\n' + system_content + '<|im_end|>\\n' }}
        {%- endif %}'''

# A legacy local 27B template extracted reasoning_content but omitted it from
# assistant turns, and removed the generation-time enable_thinking branch.
LEGACY_ASSISTANT_BLOCK = '''        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}'''
OFFICIAL_ASSISTANT_BLOCK = '''        {%- if loop.index0 > ns.last_query_index %}
            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content + '\\n</think>\\n\\n' + content }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\\n' + content }}
        {%- endif %}'''
LEGACY_GENERATION_BLOCK = '''{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}

{%- endif %}'''
OFFICIAL_GENERATION_BLOCK = '''{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}
{%- endif %}'''


def repair_legacy_thinking_template(template: str) -> str:
    """Restore the two known 27B edits; leave working templates unchanged."""
    if LEGACY_ASSISTANT_BLOCK not in template:
        return template
    if (template.count(LEGACY_ASSISTANT_BLOCK) != 1
            or template.count(LEGACY_GENERATION_BLOCK) != 1
            or "enable_thinking" in template):
        raise ValueError("unrecognized partially edited Qwen thinking template")
    return template.replace(LEGACY_ASSISTANT_BLOCK, OFFICIAL_ASSISTANT_BLOCK, 1).replace(
        LEGACY_GENERATION_BLOCK, OFFICIAL_GENERATION_BLOCK, 1
    )


def prepare_argument_template(template: str) -> str:
    """Correct the known serializer, or retain its already corrected version."""
    original_count = template.count(ORIGINAL_EXPRESSION)
    corrected_count = template.count(CORRECTED_EXPRESSION)
    if original_count == 0 and corrected_count == 1:
        return template
    if original_count != 1 or corrected_count:
        raise ValueError("expected one Qwen3.5 tool-history argument serializer")
    return template.replace(ORIGINAL_EXPRESSION, CORRECTED_EXPRESSION, 1)


def prepare_template(template: str) -> str:
    """Restore thinking controls, tool history and consecutive leading systems."""
    template = repair_legacy_thinking_template(template)
    template = prepare_argument_template(template)
    original_count = template.count(ORIGINAL_SYSTEM_BLOCK)
    corrected_count = template.count(CORRECTED_SYSTEM_BLOCK)
    if original_count == 0 and corrected_count == 1:
        return template
    if original_count != 1 or corrected_count:
        raise ValueError("expected one Qwen3.5 system-message rendering block")
    return template.replace(ORIGINAL_SYSTEM_BLOCK, CORRECTED_SYSTEM_BLOCK, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source chat_template.jinja")
    parser.add_argument("destination", type=Path, help="private output Jinja file")
    args = parser.parse_args()
    if args.source.resolve() == args.destination.resolve():
        parser.error("destination must differ from the source template")
    corrected = prepare_template(args.source.read_text(encoding="utf-8"))
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_text(corrected, encoding="utf-8")
    print(f"Prepared private tool-history template: {args.destination}")


if __name__ == "__main__":
    main()
