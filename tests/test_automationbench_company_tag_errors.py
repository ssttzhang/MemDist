"""Narrow assertion error handling; no actor, model or network required."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('company_tag_worker', ROOT / 'scripts/automationbench/native_worker.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

# Preserve the native generator's name, locals and module, which identify the
# specific proven fault rather than matching every AttributeError from scoring.
SOURCE = '''
def intercom_company_has_tag(world, assertion):
    tag = assertion.get("tag", "")
    tags = world.tags
    return bool(tags and any(t.lower() == tag.lower() for t in tags))
def intercom_company_not_has_tag(world, assertion):
    return not intercom_company_has_tag(world, assertion)
def intercom_company_exists(world, assertion):
    tag = assertion.get("tag")
    if tag is not None:
        tags = world.tags
        if not tags or not any(t.lower() == tag.lower() for t in tags):
            return False
    return True
'''


def registry():
    namespace = {'__name__': 'automationbench.rubric.assertions.support_apps'}
    exec(compile(SOURCE, '/fixture/support_apps.py', 'exec'), namespace)

    class Registry:
        errors = 0
        handlers = namespace

        @classmethod
        def check(cls, world, assertion):
            try:
                return cls.handlers[assertion['type']](world, assertion)
            except (AttributeError, TypeError, KeyError):
                cls.errors += 1
                raise

    return Registry


@pytest.mark.parametrize('kind', ['intercom_company_has_tag', 'intercom_company_not_has_tag', 'intercom_company_exists'])
@pytest.mark.parametrize('tags', [[['priority']], [['bad'], 'priority']])
def test_known_error_is_failed_whole_assertion_and_original_records_error(tmp_path, kind, tags):
    cls = registry()
    original = cls.__dict__['check']
    path = tmp_path / 'audit.jsonl'
    with worker.company_tag_list_assertion_errors(cls, path):
        assert cls.check(NS(tags=tags), {'type': kind, 'tag': 'priority'}) is False
    assert cls.errors == 1
    assert cls.__dict__['check'] is original
    assert json.loads(path.read_text())['assertion_type'] == kind


@pytest.mark.parametrize('kind', ['intercom_company_has_tag', 'intercom_company_not_has_tag', 'intercom_company_exists'])
@pytest.mark.parametrize('tags', [[], ['bad'], ['priority'], ['PRIORITY'], ['priority', ['bad']]])
def test_every_originally_scoreable_result_is_unchanged(tmp_path, kind, tags):
    cls = registry()
    world, assertion = NS(tags=tags), {'type': kind, 'tag': 'priority'}
    expected = cls.check(world, assertion)
    with worker.company_tag_list_assertion_errors(cls, tmp_path / 'audit'):
        assert cls.check(world, assertion) is expected
    assert cls.errors == 0
    assert not (tmp_path / 'audit').exists()


@pytest.mark.parametrize('world, assertion, error', [
    (NS(tags=[7]), {'type': 'intercom_company_has_tag', 'tag': 'priority'}, AttributeError),
    (NS(tags=[['bad']]), {'type': 'intercom_company_has_tag', 'tag': []}, AttributeError),
    (NS(tags=['priority']), {'type': 'intercom_company_has_tag', 'tag': []}, AttributeError),
    (NS(tags=[['bad']]), {'type': 'unknown', 'tag': 'priority'}, KeyError),
])
def test_other_faults_propagate_and_restore_registry(tmp_path, world, assertion, error):
    cls = registry()
    original = cls.__dict__['check']
    with pytest.raises(error):
        with worker.company_tag_list_assertion_errors(cls, tmp_path / 'audit'):
            cls.check(world, assertion)
    assert cls.__dict__['check'] is original
    assert not (tmp_path / 'audit').exists()


def test_same_error_in_other_handler_does_not_match(tmp_path):
    cls = registry()
    def unrelated(world, assertion):
        return [].lower()
    cls.handlers['intercom_company_has_tag'] = unrelated
    with worker.company_tag_list_assertion_errors(cls, tmp_path / 'audit'):
        with pytest.raises(AttributeError):
            cls.check(NS(tags=[]), {'type': 'intercom_company_has_tag', 'tag': 'priority'})
