"""Service names, descriptions and choices, in every language.

The texts live in ``translations/*.json`` alone; ``services.yaml`` holds the
form.  Nothing in Python reads either, so a missing string reaches the user
as a raw key and no other test notices.
"""
import ast
import json
import re
from pathlib import Path

import pytest
import yaml

COMPONENT = Path(__file__).parent.parent / "custom_components" / "heating_analytics"
LANGUAGES = sorted(p.stem for p in (COMPONENT / "translations").glob("*.json"))
SERVICES = yaml.safe_load((COMPONENT / "services.yaml").read_text(encoding="utf-8"))

# For experts: marked in the name, so nobody has to try one to find out.
ADVANCED = {
    "apply_implied_coefficient",
    "apply_obstruction_gate",
    "batch_fit_solar",
    "batch_fit_solar_4d",
    "calibrate_unit_thresholds",
    "fit_solar_obstruction",
    "reset_tobit_live_state",
    "set_experimental_tobit_live_learner",
    "set_tobit_live_entities",
}
# Used by a select in the config flow, not by a service; see
# ``test_archive_config_and_repairs``.
CONFIG_FLOW_SELECTORS = {"hourly_log_retention"}
ADVANCED_MARK = {"en": "(advanced)", "nb": "(avansert)"}

each_language = pytest.mark.parametrize("lang", LANGUAGES)


def _strings(lang):
    path = COMPONENT / "translations" / f"{lang}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _form(service):
    """The service's fields and sections; a section holds fields of its own."""
    fields, sections = {}, {}
    for key, value in (SERVICES[service].get("fields") or {}).items():
        if "fields" in value:
            sections[key] = value
            fields |= value["fields"]
        else:
            fields[key] = value
    return fields, sections


def _selects():
    """Every select field as ``(translation key, options)``."""
    for service in SERVICES:
        for field in _form(service)[0].values():
            if select := (field.get("selector") or {}).get("select"):
                yield select.get("translation_key"), select["options"]


def _registered():
    """Service name -> the keys of its schema, read out of ``__init__.py``."""
    tree = ast.parse((COMPONENT / "__init__.py").read_text(encoding="utf-8"))
    values = {
        node.targets[0].id: node.value
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    return {
        values[row.elts[0].id].value: {
            marker.args[0].value: marker.func.attr == "Required"
            for marker in values[row.elts[2].id].args[0].keys
        }
        for row in values["SERVICES"].elts
    }


def _leaves(obj, prefix=()):
    if not isinstance(obj, dict):
        return {prefix: obj}
    return {k: v for key, value in obj.items() for k, v in _leaves(value, (*prefix, key)).items()}


def test_every_service_has_a_form():
    assert set(SERVICES) == set(_registered())


@pytest.mark.parametrize("service", SERVICES)
def test_the_form_matches_what_the_service_accepts(service):
    """A field the schema lacks fails the call, and a required one the form
    calls optional does so only after the user has pressed the button."""
    schema = _registered()[service]
    fields, _ = _form(service)

    assert set(fields) <= set(schema)
    for key, required in schema.items():
        if required:
            assert fields[key].get("required") is True, key


@each_language
def test_every_text_is_there_and_none_is_left_over(lang):
    strings = _strings(lang)
    services = strings["services"]
    assert set(services) == set(SERVICES)
    for service, texts in services.items():
        fields, sections = _form(service)
        assert set(texts["fields"]) == set(fields), service
        assert set(texts.get("sections", {})) == set(sections), service
        assert {"name", "description"} <= set(texts), service
        for field, text in texts["fields"].items():
            assert set(text) == {"name", "description"}, (service, field)

    options = {
        key: set(values["options"])
        for key, values in strings["selector"].items()
        if key not in CONFIG_FLOW_SELECTORS
    }
    assert options == {key: set(values) for key, values in _selects()}
    assert all(
        isinstance(text, str) and text.strip()
        for text in _leaves({k: strings[k] for k in ("services", "selector")}).values()
    )


def test_texts_are_not_repeated_in_services_yaml():
    for service, definition in SERVICES.items():
        for part in (definition, *_form(service)[0].values(), *_form(service)[1].values()):
            assert not {"name", "description"} & set(part), service


@each_language
def test_texts_survive_message_formatting(lang):
    """The frontend reads each text as a message format: a brace starts a
    placeholder and ``<`` a tag, and the text is then not shown at all."""
    strings = _strings(lang)
    for path, text in _leaves({k: strings[k] for k in ("services", "selector")}).items():
        assert not re.search(r"[{}<>]", text), path


@each_language
def test_expert_services_are_marked(lang):
    marked = {
        service for service, texts in _strings(lang)["services"].items()
        if ADVANCED_MARK[lang] in texts["name"]
    }
    assert marked == ADVANCED


@each_language
def test_services_mentioned_by_name_exist(lang):
    """Texts point to each other by the name the user sees."""
    strings = _strings(lang)
    names = {
        texts["name"].replace(ADVANCED_MARK[lang], "").strip()
        for texts in strings["services"].values()
    }
    mentioned = {
        name
        for path, text in _leaves(strings["services"]).items()
        for name in re.findall(r"(?<!\*)\*([^*]+)\*(?!\*)", text)
    } - {"Period Comparison"}
    mentioned |= set(re.findall(r"'Heating Analytics: ([^']+)'", json.dumps(strings, ensure_ascii=False)))

    assert mentioned and mentioned <= names
