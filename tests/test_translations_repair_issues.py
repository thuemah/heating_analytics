"""Translation integrity for the repair-issue strings.

Same class of failure as ``test_translations_4d_readiness`` and the same
reason it needs its own test: every one of these reaches the user as
visible breakage in the repair card, and none of it can fail a test that
only exercises Python.  ``conftest.py`` stubs the whole repairs module,
so no test in the suite renders a single one of these strings.

What is pinned, for every repair issue:

* **Placeholder agreement.**  A placeholder a string references but the
  code does not supply renders literally as ``{real_hours}`` in the card;
  one supplied but never referenced is merely dead.  The first is the
  damaging direction.
* **Every abort reason, form error, step and menu option has a string.**
  A missing abort reason closes the dialog with an empty body while the
  repair stays on screen unexplained.  This is exactly what shipped once:
  a flow gained ``entry_not_found`` and neither language file did.  The
  keys are read out of ``repairs.py`` rather than listed, so a new one
  cannot be added without a string.
* **Key parity between ``en`` and ``nb``.**  A key missing from ``nb``
  falls back to rendering the translation key itself.
"""
import ast
import json
import re
from pathlib import Path

import pytest

COMPONENT = (
    Path(__file__).parent.parent / "custom_components" / "heating_analytics"
)
TRANSLATIONS = COMPONENT / "translations"
LANGUAGES = ("en", "nb")

# Issue key -> (fix flow class, placeholders the code supplies).  Kept as
# literals rather than imported, so a rename in the source has to be made
# deliberately here too.
SENSOR_PLACEHOLDERS = {"name", "sensor", "since"}
ISSUES = {
    "dni_dhi_outage": ("DniDhiOutageRepairFlow", {"name", "hours", "real_hours"}),
    "energy_sensor_missing": ("LostSensorRepairFlow", SENSOR_PLACEHOLDERS),
    "energy_sensor_unavailable": ("LostSensorRepairFlow", SENSOR_PLACEHOLDERS),
    "off_unit_in_use": (
        "OffUnitRepairFlow", {"name", "sensor", "kwh", "first_day", "last_day"}
    ),
}
# Issue key -> placeholders, for the issues without a fix flow.
NOTICES = {
    "invalid_mark_open": {"name", "sensor", "since"},
    "archive_write_failed": {"name", "folder", "error"},
    "archive_unreadable": {"name", "folder", "files"},
}

pytestmark = pytest.mark.parametrize("lang", LANGUAGES)
each_issue = pytest.mark.parametrize("issue_key", ISSUES)


def _issues(lang):
    return json.loads((TRANSLATIONS / f"{lang}.json").read_text())["issues"]


def _leaves(obj, prefix=""):
    """Leaf strings by key path, so parity compares structure too."""
    if not isinstance(obj, dict):
        return {prefix: obj}
    out = {}
    for k, v in obj.items():
        out |= _leaves(v, f"{prefix}.{k}" if prefix else k)
    return out


def _flow_source(class_name):
    """The flow's source, with that of its base classes in ``repairs.py``."""
    source = (COMPONENT / "repairs.py").read_text()
    classes = {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef)
    }
    assert class_name in classes, f"no class {class_name} in repairs.py"
    node = classes[class_name]
    bases = [base.id for base in node.bases if base.id in classes]
    return "\n".join([ast.get_source_segment(source, node), *map(_flow_source, bases)])


def test_every_issue_is_covered_here(lang):
    assert set(_issues(lang)) == set(ISSUES) | set(NOTICES)


@each_issue
def test_strings_reference_only_supplied_placeholders(lang, issue_key):
    """An unsupplied placeholder renders literally in the repair card."""
    supplied = ISSUES[issue_key][1]
    for path, text in _leaves(_issues(lang)[issue_key]).items():
        referenced = set(re.findall(r"\{(\w+)\}", text))
        assert referenced <= supplied, (
            f"{lang}: {path} references placeholders nothing supplies: "
            f"{referenced - supplied}"
        )


@each_issue
def test_every_key_the_flow_uses_has_a_string(lang, issue_key):
    source = _flow_source(ISSUES[issue_key][0])
    fix_flow = _issues(lang)[issue_key]["fix_flow"]

    reasons = set(re.findall(r'async_abort\(\s*reason="(\w+)"', source))
    assert reasons, "no async_abort reasons found — has the flow changed?"
    steps = set(re.findall(r'step_id="(\w+)"', source))
    assert steps, "no steps found — has the flow changed?"
    errors = set(re.findall(r'errors\["\w+"\] = "(\w+)"', source))
    options = {
        option
        for menu in re.findall(r"menu_options=\[([^\]]*)\]", source)
        for option in re.findall(r'"(\w+)"', menu)
    }

    # Both directions: a string nothing uses is a rename that missed a file.
    assert set(fix_flow["abort"]) == reasons
    assert set(fix_flow["step"]) == steps
    assert set(fix_flow.get("error", {})) == errors
    assert {
        option
        for step in fix_flow["step"].values()
        for option in step.get("menu_options", {})
    } == options


@each_issue
def test_the_explanation_is_in_the_step_that_is_shown(lang, issue_key):
    """Home Assistant shows a fixable issue's step text, never its description."""
    issue = _issues(lang)[issue_key]
    assert "description" not in issue
    steps = issue["fix_flow"]["step"]
    text = (steps.get("init") or steps["confirm"])["description"]
    assert set(re.findall(r"\{(\w+)\}", text)) == ISSUES[issue_key][1]


@pytest.mark.parametrize("issue_key", NOTICES)
def test_a_notice_without_a_fix_flow_has_its_text_in_the_description(lang, issue_key):
    issue = _issues(lang)[issue_key]
    assert set(issue) == {"title", "description"}
    assert set(re.findall(r"\{(\w+)\}", issue["description"])) == NOTICES[issue_key]


@pytest.mark.parametrize("issue_key", ["energy_sensor_missing", "energy_sensor_unavailable"])
def test_lost_sensor_text_says_what_ignoring_does(lang, issue_key):
    issue = _issues(lang)[issue_key]
    text = issue["fix_flow"]["step"]["init"]["description"]
    # Ignoring does not resume learning; the text and the receipt both say so.
    assert "10 %" in text and "10 %" in issue["fix_flow"]["abort"]["issue_ignored"]
    assert issue["fix_flow"]["step"]["replace"]["data"]["new_entity_id"]


def test_both_languages_carry_the_same_keys(lang):
    """A key missing from nb renders as the raw translation key."""
    assert set(_leaves(_issues(lang))) == set(_leaves(_issues("en")))


def test_strings_are_non_empty(lang):
    for path, text in _leaves(_issues(lang)).items():
        assert isinstance(text, str) and text.strip(), f"{lang}: {path} is empty"
