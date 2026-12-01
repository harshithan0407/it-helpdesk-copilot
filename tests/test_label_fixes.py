"""Tests for the fix-labelling pipeline, with a fake LLM (free, offline)."""
import json
import random
import re
from types import SimpleNamespace

import pandas as pd
import pytest

import config
import label_fixes as lf
from prepare_data import fix_mask

FIXES = ["Please restart the {x} and update the driver.", "We have reset your {x} password; log in again.",
         "Clear the {x} cache and reinstall the latest version.", "Disable the {x} firewall rule and reconnect."]
NO_FIXES = ["Please provide your account number and a time for a callback about the {x}.",
            "We are investigating the {x} issue and will contact you.", "Could you share the {x} error logs?",
            "Thank you for reporting the {x} problem. We will look into it."]
THINGS = ["VPN", "printer", "laptop", "Outlook", "router", "Teams", "SSO", "monitor", "server", "Wi-Fi"]


@pytest.fixture(autouse=True)
def raw_tickets():
    """A raw file with clearly fixable and clearly non-fix answers."""
    rng, rows = random.Random(0), []
    for i, thing in enumerate(THINGS * 3):
        for tmpl, is_fix in [(t, True) for t in FIXES] + [(t, False) for t in NO_FIXES]:
            rows.append({"subject": f"{thing} issue {i}", "body": f"My {thing} has a problem, case {i} {rng.random()}",
                         "answer": tmpl.format(x=f"{thing} #{i}"), "queue": "IT Support", "language": "en",
                         "type": "Incident", "priority": "low"})
    pd.DataFrame(rows).to_csv(config.DATA_RAW / "tickets_raw.csv", index=False)
    for p in (lf.LABELS_CSV, lf.CACHE, config.FIX_CLASSIFIER):
        p.unlink(missing_ok=True)
    yield


class FakeLabeller:
    """Labels like a sensible LLM would: real fix if it gives an action / says it's resolved."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature):
        self.calls += 1
        items = re.findall(r"^(\d+)\. (.*)$", messages[0]["content"], re.M)
        out = [{"id": int(i), "fix": bool(re.search(r"restart|reset|reinstall|disable", t, re.I)), "why": "x"} for i, t in items]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Here:\n" + json.dumps(out)))])


def test_parse_batch_handles_prose_and_string_bools():
    got = lf.parse_batch('Sure! [{"id": 1, "fix": "true", "why": "a"}, {"id": 2, "fix": false}]', 2)
    assert got == {1: (True, "a"), 2: (False, "")}
    with pytest.raises(ValueError):
        lf.parse_batch('[{"id": 1, "fix": true}]', 2)  # missing a label


def test_label_train_and_use_classifier(capsys):
    fake = FakeLabeller()
    lf.cmd_label(SimpleNamespace(n=200, batch=10, pause=0), client=(fake, "fake"))
    labels = pd.read_csv(lf.LABELS_CSV)
    assert len(labels) > 50 and 0.3 < labels["llm_fix"].mean() < 0.7
    calls = fake.calls

    lf.cmd_label(SimpleNamespace(n=200, batch=10, pause=0), client=(fake, "fake"))
    assert fake.calls == calls  # second run is fully cached: no new LLM calls

    lf.cmd_train(SimpleNamespace())
    assert config.FIX_CLASSIFIER.exists()
    report = lf.REPORT.read_text()
    assert "keyword rule" in report and "classifier" in report

    answers = pd.Series(["Please restart the VPN #99 and update the driver.",
                         "Please provide your account number and a time for a callback about the VPN #99."])
    assert fix_mask(answers, "classifier").tolist() == [True, False]


def test_human_labels_override_llm():
    lf.cmd_label(SimpleNamespace(n=200, batch=10, pause=0), client=(FakeLabeller(), "fake"))
    labels = pd.read_csv(lf.LABELS_CSV)
    labels["human_fix"] = labels["human_fix"].astype(object)
    labels.loc[labels.index[:10], "human_fix"] = labels.loc[labels.index[:10], "llm_fix"]
    labels.to_csv(lf.LABELS_CSV, index=False)
    acc, kappa, n = lf.report_agreement(lf.load_labels())
    assert n == 10 and acc == 1.0
