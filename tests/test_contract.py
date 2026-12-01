import ast
import json
from pathlib import Path
import pytest
from crm.systems import rng
from crm.pendulum import source_check


def test_reserved_seed_guard():
    for seed in (111001,112001):
        with pytest.raises(ValueError): rng(seed)


def test_learner_has_no_evaluator_imports():
    root=Path(__file__).resolve().parents[1]
    tree=ast.parse((root/'src/crm/identification.py').read_text())
    names=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)]
    assert not any(x and any(word in x for word in ('systems','runner','diagnostics','pendulum')) for x in names)


def test_resource_ledger_cumulative():
    path=Path(__file__).resolve().parents[1]/'results/A2/resource_ledger.jsonl'
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert rows[0]['cpu_seconds']==120
    assert all(x['cpu_seconds']>=0 for x in rows)
    assert sum(x['cpu_seconds'] for x in rows)<1800


def test_pinned_simulator_interface():
    assert source_check()['source_fixture']=='PASS'
