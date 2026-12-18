"""Tests for the 12-family parametric GPU Kernel & Distributed Comm benchmark suite."""

from __future__ import annotations

import json
from pathlib import Path

from env.prepare_dataset import export_dataset
from env.tasks import FAMILY_BUILDERS, build_task_suite, get_task_by_id


def test_suite_counts_and_families():
    suite = build_task_suite(dtype="bfloat16")
    assert len(FAMILY_BUILDERS) == 12
    assert len(suite["train"]) == 120
    assert len(suite["val"]) == 24
    assert len(suite["test"]) == 36

    all_ids = [t.task_id for split in suite.values() for t in split]
    assert len(all_ids) == len(set(all_ids)), "Duplicate task_id detected"

    # Lookup works
    sample = suite["test"][0]
    assert get_task_by_id(sample.task_id) == sample


def test_no_shape_leakage_across_splits():
    suite = build_task_suite(dtype="bfloat16")
    for fam in FAMILY_BUILDERS:
        train_shapes = {json.dumps(t.shape, sort_keys=True) for t in suite["train"] if t.family == fam}
        val_shapes = {json.dumps(t.shape, sort_keys=True) for t in suite["val"] if t.family == fam}
        test_shapes = {json.dumps(t.shape, sort_keys=True) for t in suite["test"] if t.family == fam}
        assert train_shapes.isdisjoint(val_shapes), f"train/val overlap in {fam}"
        assert train_shapes.isdisjoint(test_shapes), f"train/test overlap in {fam}"
        assert val_shapes.isdisjoint(test_shapes), f"val/test overlap in {fam}"


def test_roofline_metadata_positive():
    suite = build_task_suite(dtype="bfloat16")
    for split_tasks in suite.values():
        for t in split_tasks:
            assert t.bytes_transferred > 0
            assert t.flops > 0
            assert t.arithmetic_intensity > 0
            assert "def reference(" in t.reference_code
            assert "def make_inputs(" in t.input_gen_code


def test_export_dataset_jsonl(tmp_path: Path):
    counts = export_dataset(tmp_path, dtype="bfloat16", repeat_train=2)
    assert counts == {"train": 240, "val": 24, "test": 36}
    lines = (tmp_path / "val.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 24
    rec = json.loads(lines[0])
    assert rec["data_source"] == "kernel_rsi_rl"
    assert rec["agent_name"] == "tool_agent"
    assert rec["extra_info"]["need_tools_kwargs"] is True
    assert len(rec["prompt"]) == 2
    assert "profile_kernel" in rec["prompt"][0]["content"]
    assert rec["reward_model"]["ground_truth"]["task_id"] == rec["extra_info"]["task_id"]
