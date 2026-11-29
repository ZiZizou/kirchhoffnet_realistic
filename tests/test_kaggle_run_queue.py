import importlib.util
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / "scripts/kaggle/run_queue.py"
spec = importlib.util.spec_from_file_location("run_queue", MODULE)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


def test_parse_runs_fallback_and_whitespace():
    assert queue.parse_runs("", "R2", 100) == [("R2", 100)]
    assert queue.parse_runs(" R2 : 101, R3:101 , R1d:100 ", "R0", 100) == [
        ("R2", 101), ("R3", 101), ("R1d", 100)
    ]


def test_parse_runs_rejects_invalid_items():
    for value in ("R4:1", "R2", "R2:nope", "R2:1,", ":1"):
        try:
            queue.parse_runs(value, "R0", 100)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid queue {value!r}")


def test_item_budget_skip_and_clamp():
    assert queue.item_budget(10.5, 11.0, 0.0) == (True, 10.5)
    assert queue.item_budget(10.5, 11, 10.1) == (False, 0.0)
    assert queue.item_budget(10.5, 11, 1) == (True, 9.75)
    assert queue.item_budget(10.5, 5, 2) == (True, 2.75)
    assert queue.item_budget(0, 11, 1) == (True, 9.75)


def test_new_ablation_rungs_are_queueable():
    assert queue.parse_runs("R2id:100,R2nf:100,R2mm:101,R2ow:102", "R0", 1) == [
        ("R2id", 100), ("R2nf", 100), ("R2mm", 101), ("R2ow", 102)
    ]
