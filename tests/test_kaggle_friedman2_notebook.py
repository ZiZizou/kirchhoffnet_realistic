import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "scripts/kaggle/build_friedman2_notebook.py"
NOTEBOOK = ROOT / "notebooks/kaggle_friedman2.ipynb"


def load_notebook():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_generated_cells_are_ast_valid():
    nb = load_notebook()
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))


def test_clone_cell_matches_existing_generator():
    source = (ROOT / "scripts/kaggle/build_notebook.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    expected = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "cell" and len(node.args) >= 2:
            if isinstance(node.args[0], ast.Constant) and node.args[0].value == "code":
                value = node.args[1]
                if isinstance(value, ast.Constant) and "UserSecretsClient" in value.value:
                    expected = value.value
                    break
    assert expected is not None
    actual = next("".join(c["source"]) for c in load_notebook()["cells"] if c["cell_type"] == "code" and "UserSecretsClient" in "".join(c["source"]))
    assert actual == expected


def test_recipe_queue_and_hw_variant():
    cells = "\n".join("".join(c["source"]) for c in load_notebook()["cells"])
    for flag in ("--problem", "friedman2", "--target-noise-std", "--num-hidden", "--small-world-k", "--t-span", "--num-steps", "--vca-rank", "--boundary-fan-out", "--temporal-readout", "--freeze-read", "--vca-separate-core-bus", "--no-early-stop", "--batch-size", "--gm-max", "--isat-max", "--device-l2-lambda", "--grad-log-every", "--validate-every"):
        assert flag in cells
    assert '"F2hw": "phase3a_full"' in cells
    assert "--hw-preset" in cells and "KNB_RUNS" in cells


def test_queue_parser_rejects_bad_items():
    nb = load_notebook()
    source = "\n".join("".join(c["source"]) for c in nb["cells"])
    start = source.index("def parse_runs(value):")
    end = source.index("\nRECIPE =", start)
    namespace = {"os": __import__("os"), "VARIANTS": {"F2": None, "F2hw": "phase3a_full"}, "DEFAULT_RUNS": "F2:0"}
    exec(compile(ast.Module(body=ast.parse(source[start:end]).body, type_ignores=[]), "queue", "exec"), namespace)
    parse_runs = namespace["parse_runs"]
    assert parse_runs("F2:0,F2hw:2") == [("F2", 0), ("F2hw", 2)]
    for bad in ("NOPE:0", "F2:x", "F2:-1", "F2:0,,F2hw:1", "F2:0:1"):
        try:
            parse_runs(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid queue: {bad}")


def test_regeneration_is_byte_identical():
    subprocess.check_call([sys.executable, str(GENERATOR)], cwd=ROOT)
    first = NOTEBOOK.read_bytes()
    subprocess.check_call([sys.executable, str(GENERATOR)], cwd=ROOT)
    second = NOTEBOOK.read_bytes()
    assert first == second
