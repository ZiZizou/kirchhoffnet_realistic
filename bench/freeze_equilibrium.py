"""Freeze the three equilibrium benchmarks (lms_eq, lasso, heat1d) into bench/data.

Usage: python -m bench.freeze_equilibrium
Each benchmark writes data/<name>.npz and merges its entry into data/manifest.json,
keeping existing friedman1/friedman2/smooth2d entries.
"""
import json

try:
    from bench import streaming_equalizer, lasso, heat1d
except ImportError:  # executed as a script from inside bench/
    import streaming_equalizer, lasso, heat1d


def main():
    out = {}
    for mod in (streaming_equalizer, lasso, heat1d):
        entry = mod.freeze()
        out[mod.NAME] = {"shapes": entry["shapes"], "array_sha256": entry["array_sha256"]}
        print(mod.NAME, "frozen:", json.dumps(entry["shapes"]))
    return out


if __name__ == "__main__":
    main()
