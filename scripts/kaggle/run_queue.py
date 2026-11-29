"""Pure parsing and wall-clock budget helpers for Kaggle notebook queues."""

VALID_RUNGS = ("R0", "R1", "R1d", "R2", "R3", "R2id", "R2nf", "R2mm", "R2ow")


def parse_runs(value: str, default_rung: str, default_seed: int) -> list[tuple[str, int]]:
    """Parse comma-separated RUNG:SEED entries, or use the legacy single run."""
    if not value.strip():
        if default_rung not in VALID_RUNGS:
            raise ValueError(f"unknown rung: {default_rung}")
        return [(default_rung, int(default_seed))]
    runs = []
    for item in value.split(","):
        item = item.strip()
        if not item or item.count(":") != 1:
            raise ValueError(f"malformed run item: {item!r}; expected RUNG:SEED")
        rung, seed_text = (part.strip() for part in item.split(":"))
        if rung not in VALID_RUNGS:
            raise ValueError(f"unknown rung {rung!r}; expected one of {VALID_RUNGS}")
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(f"malformed seed in item {item!r}") from exc
        runs.append((rung, seed))
    return runs


def item_budget(max_hours: float, session_hours: float, elapsed_hours: float,
                reserve_hours: float = 0.25, min_run_hours: float = 0.75) -> tuple[bool, float]:
    """Return (should_run, item_max_hours), clamping to remaining budget."""
    remaining = float(session_hours) - float(elapsed_hours) - float(reserve_hours)
    if remaining < float(min_run_hours):
        return False, 0.0
    if float(max_hours) <= 0:
        return True, remaining
    return True, min(float(max_hours), remaining)
