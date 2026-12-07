"""Strict dataset splits, leakage guards, and 4-intersection PoC corridor definitions.

All 19 Bucheon dates from AI Hub 71572 are partitioned into four mutually exclusive groups:
- TRAIN_DATES (11 days): model training & rule parameter derivation.
- SCREEN_DATES (2 days): validation, hyperparameter tuning, and checkpoint selection.
- DEV_EVAL_DATES (2 days): semester dev-eval dates (repeatedly viewed during EQ12; dev comparison only).
- LOCKED_TEST_DATES (4 days): sealed final blind test set (NEVER allowed in train, screen, or rule fitting).
"""
from __future__ import annotations

import hashlib
from typing import Iterable

TRAIN_DATES: tuple[str, ...] = (
    "20220811", "20220812", "20220814", "20220819", "20220822",
    "20220906", "20220907", "20220909", "20220911", "20220926", "20221030",
)
TRAIN_WEEKDAYS: tuple[str, ...] = (
    "20220811", "20220812", "20220819", "20220822",
    "20220906", "20220907", "20220909", "20220926",
)
TRAIN_SUNDAYS: tuple[str, ...] = ("20220814", "20220911", "20221030")
SCREEN_DATES: tuple[str, ...] = ("20220820", "20220823")
DEV_EVAL_DATES: tuple[str, ...] = ("20220813", "20220928")
LOCKED_TEST_DATES: tuple[str, ...] = ("20220810", "20220821", "20220910", "20221028")

RULE_FIT_DATES: tuple[str, ...] = tuple(sorted(set(TRAIN_DATES) | set(SCREEN_DATES)))
ALL_19_DATES: tuple[str, ...] = tuple(
    sorted(set(TRAIN_DATES) | set(SCREEN_DATES) | set(DEV_EVAL_DATES) | set(LOCKED_TEST_DATES))
)

HOURS_23: tuple[int, ...] = tuple(range(1, 24))

# 1-hop directly connected 4-intersection corridor verified on net12:
# cluster_204796_205202 <-(310m)-> 204820(Seokcheon) <-(416m)-> 204822(swapped g0/g2) <-(228m)-> 201293
POC4_TLS: tuple[str, ...] = ("cluster_204796_205202", "204820", "204822", "201293")
POC4_TRAIN_TLS: tuple[str, ...] = ("cluster_204796_205202", "204820", "201293")
POC4_UNSEEN_TLS: tuple[str, ...] = ("204822",)

# Stratified representative hours covering night/dawn, morning peak, midday, evening peak, late evening
POC_HOURS_REPRESENTATIVE: tuple[int, ...] = (3, 7, 8, 12, 17, 18, 21)


def assert_no_test_leakage(dates: Iterable[str], *, allow_dev_eval: bool = False) -> None:
    """Raise ValueError if any sealed test date appears in training, screening, or rule fitting."""
    used = {str(d) for d in dates}
    leaked = sorted(used & set(LOCKED_TEST_DATES))
    if leaked:
        raise ValueError(f"Sealed LOCKED_TEST_DATES detected in non-final workflow: {leaked}")
    if not allow_dev_eval:
        dev_leaked = sorted(used & set(DEV_EVAL_DATES))
        if dev_leaked:
            raise ValueError(f"DEV_EVAL_DATES detected where only train/screen dates are allowed: {dev_leaked}")


def split_windows(split: str, *, allow_locked_test: bool = False) -> list[tuple[str, int]]:
    """Return (date, hour) windows for a named split."""
    if split == "train":
        dates = TRAIN_DATES
    elif split == "screen":
        dates = SCREEN_DATES
    elif split == "dev_eval":
        dates = DEV_EVAL_DATES
    elif split == "locked_test":
        if not allow_locked_test:
            raise PermissionError("LOCKED_TEST_DATES requires explicit allow_locked_test=True.")
        dates = LOCKED_TEST_DATES
    elif split == "poc_train":
        # 6 diverse train days (weekdays + weekend) x 6 representative hours = 36 windows
        poc_days = ("20220811", "20220814", "20220822", "20220907", "20220911", "20221030")
        poc_hours = (3, 8, 12, 15, 17, 21)
        return [(d, h) for d in poc_days for h in poc_hours]
    elif split == "train_peak":
        # All 11 leak-free train days with weekday morning/evening rush emphasis (98 unique windows, 0 duplicates):
        # 8 weekdays x 10 hours (03, 07, 08, 09, 10, 12, 15, 17, 18, 21) + 3 Sundays x 6 hours (03, 10, 12, 15, 17, 21)
        wk_hours = (3, 7, 8, 9, 10, 12, 15, 17, 18, 21)
        sun_hours = (3, 10, 12, 15, 17, 21)
        return [(d, h) for d in TRAIN_WEEKDAYS for h in wk_hours] + [(d, h) for d in TRAIN_SUNDAYS for h in sun_hours]
    elif split == "poc_screen":
        # Both screen days (Sat 0820 + Tue 0823) x 7 representative hours = 14 windows
        return [(d, h) for d in SCREEN_DATES for h in POC_HOURS_REPRESENTATIVE]
    elif split == "dev_stress":
        # Both dev_eval days (Sat 0813 + Wed 0928) x 7 representative hours (incl. 09-28 08h peak) = 14 windows
        return [(d, h) for d in DEV_EVAL_DATES for h in POC_HOURS_REPRESENTATIVE]
    else:
        raise ValueError(f"Unknown split: {split!r}")
    return [(d, h) for d in dates for h in HOURS_23]


def deterministic_seed(*parts: object) -> int:
    raw = "|".join(str(p) for p in parts).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16) % 100000 + 1
