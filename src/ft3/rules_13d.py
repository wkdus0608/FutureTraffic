"""FT3 Stage 0: 100% Leak-Free 13-Day Operating Rules Derivation & Runtime Context.

Recomputes ALL four rule parameters strictly from `RULE_FIT_DATES` (11 train + 2 screen = 13 days,
strictly excluding `DEV_EVAL_DATES` and `LOCKED_TEST_DATES`):
1. `phase_min_s` (min(rule_min, floor(p01_13d)))
2. `crosswalks` `max_wait_s` (p99_13d rounded up to 5s)
3. `vehicle_max_wait_s` (p99_13d of own-zone cumulative wait from EQ12FIXC 13-day runs, rounded up to 5s)
4. `all_red` `pet1` (per-transition minimum non-blocked PET from EQ12PET + EQ12PET_SEOK 13-day runs)

Zero modifications to locked `src/eq12_*.py` or `config/eq12_*.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT / "src"))

import eq12_common as ec  # noqa: E402
import eq12_fixc as efix  # noqa: E402
import eq12_pet as epet  # noqa: E402
import eq12_rules as er  # noqa: E402
from ft2.features import phase_spec_of  # noqa: E402
from ft2.shield import cached_clearing_edges  # noqa: E402
from ft2.splits import ALL_19_DATES, RULE_FIT_DATES, assert_no_test_leakage  # noqa: E402

RULES_13D_V2_PATH = PROJECT / "config/ft3_rules_13d_v2.json"
DEFAULT_DRIVE_ROOT = Path(
    "/Users/jeonseongmin/Library/CloudStorage/GoogleDrive-seongmin020608@gmail.com/내 드라이브/FutureTraffic"
)


def _read_gz(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def derive_vehicle_wait_13d(fixc_runs_dir: Path, allowed_dates: set[str]) -> dict:
    """Recompute per-TLS vehicle_max_wait_s strictly from 13-day seed=42 EQ12FIXC runs."""
    files = sorted(fixc_runs_dir.glob("*_fixc_42.json.gz"))
    selected = [p for p in files if p.name.split("_", 1)[0] in allowed_dates]
    expected = len(allowed_dates) * 23
    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} 13-day EQ12FIXC wait runs in {fixc_runs_dir}, found {len(selected)}"
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        runs = list(pool.map(_read_gz, selected))

    hist: dict[str, dict[int, int]] = {x: {} for x in ec.TLS}
    for r in runs:
        if str(r["date"]) not in allowed_dates:
            raise ValueError(f"Date leakage detected in fixc run: {r['date']}")
        for x, m in r["places"].items():
            if x not in hist:
                continue
            for k, v in m["wait_hist"].items():
                ik = int(k)
                hist[x][ik] = hist[x].get(ik, 0) + int(v)

    old_vw = json.loads((PROJECT / "config/eq12_vehicle_wait_v1.json").read_text())["max_cumulative_wait_s"]
    out_wait = {}
    quantiles = {}
    vehicles = {}
    diffs = []
    for x in ec.TLS:
        h = hist[x]
        n = sum(h.values())
        qmap = {str(q): float(efix.quantile_hist(h, q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)}
        v13 = int(math.ceil(qmap["0.99"] / efix.WAIT_STEP_S) * efix.WAIT_STEP_S)
        v15 = int(old_vw[x])
        out_wait[x] = v13
        quantiles[x] = qmap
        vehicles[x] = int(n)
        if v13 != v15:
            diffs.append({"tls": x, "days15_s": v15, "days13_s": v13, "p99_13d": qmap["0.99"]})

    return {
        "runs": len(selected),
        "max_cumulative_wait_s": out_wait,
        "quantiles_s": quantiles,
        "vehicles": vehicles,
        "diffs_vs_15d": diffs,
    }


def _aggregate_pet_13d(
    runs_dir: Path,
    allowed_dates: set[str],
    target_tls: list[str],
    blocked_s: float = 10.0,
) -> tuple[dict[str, dict[str, dict]], int]:
    """Recompute per-transition minimum non-blocked PET and pet1 all-red from 13-day PET runs."""
    all_files = sorted(runs_dir.glob("*.json.gz"))
    selected = [p for p in all_files if p.name.split("_", 1)[0] in allowed_dates]
    expected = len(allowed_dates) * 23 * 2  # 13 days x 23 hours x 2 seeds (42, 43)
    if len(selected) != expected:
        raise RuntimeError(
            f"Expected {expected} 13-day PET runs in {runs_dir}, found {len(selected)}"
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        runs = list(pool.map(_read_gz, selected))

    by: dict[tuple[str, int, int], list[dict]] = defaultdict(list)
    for r in runs:
        if str(r["date"]) not in allowed_dates:
            raise ValueError(f"Date leakage detected in PET run: {r['date']}")
        for tls in target_tls:
            for ev in r.get("events", {}).get(tls, ()):
                by[(tls, int(ev["from"]), int(ev["to"]))].append(ev)

    out: dict[str, dict[str, dict]] = {}
    for tls in target_tls:
        rows: dict[str, dict] = {}
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                evs = by.get((tls, i, j), [])
                cf = [e["pet"]["clearing_first"] for e in evs if e["pet"].get("clearing_first")]
                blocked = [q for q in cf if (q["clearing_in_out"][1] - q["clearing_in_out"][0]) >= blocked_s]
                kept = [q for q in cf if (q["clearing_in_out"][1] - q["clearing_in_out"][0]) < blocked_s]
                pets = sorted(float(q["pet"]) for q in kept)
                pet_min = pets[0] if pets else None
                pet1 = max(0, int(math.ceil(1.0 - pet_min))) if pet_min is not None else 0
                pet1_5 = max(0, int(math.ceil(1.5 - pet_min))) if pet_min is not None else 0
                rows[f"{i}>{j}"] = {
                    "pet1": pet1,
                    "pet1_5": pet1_5,
                    "pet_min": round(pet_min, 3) if pet_min is not None else None,
                    "transitions": len(evs),
                    "with_conflict": len(pets),
                    "blocked": len(blocked),
                }
        out[tls] = rows
    return out, len(selected)


def derive_all_red_13d(
    pet_runs_dir: Path,
    pet_seok_runs_dir: Path,
    allowed_dates: set[str],
) -> dict:
    """Recompute all 12 TLS x 12 transitions all-red (pet1) strictly from 13-day PET runs."""
    neighbors_tls = [x for x in ec.TLS if x != ec.TARGET]
    nb_map, n_nb = _aggregate_pet_13d(pet_runs_dir, allowed_dates, neighbors_tls, blocked_s=10.0)
    sk_map, n_sk = _aggregate_pet_13d(pet_seok_runs_dir, allowed_dates, [ec.TARGET], blocked_s=10.0)
    all_13d = {**nb_map, **sk_map}

    old_ar = ec.all_red_all()
    diffs = []
    for tls in ec.TLS:
        for tr, info13 in all_13d[tls].items():
            v13 = int(info13["pet1"])
            v15 = int(old_ar[tls][tr]["pet1"])
            if v13 != v15:
                diffs.append({
                    "tls": tls,
                    "transition": tr,
                    "days15_s": v15,
                    "days13_s": v13,
                    "pet_min_15d": old_ar[tls][tr].get("pet_min"),
                    "pet_min_13d": info13.get("pet_min"),
                })

    return {
        "neighbor_runs": n_nb,
        "seokcheon_runs": n_sk,
        "by_tls": all_13d,
        "diffs_vs_15d": diffs,
    }


def build_ft3_rules_13d(
    drive_root: Path = DEFAULT_DRIVE_ROOT,
    out_path: Path = RULES_13D_V2_PATH,
) -> dict:
    """Build complete zero-leakage 13-day rules (min_green, crosswalks, vehicle_max_wait, all_red)."""
    assert_no_test_leakage(RULE_FIT_DATES)
    allowed_dates = set(RULE_FIT_DATES)

    old_rules = json.loads((PROJECT / "results/explore/eq12_20261118/safety/rules.json").read_text())
    old_mg = json.loads((PROJECT / "config/eq12_min_green_v1.json").read_text())
    net = er.Net(er.nm.network_12())
    dates = list(RULE_FIT_DATES)

    vw_13d = derive_vehicle_wait_13d(drive_root / "eq12_fixc/runs", allowed_dates)
    ar_13d = derive_all_red_13d(drive_root / "eq12_pet/runs", drive_root / "eq12_pet_seok/runs", allowed_dates)

    tls_out = {}
    diffs_mg = []
    diffs_cw = []
    for tls in ec.TLS:
        greens, per_day = er.greens_and_states(tls, dates)
        if greens != old_rules["tls"][tls]["greens"]:
            raise ValueError(f"{tls}: 13d greens differ from 19d greens")
        legs, link_legs = er.legs_of(net, tls)
        lengths = {name: round(er._width_sum(net, g), 2) for name, g in legs.items()}
        serving = er.serving_phases(greens, legs, link_legs)
        cw = er.crosswalks({k: v for k, v in serving.items() if v}, lengths)
        waits = er.max_waits(per_day, greens, cw)
        runs = er.actual_green_runs(per_day, greens)

        phase_min_rule = [int(v) for v in old_rules["tls"][tls]["phase_min_s"]]
        phase_min_13d = []
        for k, run in enumerate(runs):
            d = np.asarray(run["durations"])
            p01 = float(np.percentile(d, 1.0))
            v13 = min(phase_min_rule[k], int(math.floor(p01)))
            phase_min_13d.append(v13)
            v19 = int(old_mg["tls"][tls]["phase_min_s"][k])
            if v13 != v19:
                diffs_mg.append({
                    "tls": tls, "phase": f"g{k}",
                    "days19_s": v19, "days13_s": v13, "p01_13d": round(p01, 2),
                })

        cw_out = {}
        for name, c in cw.items():
            w13 = int(waits[name]["max_wait_s"])
            w19 = int(old_rules["tls"][tls]["crosswalks"][name]["max_wait_s"])
            if w13 != w19:
                diffs_cw.append({"tls": tls, "crosswalk": name, "days19_s": w19, "days13_s": w13})
            cw_out[name] = {**c, **waits[name]}

        tls_out[tls] = {
            "greens": greens,
            "phase_min_rule_s": phase_min_rule,
            "phase_min_s": phase_min_13d,
            "crosswalks": cw_out,
            "vehicle_max_wait_s": int(vw_13d["max_cumulative_wait_s"][tls]),
            "vehicle_wait_quantiles_s": vw_13d["quantiles_s"][tls],
            "all_red": ar_13d["by_tls"][tls],
        }

    rep = {
        "schema": "FT3_RULES_13D_V2",
        "dates": dates,
        "excluded_dates": sorted(set(ALL_19_DATES) - set(dates)),
        "scope_note": (
            "All 4 operating rules (min_green, crosswalk_max_wait, vehicle_max_wait, all_red_pet1) "
            "derived strictly from 13 train+screen dates. Zero dev_eval or locked_test leakage."
        ),
        "comparison_vs_legacy": {
            "min_green_diffs_vs_19d": diffs_mg,
            "crosswalk_diffs_vs_19d": diffs_cw,
            "vehicle_wait_diffs_vs_15d": vw_13d["diffs_vs_15d"],
            "all_red_diffs_vs_15d": ar_13d["diffs_vs_15d"],
            "fixc_13d_runs_used": vw_13d["runs"],
            "pet_13d_neighbor_runs_used": ar_13d["neighbor_runs"],
            "pet_13d_seokcheon_runs_used": ar_13d["seokcheon_runs"],
        },
        "tls": tls_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rep


def load_ft3_rules_13d(path: Path = RULES_13D_V2_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextlib.contextmanager
def use_ft3_13d_rules(enabled: bool = True, path: Path = RULES_13D_V2_PATH):
    """Apply complete zero-leakage 13-day rules (min_green, crosswalks, vehicle_max_wait, all_red) cleanly."""
    if not enabled:
        yield
        return
    cfg = load_ft3_rules_13d(path)
    tls_cfg = cfg["tls"]

    orig_min_greens = ec.min_greens
    orig_vehicle_waits = ec.vehicle_waits
    orig_all_red_all = ec.all_red_all
    orig_rules_all = ec.rules_all

    base_rules = orig_rules_all()
    patched_rules = {}
    for tls, info in base_rules.items():
        if tls in tls_cfg:
            patched_rules[tls] = {**info, "crosswalks": tls_cfg[tls]["crosswalks"]}
        else:
            patched_rules[tls] = info

    base_mg = orig_min_greens()
    patched_mg = {tls: (list(tls_cfg[tls]["phase_min_s"]) if tls in tls_cfg else list(v)) for tls, v in base_mg.items()}

    base_vw = orig_vehicle_waits()
    patched_vw = {tls: (float(tls_cfg[tls]["vehicle_max_wait_s"]) if tls in tls_cfg else float(v)) for tls, v in base_vw.items()}

    base_ar = orig_all_red_all()
    patched_ar = {tls: (dict(tls_cfg[tls]["all_red"]) if tls in tls_cfg else dict(v)) for tls, v in base_ar.items()}

    ec.rules_all = lambda: patched_rules
    ec.min_greens = lambda: {k: list(v) for k, v in patched_mg.items()}
    ec.vehicle_waits = lambda: dict(patched_vw)
    ec.all_red_all = lambda: {k: dict(v) for k, v in patched_ar.items()}
    ec.layout.cache_clear()
    phase_spec_of.cache_clear()
    cached_clearing_edges.cache_clear()
    try:
        yield cfg
    finally:
        ec.rules_all = orig_rules_all
        ec.min_greens = orig_min_greens
        ec.vehicle_waits = orig_vehicle_waits
        ec.all_red_all = orig_all_red_all
        ec.layout.cache_clear()
        phase_spec_of.cache_clear()
        cached_clearing_edges.cache_clear()


def main() -> int:
    ap = argparse.ArgumentParser(description="Derive strict 13-day FT3 rules (all 4 rule families).")
    ap.add_argument("--drive-root", type=Path, default=DEFAULT_DRIVE_ROOT)
    ap.add_argument("--out", type=Path, default=RULES_13D_V2_PATH)
    args = ap.parse_args()

    rep = build_ft3_rules_13d(drive_root=args.drive_root, out_path=args.out)
    cmp = rep["comparison_vs_legacy"]
    print(f"Wrote {args.out}")
    print("min_green diffs vs 19d:", cmp["min_green_diffs_vs_19d"])
    print("crosswalk diffs vs 19d:", cmp["crosswalk_diffs_vs_19d"])
    print("vehicle_wait diffs vs 15d:", cmp["vehicle_wait_diffs_vs_15d"])
    print("all_red diffs vs 15d:", cmp["all_red_diffs_vs_15d"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
