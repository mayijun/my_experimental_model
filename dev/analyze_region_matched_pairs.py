#!/usr/bin/env python3
"""Covariate matching for region-phrase A/B intervention records.

This is a generic offline analysis for JSON files written by
probe_region_cross_intervention.py.  It does not load a checkpoint or encode
images/text.  Each image contributes two phrase roles (A/B), and the text
contrast for role R is

  text_target_minus_other(R) =
      cos(region_R, text_mask_R) - cos(region_R, text_mask_other).

The clean-baseline term cancels in that difference.  Image contrasts are built
analogously with text clean.  The full phrase x box interaction remains a
within-image quantity; matched roles from different images cannot define it.

Matching is associational, not a causal estimate.  Exact/coarsened strata and
greedy nearest-neighbour matching are deterministic; bootstrap resampling is
by image cluster and recomputes the selected design in each replicate.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

COVARIATES = ("words", "first", "log_area")
OTHER_COVARIATES = tuple(f"other_{k}" for k in COVARIATES)
BALANCE_NUMERIC = (
    "words", "first", "log_area", "initial",
    "other_words", "other_first", "other_log_area", "other_initial",
)


def words_bin(words):
    return 0 if words == 1 else (1 if words <= 3 else 2)


def first_bin(first_word_index):
    return 0 if first_word_index == 0 else (1 if first_word_index <= 3 else 2)


def area_bin(area, edges=(10000.0, 40000.0)):
    return 0 if area < edges[0] else (1 if area < edges[1] else 2)


def phrase_covariates(record, area_edges=(10000.0, 40000.0)):
    """Return observed covariates; mean area uses exactly the selected boxes."""
    if record.get("first_word_index") is None or not record.get("box_areas"):
        raise ValueError("record lacks first_word_index or box_areas")
    words = int(record["phrase_words"])
    first = int(record["first_word_index"])
    areas = [float(x) for x in record["box_areas"]]
    area = sum(areas) / len(areas)
    phrase_type = str(record.get("phrase_type") or "unknown")
    return {
        "type": phrase_type,
        "type_broad": "people" if phrase_type == "people" else "nonpeople",
        "words": words,
        "first": first,
        "area": area,
        "log_area": math.log1p(area),
        "words_bin": words_bin(words),
        "first_bin": first_bin(first),
        "area_bin": area_bin(area, area_edges),
        "initial": float(first == 0),
    }


def _mean(values):
    return sum(values) / len(values) if values else None


def _pstdev(values):
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / len(values))


def pair_observations(payload, area_edges=(10000.0, 40000.0)):
    """Convert 3x3 intervention records into one row per image/phrase role."""
    records = payload.get("records", [])
    by_key = {}
    for r in records:
        key = (r["image_id"], r["image_state"], r["text_state"], r["phrase_role"])
        if key in by_key:
            raise ValueError(f"duplicate record key: {key}")
        by_key[key] = r
    image_ids = sorted({r["image_id"] for r in records})
    rows = []
    pairs = []
    for image_id in image_ids:
        pair_rows = {}
        for role, other in (("A", "B"), ("B", "A")):
            try:
                base = by_key[(image_id, "clean", "clean", role)]
                text_target = by_key[(image_id, "clean", role, role)]
                text_other = by_key[(image_id, "clean", other, role)]
                image_target = by_key[(image_id, role, "clean", role)]
                image_other = by_key[(image_id, other, "clean", role)]
            except KeyError:
                # Older/smaller diagnostic files may not contain all 3x3 cells.
                continue
            cov = phrase_covariates(base, area_edges)
            other_base = by_key[(image_id, "clean", "clean", other)]
            other_cov = {f"other_{k}": v for k, v in
                         phrase_covariates(other_base, area_edges).items()}
            row = {
                "image_id": image_id,
                "pair_id": image_id,
                "role": role,
                "other_role": other,
                "phrase": base.get("phrase"),
                "chain_id": base.get("chain_id"),
                "n_boxes": base.get("n_boxes"),
                **cov,
                **other_cov,
                "text_cos": text_target["region_cos"] - text_other["region_cos"],
                "text_rank": text_target["rank"] - text_other["rank"],
                "image_cos": image_target["region_cos"] - image_other["region_cos"],
                "image_rank": image_target["rank"] - image_other["rank"],
            }
            pair_rows[role] = row
            rows.append(row)
        if "A" not in pair_rows or "B" not in pair_rows:
            continue
        aa = by_key[(image_id, "A", "clean", "A")]
        ba = by_key[(image_id, "B", "clean", "A")]
        ab = by_key[(image_id, "A", "clean", "B")]
        bb = by_key[(image_id, "B", "clean", "B")]
        pairs.append({
            "image_id": image_id,
            "interaction_cos": (aa["region_cos"] - ba["region_cos"])
                - (ab["region_cos"] - bb["region_cos"]),
            "interaction_rank": (aa["rank"] - ba["rank"])
                - (ab["rank"] - bb["rank"]),
        })
    clusters = []
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    for image_id in sorted(by_image):
        if {r["role"] for r in by_image[image_id]} == {"A", "B"}:
            clusters.append(by_image[image_id])
    return rows, pairs, clusters


def cem_key(row, mode):
    if mode == "exact":
        return row["type"], row["words_bin"], row["first_bin"], row["area_bin"]
    if mode == "broad":
        return row["type_broad"], row["words_bin"], row["first_bin"], row["area_bin"]
    if mode == "no_type":
        return row["words_bin"], row["first_bin"], row["area_bin"]
    if mode == "target_and_other":
        # Coarsen the intervening/other phrase as well: target-other masking
        # contrasts depend on both text spans and both image regions.
        return (
            row["type"], row["words_bin"], row["first_bin"], row["area_bin"],
            row["other_type"], row["other_words_bin"],
            row["other_first_bin"], row["other_area_bin"],
        )
    raise ValueError(mode)


def same_image_key(row, mode):
    if mode == "bins":
        return row["type"], row["words_bin"], row["first_bin"], row["area_bin"]
    if mode == "bins_no_area":
        return row["type"], row["words_bin"], row["first_bin"]
    if mode == "exact_words_first":
        return row["type"], row["words"], row["first"], row["area_bin"]
    raise ValueError(mode)


def cem_design(rows, mode):
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        strata[cem_key(row, mode)][row["role"]].append(row)
    weighted = []
    retained = {}
    for key, roles in strata.items():
        if not roles.get("A") or not roles.get("B"):
            continue
        m = min(len(roles["A"]), len(roles["B"]))
        retained[str(key)] = {
            "n_A": len(roles["A"]), "n_B": len(roles["B"]), "weight_per_role": m}
        for role in ("A", "B"):
            w = m / len(roles[role])
            weighted.extend((row, w) for row in roles[role])
    return {"rows": weighted, "strata": retained, "matched_pairs": []}


def same_image_design(rows, mode):
    # _cluster_uid is present only in bootstrap copies: repeated occurrences of
    # one image must not overwrite each other in the resampled design.
    by_cluster = defaultdict(dict)
    for row in rows:
        cluster = row.get("_cluster_uid", row["image_id"])
        by_cluster[cluster][row["role"]] = row
    selected = []
    ids = []
    for cluster, roles in by_cluster.items():
        if "A" not in roles or "B" not in roles:
            continue
        if same_image_key(roles["A"], mode) != same_image_key(roles["B"], mode):
            continue
        selected.extend((roles[role], 1.0) for role in ("A", "B"))
        ids.append(roles["A"]["image_id"])
    return {"rows": selected, "strata": {}, "matched_pairs": [], "image_ids": ids}


def continuous_scales(rows, include_other=False):
    keys = COVARIATES + (OTHER_COVARIATES if include_other else ())
    return {k: (_pstdev([r[k] for r in rows]) or 1.0) for k in keys}


def nearest_neighbor_design(rows, type_mode="exact", caliper=1.0, scales=None,
                            include_other=False, first_tolerance=None):
    """Greedy disjoint A/B matching across different source images only."""
    scales = scales or continuous_scales(rows, include_other)
    keys = COVARIATES + (OTHER_COVARIATES if include_other else ())
    a_rows = [r for r in rows if r["role"] == "A"]
    b_rows = [r for r in rows if r["role"] == "B"]
    candidates = []
    for ai, a in enumerate(a_rows):
        for bi, b in enumerate(b_rows):
            if a["image_id"] == b["image_id"]:
                continue
            if first_tolerance is not None:
                if abs(a["first"] - b["first"]) > first_tolerance:
                    continue
                if include_other and abs(
                        a["other_first"] - b["other_first"]) > first_tolerance:
                    continue
            if type_mode == "exact" and a["type"] != b["type"]:
                continue
            if type_mode == "broad" and a["type_broad"] != b["type_broad"]:
                continue
            if include_other:
                if type_mode == "exact" and a["other_type"] != b["other_type"]:
                    continue
                if type_mode == "broad" and (
                        a["other_type_broad"] != b["other_type_broad"]):
                    continue
            distance = math.sqrt(sum(
                ((a[k] - b[k]) / scales[k]) ** 2 for k in keys))
            if distance <= caliper:
                candidates.append((distance, a["image_id"], b["image_id"], ai, bi))
    candidates.sort()
    used_a, used_b = set(), set()
    selected = []
    links = []
    for distance, aid, bid, ai, bi in candidates:
        if ai in used_a or bi in used_b:
            continue
        used_a.add(ai)
        used_b.add(bi)
        a, b = a_rows[ai], b_rows[bi]
        selected.extend(((a, 1.0), (b, 1.0)))
        links.append({
            "image_id_A": aid, "image_id_B": bid, "distance_sd": distance,
            "phrase_A": a.get("phrase"), "phrase_B": b.get("phrase"),
            "type_A": a["type"], "type_B": b["type"],
            "words_A": a["words"], "words_B": b["words"],
            "first_A": a["first"], "first_B": b["first"],
            "area_A": a["area"], "area_B": b["area"],
            "other_type_A": a["other_type"], "other_type_B": b["other_type"],
            "other_words_A": a["other_words"], "other_words_B": b["other_words"],
            "other_first_A": a["other_first"], "other_first_B": b["other_first"],
            "other_area_A": a["other_area"], "other_area_B": b["other_area"],
        })
    return {"rows": selected, "strata": {}, "matched_pairs": links}


def design_for(rows, spec, scales=None):
    kind = spec["kind"]
    if kind == "all":
        return {"rows": [(r, 1.0) for r in rows], "strata": {}, "matched_pairs": []}
    if kind == "same_image":
        return same_image_design(rows, spec["mode"])
    if kind == "cem":
        return cem_design(rows, spec["mode"])
    if kind == "nn":
        return nearest_neighbor_design(
            rows, spec["type_mode"], spec["caliper"], scales,
            spec.get("include_other", False), spec.get("first_tolerance"))
    raise ValueError(kind)


def weighted_mean(weighted_rows, outcome, role=None):
    values = [(r[outcome], w) for r, w in weighted_rows
              if (role is None or r["role"] == role) and math.isfinite(r[outcome])]
    total_w = sum(w for _, w in values)
    if total_w <= 0:
        return None
    return sum(v * w for v, w in values) / total_w


def role_estimates(weighted_rows, outcome):
    a = weighted_mean(weighted_rows, outcome, "A")
    b = weighted_mean(weighted_rows, outcome, "B")
    pooled = (a + b) / 2 if a is not None and b is not None else None
    difference = a - b if a is not None and b is not None else None
    return {"A": a, "B": b, "pooled_equal_role": pooled, "A_minus_B": difference}


def quantile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def bootstrap_role_ci(clusters, spec, outcomes, iterations, seed, scales):
    if iterations <= 0:
        return {}
    rng = random.Random(seed)
    estimates = {outcome: defaultdict(list) for outcome in outcomes}
    failures = 0
    for iteration in range(iterations):
        sampled = []
        for copy_index in range(len(clusters)):
            cluster = clusters[rng.randrange(len(clusters))]
            for row in cluster:
                sampled.append({**row, "_cluster_uid": (iteration, copy_index)})
        design = design_for(sampled, spec, scales)
        empty = False
        for outcome in outcomes:
            est = role_estimates(design["rows"], outcome)
            if est["pooled_equal_role"] is None:
                empty = True
                continue
            for key, value in est.items():
                if value is not None:
                    estimates[outcome][key].append(value)
        failures += int(empty)
    out = {}
    for outcome, metric_values in estimates.items():
        out[outcome] = {"replicates": iterations - failures,
                        "empty_replicates": failures}
        for key, values in metric_values.items():
            out[outcome][key] = {
                "ci95_percentile": [quantile(values, 0.025), quantile(values, 0.975)],
                "positive_fraction": _mean([float(v > 0) for v in values]),
            }
    return out


def balance_table(weighted_rows):
    roles = {}
    for role in ("A", "B"):
        items = [(r, w) for r, w in weighted_rows if r["role"] == role]
        sw = sum(w for _, w in items)
        row_out = {"weight_n": sw, "raw_n": len(items)}
        for key in BALANCE_NUMERIC:
            row_out[key] = weighted_mean(items, key)
        for prefix, type_key, broad_key in (
                ("", "type", "type_broad"),
                ("other_", "other_type", "other_type_broad")):
            types = defaultdict(float)
            broad = defaultdict(float)
            for r, w in items:
                types[r[type_key]] += w
                broad[r[broad_key]] += w
            row_out[prefix + "type_distribution"] = (
                {k: v / sw for k, v in types.items()} if sw else {})
            row_out[prefix + "broad_distribution"] = (
                {k: v / sw for k, v in broad.items()} if sw else {})
        roles[role] = row_out
    smd = {}
    for key in BALANCE_NUMERIC:
        a, b = roles["A"].get(key), roles["B"].get(key)
        if a is None or b is None:
            smd[key] = None
            continue
        va = _weighted_variance(weighted_rows, key, "A")
        vb = _weighted_variance(weighted_rows, key, "B")
        denom = math.sqrt((va + vb) / 2)
        smd[key] = (a - b) / denom if denom > 0 else None
    tv = {}
    for prefix in ("", "other_"):
        dist_key = prefix + "type_distribution"
        all_types = sorted(set(roles["A"][dist_key]) | set(roles["B"][dist_key]))
        tv[prefix + "exact_type"] = 0.5 * sum(
            abs(roles["A"][dist_key].get(k, 0.0)
                - roles["B"][dist_key].get(k, 0.0)) for k in all_types)
        broad_key = prefix + "broad_distribution"
        all_broad = sorted(set(roles["A"][broad_key]) | set(roles["B"][broad_key]))
        tv[prefix + "broad_type"] = 0.5 * sum(
            abs(roles["A"][broad_key].get(k, 0.0)
                - roles["B"][broad_key].get(k, 0.0)) for k in all_broad)
    return {"roles": roles, "smd_A_minus_B": smd, "type_total_variation": tv}


def _weighted_variance(weighted_rows, key, role):
    items = [(r[key], w) for r, w in weighted_rows if r["role"] == role]
    sw = sum(w for _, w in items)
    if sw <= 0:
        return 0.0
    mean = sum(v * w for v, w in items) / sw
    return sum(w * (v - mean) ** 2 for v, w in items) / sw


def analyze_payload(payload, bootstrap, seed, area_edges):
    rows, pairs, clusters = pair_observations(payload, area_edges)
    if not rows:
        raise ValueError("no complete A/B intervention records found")
    scales = continuous_scales(rows)
    scales_with_other = continuous_scales(rows, include_other=True)
    specs = [
        {"name": "all_same_image_pairs", "kind": "all"},
        {"name": "same_image_type_words_first_areaBin", "kind": "same_image", "mode": "exact_words_first"},
        {"name": "same_image_type_wordsBin_firstBin_areaBin", "kind": "same_image", "mode": "bins"},
        {"name": "same_image_type_wordsBin_firstBin", "kind": "same_image", "mode": "bins_no_area"},
        {"name": "cem_exact_type_wordsBin_firstBin_areaBin", "kind": "cem", "mode": "exact"},
        {"name": "cem_broad_type_wordsBin_firstBin_areaBin", "kind": "cem", "mode": "broad"},
        {"name": "cem_no_type_wordsBin_firstBin_areaBin", "kind": "cem", "mode": "no_type"},
        {"name": "cem_target_and_other_coarsened", "kind": "cem", "mode": "target_and_other"},
    ]
    for include_other in (False, True):
        for type_mode in ("exact", "broad", "none"):
            for caliper in ((1.0, 1.5, 2.0) if not include_other else (1.5, 2.0, 2.5, 3.0)):
                prefix = "nn_joint" if include_other else "nn_target"
                specs.append({
                    "name": f"{prefix}_{type_mode}_caliper{caliper:g}", "kind": "nn",
                    "type_mode": type_mode, "caliper": caliper,
                    "include_other": include_other})
    # Exact/near-exact sentence-position sensitivity.  Joint target+other
    # constraints are expected to have little/no support; report that rather
    # than silently relaxing the requirement.
    for tolerance in (0, 1, 2):
        for type_mode in ("exact", "broad", "none"):
            specs.append({
                "name": f"nn_firsttol{tolerance}_{type_mode}_caliper3", "kind": "nn",
                "type_mode": type_mode, "caliper": 3.0,
                "include_other": False, "first_tolerance": tolerance})
    for tolerance in (0, 1):
        specs.append({
            "name": f"nn_joint_firsttol{tolerance}_none_caliper3", "kind": "nn",
            "type_mode": "none", "caliper": 3.0,
            "include_other": True, "first_tolerance": tolerance})

    before_balance = balance_table([(r, 1.0) for r in rows])
    designs = {}
    for index, spec in enumerate(specs):
        design = design_for(
            rows, spec, scales_with_other if spec.get("include_other") else scales)
        weighted = design["rows"]
        n_a = sum(1 for r, w in weighted if r["role"] == "A")
        n_b = sum(1 for r, w in weighted if r["role"] == "B")
        result = {
            "spec": spec,
            "raw_n_A": n_a, "raw_n_B": n_b,
            "weight_n_A": sum(w for r, w in weighted if r["role"] == "A"),
            "weight_n_B": sum(w for r, w in weighted if r["role"] == "B"),
            "n_matched_links": len(design["matched_pairs"]),
            "n_same_image_ids": len(design.get("image_ids", [])),
            "selected_image_ids": design.get("image_ids", []),
            "strata": design["strata"],
            "balance": balance_table(weighted),
            "text_cos": role_estimates(weighted, "text_cos"),
            "text_rank": role_estimates(weighted, "text_rank"),
            "image_cos": role_estimates(weighted, "image_cos"),
            "image_rank": role_estimates(weighted, "image_rank"),
        }
        if bootstrap:
            result["bootstrap"] = bootstrap_role_ci(
                clusters, spec, ("text_cos", "text_rank", "image_cos"),
                bootstrap, seed + index * 1009,
                scales_with_other if spec.get("include_other") else scales)
        if spec["kind"] == "same_image" and design.get("image_ids"):
            ids = set(design["image_ids"])
            selected_pairs = [p for p in pairs if p["image_id"] in ids]
            result["within_image_interaction"] = {
                "n": len(selected_pairs),
                "cos_mean": _mean([p["interaction_cos"] for p in selected_pairs]),
                "rank_mean": _mean([p["interaction_rank"] for p in selected_pairs]),
            }
        if spec["kind"] in ("same_image", "nn") and len(design["matched_pairs"]) <= 100:
            result["matched_pairs"] = design["matched_pairs"]
        designs[spec["name"]] = result

    interaction = {
        "n": len(pairs),
        "cos_mean": _mean([p["interaction_cos"] for p in pairs]),
        "rank_mean": _mean([p["interaction_rank"] for p in pairs]),
        "records": pairs if len(pairs) <= 100 else [],
    }
    return {
        "source_protocol": payload.get("protocol"),
        "ckpt": payload.get("ckpt"),
        "step": payload.get("step"),
        "max_boxes_per_group": payload.get("max_boxes_per_group"),
        "n_images": len({r["image_id"] for r in rows}),
        "n_observations": len(rows),
        "area_edges": list(area_edges),
        "continuous_distance": "sqrt(sum(((x_A-x_B)/SD_x)^2)) over target "
                               "words/first/log1p(mean box area), plus other_* "
                               "for joint designs; SDs computed once over all "
                               "A/B observations, not re-estimated per subset",
        "scales_sd": scales,
        "scales_with_other_sd": scales_with_other,
        "bootstrap": {"iterations": bootstrap, "resampling": "image clusters with replacement; "
                      "design recomputed; percentile 95% interval; seeds deterministic per design"},
        "before_balance": before_balance,
        "within_image_interaction_all": interaction,
        "designs": designs,
        "boundary": "Matched observational subsets do not identify a causal phrase-type, "
                    "position, length or area effect. Greedy NN is not optimal matching; CEM "
                    "discards unmatched strata and weights A/B to a common stratum mass. "
                    "No multiplicity adjustment or independent semantic validation is implied.",
    }


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", help="one or more C61/C62 intervention JSON files")
    p.add_argument("--output", required=True)
    p.add_argument("--bootstrap", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--area-edges", default="10000,40000",
                   help="comma-separated area bin edges in original pixel^2")
    return p.parse_args()


def main():
    args = parse_args()
    edges = tuple(float(x) for x in args.area_edges.split(","))
    if len(edges) != 2 or not (0 < edges[0] < edges[1]):
        raise ValueError("--area-edges must be two increasing positive numbers")
    out = {}
    for path in args.inputs:
        payload = json.loads(Path(path).read_text())
        out[Path(path).stem] = analyze_payload(payload, args.bootstrap, args.seed, edges)
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    for name, result in out.items():
        print(f"\n== {name}: images={result['n_images']} ==")
        before = result["before_balance"]["smd_A_minus_B"]
        print("before SMD", {k: round(v, 3) if v is not None else None for k, v in before.items()})
        for design_name, d in result["designs"].items():
            est = d["text_cos"]
            ci = result["designs"][design_name].get("bootstrap", {}).get(
                "text_cos", {}).get("pooled_equal_role", {}).get("ci95_percentile")
            print(f"{design_name}: nA/B={d['raw_n_A']}/{d['raw_n_B']} "
                  f"links={d['n_matched_links']} ids={d['n_same_image_ids']} "
                  f"text A/B/pool={est['A']}/{est['B']}/{est['pooled_equal_role']} CI={ci}")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
