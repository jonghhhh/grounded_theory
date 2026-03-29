"""
Grounded Theory Framework - Stage 2: Axial Coding

Two-step process:
  Step A: Aggregate raw codes by frequency (pure Python)
  Step B: Merge semantically similar codes using LLM (optional but recommended)

After merging, exports frequency tables and clustering data for Stage 3.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

from config import GTConfig
from data_io import load_jsonl, save_json
from llm_client import create_client


# ── LLM-based code merging prompt ──

MERGE_SYSTEM_PROMPT = """You are a qualitative research coding expert.

## Task
Below is a list of inductively extracted codes with their frequencies.
Many codes refer to the SAME concept but are worded slightly differently.
Your task is to identify groups of semantically equivalent codes and merge them.

## Rules
1. Group codes that clearly mean the same thing into one "merged_code".
2. Choose the most representative name as the merged code label.
3. Do NOT merge codes that refer to genuinely different concepts.
4. Keep the original category unchanged.
5. Codes that have no similar counterpart remain as-is (group of 1).

## Output format (JSON)
{
  "merged_groups": [
    {
      "merged_code": "representative label for this group",
      "category": "...",
      "original_codes": ["code_a (freq: 56)", "code_b (freq: 23)", "code_c (freq: 13)"],
      "total_frequency": 92
    }
  ]
}

Output valid JSON only. No other text."""


def run_axial_coding(config: GTConfig) -> str:
    """Run axial coding: aggregate, optionally merge similar codes, export."""
    out_dir = Path(config.output_dir) / "02_axial_coding"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_file = Path(config.output_dir) / "01_open_coding" / "open_codes.jsonl"
    if not input_file.exists():
        raise FileNotFoundError(f"Open coding results not found: {input_file}")

    print(f"Loading open codes: {input_file}")
    records = load_jsonl(str(input_file))
    print(f"  {len(records)} documents loaded")

    # ── Step A: Raw aggregation (pure Python) ──
    print("\n[Step A] Raw frequency aggregation...")
    raw_agg = _aggregate_raw(records, config)

    # Save raw aggregation
    raw_report = _generate_report(
        records, raw_agg, title="Raw Aggregation (before merging)"
    )
    with open(out_dir / "raw_aggregation_report.md", "w", encoding="utf-8") as f:
        f.write(raw_report)

    n_unique = sum(len(v) for v in raw_agg["category_codes"].values())
    n_total = raw_agg["total_codes"]
    print(f"  {n_unique} unique codes, {n_total} total mentions")

    # ── Step B: LLM-based merging (optional) ──
    has_api = bool(config.api_key)
    if has_api:
        print("\n[Step B] LLM-based code merging...")
        merged_agg = _merge_similar_codes(raw_agg, config, out_dir)
        if merged_agg:
            agg = merged_agg
            n_merged = sum(len(v) for v in agg["category_codes"].values())
            print(f"  {n_unique} codes merged into {n_merged} codes")
        else:
            print("  Merging failed, using raw aggregation")
            agg = raw_agg
    else:
        print("\n[Step B] Skipped (no API key). Using raw aggregation.")
        print("  Tip: Set GEMINI_API_KEY to enable LLM-based code merging.")
        agg = raw_agg

    # ── Generate final report ──
    report = _generate_report(records, agg, title="Axial Coding Report")
    report_file = out_dir / "aggregation_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report: {report_file}")

    # ── Export for Stage 3 ──
    all_codes = []
    for category, codes in agg["category_codes"].items():
        for code, freq in codes.items():
            evidences = agg["code_evidences"].get(code, [])
            all_codes.append({
                "code": code,
                "category": category,
                "frequency": freq,
                "sample_evidences": [e["text"] for e in evidences[:3]],
            })
    all_codes.sort(key=lambda x: -x["frequency"])
    filtered = [c for c in all_codes if c["frequency"] >= config.min_frequency]

    cluster_file = out_dir / "codes_for_clustering.json"
    save_json(filtered, str(cluster_file))
    print(f"  Clustering data: {cluster_file}")
    print(f"    Total: {len(all_codes)}, After filter (freq>={config.min_frequency}): {len(filtered)}")

    # Summary
    print(f"\n=== Summary ===")
    print(f"Documents: {len(records)}")
    for cat in sorted(agg["category_codes"].keys()):
        codes = agg["category_codes"][cat]
        print(f"  {cat}: {len(codes)} codes, {sum(codes.values())} mentions")

    return str(cluster_file)


# ── Step A: Raw aggregation ──

def _aggregate_raw(records: list[dict], config: GTConfig) -> dict:
    category_codes = defaultdict(Counter)
    code_evidences = defaultdict(list)
    code_category = {}
    group_codes = defaultdict(Counter)
    total_codes = 0

    for rec in records:
        coding = rec.get("coding_result", {})
        codes = coding.get("codes", [])
        group_val = (
            rec.get("metadata", {}).get(config.group_field, "")
            if config.group_field
            else ""
        )

        for c in codes:
            code = c.get("code", "").strip()
            category = c.get("category", "uncategorized").strip()
            evidence = c.get("evidence", "").strip()
            if not code:
                continue

            total_codes += 1
            category_codes[category][code] += 1
            code_category[code] = category
            if group_val:
                group_codes[group_val][code] += 1
            if len(code_evidences[code]) < config.max_evidences_per_code:
                code_evidences[code].append({"text": evidence, "source": rec.get("id", "?")})

    return {
        "total_codes": total_codes,
        "category_codes": dict(category_codes),
        "code_evidences": dict(code_evidences),
        "code_category": code_category,
        "group_codes": dict(group_codes),
    }


# ── Step B: LLM-based merging ──

def _merge_similar_codes(raw_agg: dict, config: GTConfig, out_dir: Path) -> dict | None:
    """Use LLM to merge semantically similar codes."""
    client = create_client(config)

    # Build input grouped by category
    all_merged_groups = []

    for category in sorted(raw_agg["category_codes"].keys()):
        codes = raw_agg["category_codes"][category]
        if len(codes) <= 3:
            # Too few to merit merging
            for code, freq in codes.items():
                all_merged_groups.append({
                    "merged_code": code,
                    "category": category,
                    "original_codes": [f"{code} (freq: {freq})"],
                    "total_frequency": freq,
                })
            continue

        # Build code list for LLM
        lines = [f"Category: {category}\n"]
        for code, freq in codes.most_common():
            lines.append(f"- {code} (freq: {freq})")
        input_text = "\n".join(lines)

        print(f"  Merging category: {category} ({len(codes)} codes)...")
        result = client.call(
            MERGE_SYSTEM_PROMPT,
            input_text,
            json_mode=True,
            max_tokens_override=max(config.max_tokens, 8192),
        )

        if result and "merged_groups" in result:
            for g in result["merged_groups"]:
                g["category"] = category
            all_merged_groups.extend(result["merged_groups"])
        else:
            # Fallback: keep originals
            print(f"    Merge failed for {category}, keeping originals")
            for code, freq in codes.items():
                all_merged_groups.append({
                    "merged_code": code,
                    "category": category,
                    "original_codes": [f"{code} (freq: {freq})"],
                    "total_frequency": freq,
                })

    # Save merge mapping
    save_json(all_merged_groups, str(out_dir / "merge_mapping.json"))
    print(f"  Merge mapping saved: {out_dir / 'merge_mapping.json'}")

    # Rebuild aggregation from merged groups
    new_cat_codes = defaultdict(Counter)
    new_code_evidences = defaultdict(list)

    for g in all_merged_groups:
        merged = g["merged_code"]
        cat = g["category"]
        freq = g.get("total_frequency", 0)
        new_cat_codes[cat][merged] = freq

        # Collect evidences from all original codes
        for orig_str in g.get("original_codes", []):
            # Extract code name (before " (freq:")
            orig_code = orig_str.split(" (freq:")[0].strip()
            if orig_code in raw_agg["code_evidences"]:
                for ev in raw_agg["code_evidences"][orig_code]:
                    if len(new_code_evidences[merged]) < config.max_evidences_per_code:
                        new_code_evidences[merged].append(ev)

    return {
        "total_codes": raw_agg["total_codes"],
        "category_codes": dict(new_cat_codes),
        "code_evidences": dict(new_code_evidences),
        "code_category": {code: cat for cat, codes in new_cat_codes.items() for code in codes},
        "group_codes": raw_agg["group_codes"],
    }


# ── Report generator ──

def _generate_report(records, agg, title="Aggregation Report") -> str:
    lines = [f"# {title}\n"]
    lines.append(f"- Documents analyzed: {len(records)}")
    lines.append(f"- Total code instances: {agg['total_codes']}\n")

    for category in sorted(agg["category_codes"].keys()):
        codes = agg["category_codes"][category]
        n_unique = len(codes)
        n_total = sum(codes.values())
        lines.append(f"\n## {category} ({n_unique} unique codes, {n_total} mentions)\n")
        lines.append("| Rank | Code | Freq | Sample Evidence |")
        lines.append("|---:|------|---:|----------|")

        sorted_codes = sorted(codes.items(), key=lambda x: -x[1])
        for rank, (code, freq) in enumerate(sorted_codes[:50], 1):
            evidences = agg["code_evidences"].get(code, [])
            sample = evidences[0]["text"][:80] + "..." if evidences else ""
            lines.append(f"| {rank} | {code} | {freq} | {sample} |")

    group_codes = agg.get("group_codes", {})
    if group_codes:
        lines.append("\n\n## Codes by Group\n")
        for group, codes in sorted(group_codes.items()):
            lines.append(f"\n### {group}\n")
            top10 = sorted(codes.items(), key=lambda x: -x[1])[:10]
            for code, freq in top10:
                lines.append(f"- {code}: {freq}")

    return "\n".join(lines)


if __name__ == "__main__":
    cfg = GTConfig()
    run_axial_coding(cfg)
