"""
Grounded Theory Framework - Stage 3: Selective Coding (Dimension Derivation)
Clusters codes into higher-order themes/dimensions using an LLM.
"""
from pathlib import Path

from config import GTConfig
from data_io import load_json, save_json
from llm_client import create_client


DEFAULT_SYSTEM_PROMPT = """You are a qualitative research methodology expert performing selective coding (Grounded Theory).

## Task
Analyze the following list of inductively extracted codes and derive higher-order themes or dimensions
by clustering semantically similar codes together.

## Rules
1. Group codes that refer to the same underlying concept into a single dimension.
2. Codes that refer to distinct activities or concepts should NOT be merged.
3. For each dimension provide:
   - "dimension_name": A clear, descriptive name (native language + English)
   - "definition": An operational definition of what this dimension captures
   - "sub_codes": List of code names belonging to this dimension (max 15)
   - "total_frequency": Sum of sub-code frequencies
   - "representative_evidence": 2-3 sample quotes from the data
   - "is_low_frequency": true if total_frequency < 5
{category_instruction}
4. Let the data determine the number of dimensions. Do not artificially inflate or reduce.
5. Ensure no code appears in more than one dimension.

## Output format (JSON only)
{{
  "dimensions": [
    {{
      "dimension_name": "...",
      "definition": "...",
      "sub_codes": ["code1", "code2"],
      "total_frequency": 123,
      "representative_evidence": ["quote1", "quote2"],
      "is_low_frequency": false{category_field}
    }}
  ],
  "summary": "3-5 sentence summary of the overall analysis"
}}

Output valid JSON only."""


def _build_system_prompt(config: GTConfig) -> str:
    if config.selective_coding_prompt:
        return config.selective_coding_prompt

    if config.categories:
        cats = " | ".join(config.categories)
        category_instruction = (
            f'6. Classify each dimension into one of these categories: {cats}\n'
            "   Ensure no concept appears in multiple categories."
        )
        category_field = ',\n      "category": "..."'
    else:
        category_instruction = (
            '6. Assign each dimension a "category" label that groups related dimensions.'
        )
        category_field = ',\n      "category": "..."'

    return DEFAULT_SYSTEM_PROMPT.format(
        category_instruction=category_instruction,
        category_field=category_field,
    )


def _build_input_text(codes: list[dict], config: GTConfig) -> str:
    """Build the user message from the codes list."""
    lines = []
    lines.append(f"## Inductively extracted codes ({len(codes)} codes)\n")

    # Group by category if available
    by_cat = {}
    for c in codes:
        cat = c.get("category", "uncategorized")
        by_cat.setdefault(cat, []).append(c)

    for cat in sorted(by_cat.keys()):
        cat_codes = by_cat[cat]
        lines.append(f"\n### {cat} ({len(cat_codes)} codes)\n")
        for c in cat_codes:
            ev = " / ".join(c.get("sample_evidences", [])[:1])
            ev_short = ev[:100] if ev else ""
            lines.append(f"- **{c['code']}** (freq: {c['frequency']}) -- {ev_short}")

    lines.append("\n\nPlease analyze these codes and derive higher-order dimensions.")
    return "\n".join(lines)


def run_selective_coding(config: GTConfig) -> str:
    """Run selective coding on axial coding results. Returns path to dimensions JSON."""
    config.validate("selective")

    out_dir = Path(config.output_dir) / "03_selective_coding"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_file = Path(config.output_dir) / "02_axial_coding" / "codes_for_clustering.json"
    if not input_file.exists():
        raise FileNotFoundError(f"Axial coding results not found: {input_file}")

    print(f"Loading codes: {input_file}")
    codes = load_json(str(input_file))
    print(f"  {len(codes)} codes loaded")

    # Build prompt
    client = create_client(config)
    system_prompt = _build_system_prompt(config)
    input_text = _build_input_text(codes, config)

    # Check if input is too large -- chunk by category if needed
    if len(input_text) > config.max_prompt_chars:
        print(f"  Input too large ({len(input_text)} chars). Processing by category...")
        result = _chunked_selective_coding(codes, config, client, system_prompt)
    else:
        print(f"  Prompt: {len(input_text)} chars. Calling LLM...")
        # Save raw input for debugging
        raw_input_file = out_dir / "raw_input.txt"
        with open(raw_input_file, "w", encoding="utf-8") as f:
            f.write(input_text)

        # Use higher max_tokens for this stage
        old_max = config.max_tokens
        config.max_tokens = max(config.max_tokens, 16384)
        result = client.call(system_prompt, input_text)
        config.max_tokens = old_max

    if not result:
        print("ERROR: LLM returned no result for selective coding.")
        return ""

    # Save raw response
    raw_file = out_dir / "raw_response.json"
    save_json(result, str(raw_file))

    # Save dimensions
    dims_file = out_dir / "derived_dimensions.json"
    save_json(result, str(dims_file))
    print(f"  Dimensions: {dims_file}")

    # Generate report
    report = _generate_report(result)
    report_file = out_dir / "dimension_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report: {report_file}")

    dims = result.get("dimensions", [])
    print(f"\n=== {len(dims)} dimensions derived ===")
    for d in dims:
        cat = d.get("category", "")
        name = d.get("dimension_name", "?")
        freq = d.get("total_frequency", 0)
        print(f"  [{cat}] {name} (freq: {freq})")

    return str(dims_file)


def _chunked_selective_coding(codes, config, client, system_prompt) -> dict:
    """Process codes by category when the full list is too large."""
    by_cat = {}
    for c in codes:
        cat = c.get("category", "uncategorized")
        by_cat.setdefault(cat, []).append(c)

    all_dims = []
    for cat, cat_codes in by_cat.items():
        print(f"  Processing category: {cat} ({len(cat_codes)} codes)...")
        input_text = _build_input_text(cat_codes, config)
        old_max = config.max_tokens
        config.max_tokens = max(config.max_tokens, 16384)
        result = client.call(system_prompt, input_text)
        config.max_tokens = old_max
        if result and "dimensions" in result:
            all_dims.extend(result["dimensions"])

    return {"dimensions": all_dims, "summary": f"Derived from {len(by_cat)} categories."}


def _generate_report(result: dict) -> str:
    lines = []
    lines.append("# Selective Coding: Derived Dimensions\n")

    dims = result.get("dimensions", [])
    lines.append(f"Total dimensions: {len(dims)}\n")

    # Group by category
    by_cat = {}
    for d in dims:
        cat = d.get("category", "uncategorized")
        by_cat.setdefault(cat, []).append(d)

    for cat in sorted(by_cat.keys()):
        cat_dims = by_cat[cat]
        lines.append(f"\n## {cat} ({len(cat_dims)} dimensions)\n")
        for d in cat_dims:
            lf = " [low freq]" if d.get("is_low_frequency") else ""
            lines.append(f"### {d.get('dimension_name', '?')}{lf}")
            lines.append(f"- **Definition**: {d.get('definition', '')}")
            lines.append(f"- **Frequency**: {d.get('total_frequency', 0)}")
            sub = ", ".join(d.get("sub_codes", [])[:10])
            lines.append(f"- **Sub-codes**: {sub}")
            for ev in d.get("representative_evidence", []):
                lines.append(f'  - "{ev}"')
            lines.append("")

    summary = result.get("summary", "")
    if summary:
        lines.append(f"\n## Summary\n{summary}")

    return "\n".join(lines)


if __name__ == "__main__":
    cfg = GTConfig()
    run_selective_coding(cfg)
