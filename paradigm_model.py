"""
Grounded Theory Framework - Paradigm Model & Process Analysis
Implements Strauss & Corbin's (1990, 1998) axial coding tools:
  1. Paradigm Model: structural relationships among categories
  2. Process Analysis: temporal/dynamic flow of action/interaction

Requires: open coding results (01_open_coding/open_codes.jsonl)
          OR selective coding results (03_selective_coding/derived_dimensions.json)
"""
from pathlib import Path

from config import GTConfig
from data_io import load_jsonl, load_json, save_json
from llm_client import create_client


# ──────────────────────────────────────────────────────────────
# Paradigm Model
# ──────────────────────────────────────────────────────────────

PARADIGM_SYSTEM_PROMPT = """You are an expert in Strauss & Corbin's Grounded Theory methodology,
specifically the paradigm model used in axial coding.

## Task
Given a set of inductively derived categories/codes from qualitative data, construct a
**Paradigm Model** by classifying each relevant category into the 6 structural elements
and describing the relationships among them.

## The 6 Elements of the Paradigm Model (Strauss & Corbin, 1990, 1998)

1. **Causal Conditions** (인과적 조건): Events or situations that cause or trigger the
   central phenomenon.

2. **Central Phenomenon** (중심 현상): The core issue, event, or situation that the
   research focuses on. All other elements relate to this.

3. **Context** (맥락적 조건): The specific situational conditions in which the phenomenon
   occurs. These directly shape how the phenomenon manifests.

4. **Intervening Conditions** (중재적 조건): Broader structural conditions that influence
   action/interaction strategies. These include macro-level factors such as economic
   conditions, cultural values, political trends, organizational structures, etc.

5. **Action/Interaction Strategies** (작용/상호작용 전략): Purposeful actions taken by
   actors to manage, handle, or respond to the central phenomenon.

6. **Consequences** (결과): Outcomes of the action/interaction strategies — both intended
   and unintended, immediate and long-term.

## Rules
- Identify ONE central phenomenon from the data.
- Assign categories/codes to each of the 6 elements with evidence from the data.
- Describe the directional relationships (arrows) between elements.
- Some categories may not fit neatly; note these as "unclassified" rather than forcing.
- Write in the same language as the input data.

## Output format (JSON)
{
  "central_phenomenon": {
    "name": "...",
    "description": "...",
    "supporting_codes": ["code1", "code2"]
  },
  "causal_conditions": [
    {"name": "...", "description": "...", "supporting_codes": ["..."], "relationship_to_phenomenon": "..."}
  ],
  "context": [
    {"name": "...", "description": "...", "supporting_codes": ["..."], "relationship_to_phenomenon": "..."}
  ],
  "intervening_conditions": [
    {"name": "...", "description": "...", "supporting_codes": ["..."], "influence_on_strategies": "..."}
  ],
  "action_interaction_strategies": [
    {"name": "...", "description": "...", "supporting_codes": ["..."], "response_to": "..."}
  ],
  "consequences": [
    {"name": "...", "description": "...", "supporting_codes": ["..."], "resulting_from": "..."}
  ],
  "relationships": [
    {"from": "element_name", "to": "element_name", "description": "how they connect"}
  ],
  "unclassified_codes": ["codes that don't fit the model"],
  "summary": "Narrative summary of the paradigm model (3-5 sentences)"
}

Output valid JSON only."""


# ──────────────────────────────────────────────────────────────
# Process Analysis
# ──────────────────────────────────────────────────────────────

PROCESS_SYSTEM_PROMPT = """You are an expert in Strauss & Corbin's Grounded Theory methodology,
specifically process analysis used alongside axial coding.

## Task
Given a set of inductively derived categories/codes (and optionally a paradigm model),
perform a **Process Analysis** — identifying how the phenomenon and its action/interaction
strategies change over time or in response to shifting conditions.

## Two Dimensions of Process (Corbin & Strauss, 1990)

1. **Sequential stages/phases**: The phenomenon can be decomposed into distinct temporal
   stages, phases, or steps that unfold over time.

2. **Contingent action/interaction**: Actions that are not necessarily sequential but shift
   in response to changing conditions. (e.g., workers flexibly reassigning roles when
   a colleague is injured)

## Rules
- Identify the main process embedded in the data.
- Define distinct phases/stages with clear transition points (turning points).
- For each phase, describe: conditions at that point, dominant strategies, and outcomes.
- Show how consequences of one phase become conditions for the next (feedback loops).
- Note contingent (non-linear) adaptations if present.
- Write in the same language as the input data.

## Output format (JSON)
{
  "process_name": "...",
  "process_description": "Overall description of the process",
  "phases": [
    {
      "phase_number": 1,
      "phase_name": "...",
      "description": "...",
      "conditions": ["what triggers or characterizes this phase"],
      "dominant_strategies": ["actions taken in this phase"],
      "outcomes": ["results of this phase"],
      "supporting_codes": ["code1", "code2"],
      "transition_to_next": "What triggers the move to the next phase"
    }
  ],
  "turning_points": [
    {"between_phases": [1, 2], "trigger": "...", "description": "..."}
  ],
  "feedback_loops": [
    {"from_phase": 2, "to_phase": 1, "description": "How outcomes feed back into conditions"}
  ],
  "contingent_adaptations": [
    {"condition_change": "...", "adaptive_response": "...", "supporting_codes": ["..."]}
  ],
  "summary": "Narrative summary of the process (3-5 sentences)"
}

Output valid JSON only."""


# ──────────────────────────────────────────────────────────────
# Input builder
# ──────────────────────────────────────────────────────────────

def _build_input_from_open_codes(open_codes_path: str, config: GTConfig) -> str:
    """Build LLM input text from open coding results."""
    records = load_jsonl(open_codes_path)
    lines = [f"## Qualitative Data: {len(records)} documents analyzed\n"]
    lines.append("Below are the inductively extracted codes grouped by category.\n")

    # Aggregate codes with frequencies
    from collections import Counter, defaultdict
    cat_codes = defaultdict(Counter)
    code_evidence = defaultdict(list)

    for rec in records:
        for c in rec.get("coding_result", {}).get("codes", []):
            code = c.get("code", "").strip()
            cat = c.get("category", "uncategorized").strip()
            ev = c.get("evidence", "").strip()
            if code:
                cat_codes[cat][code] += 1
                if len(code_evidence[code]) < 2:
                    code_evidence[code].append(ev)

    for cat in sorted(cat_codes.keys()):
        codes = cat_codes[cat]
        lines.append(f"\n### {cat} ({len(codes)} codes)\n")
        for code, freq in codes.most_common(30):
            evs = code_evidence.get(code, [])
            ev_str = evs[0][:100] if evs else ""
            lines.append(f"- **{code}** (freq: {freq}) -- {ev_str}")

    return "\n".join(lines)


def _build_input_from_dimensions(dims_path: str) -> str:
    """Build LLM input text from selective coding dimensions."""
    data = load_json(dims_path)
    dims = data.get("dimensions", [])
    lines = [f"## Derived Dimensions: {len(dims)} themes\n"]

    for d in dims:
        cat = d.get("category", "")
        name = d.get("dimension_name", "?")
        defn = d.get("definition", "")
        freq = d.get("total_frequency", 0)
        subs = ", ".join(d.get("sub_codes", [])[:10])
        evs = d.get("representative_evidence", [])
        ev_str = evs[0][:120] if evs else ""

        lines.append(f"\n### [{cat}] {name} (freq: {freq})")
        lines.append(f"- Definition: {defn}")
        lines.append(f"- Sub-codes: {subs}")
        lines.append(f"- Evidence: {ev_str}")

    return "\n".join(lines)


def _build_input_from_iterative(iter_path: str) -> str:
    """Build LLM input text from iterative coding final dimensions."""
    data = load_json(iter_path)
    dims = data.get("dimensions", [])
    lines = [f"## Iterative Coding Dimensions: {len(dims)} themes\n"]

    for d in dims:
        name = d.get("name", "?")
        defn = d.get("definition", "")
        freq = d.get("frequency", 0)
        codes = ", ".join(d.get("codes", [])[:10])
        evs = d.get("representative_evidence", [])
        ev_str = evs[0][:120] if evs else ""

        lines.append(f"\n### {name} (freq: {freq})")
        lines.append(f"- Definition: {defn}")
        lines.append(f"- Codes: {codes}")
        lines.append(f"- Evidence: {ev_str}")

    return "\n".join(lines)


def _get_best_input(config: GTConfig) -> str:
    """Find the best available input: iterative > selective > open codes."""
    iter_path = Path(config.output_dir) / "iterative_coding" / "final_dimensions.json"
    dims_path = Path(config.output_dir) / "03_selective_coding" / "derived_dimensions.json"
    open_path = Path(config.output_dir) / "01_open_coding" / "open_codes.jsonl"

    if iter_path.exists():
        print(f"  Using iterative coding results: {iter_path}")
        return _build_input_from_iterative(str(iter_path))
    elif dims_path.exists():
        print(f"  Using selective coding results: {dims_path}")
        return _build_input_from_dimensions(str(dims_path))
    elif open_path.exists():
        print(f"  Using open coding results: {open_path}")
        return _build_input_from_open_codes(str(open_path), config)
    else:
        raise FileNotFoundError(
            "No coding results found. Run open/iterative coding first."
        )


# ──────────────────────────────────────────────────────────────
# Main functions
# ──────────────────────────────────────────────────────────────

def run_paradigm_model(config: GTConfig) -> str:
    """Construct a paradigm model from coding results. Returns path to output JSON."""
    config.validate("selective")  # needs API

    out_dir = Path(config.output_dir) / "04_paradigm_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Building Paradigm Model (Strauss & Corbin)...")
    input_text = _get_best_input(config)

    client = create_client(config)
    result = client.call(
        PARADIGM_SYSTEM_PROMPT,
        input_text,
        json_mode=True,
        max_tokens_override=max(config.max_tokens, 16384),
    )

    if not result:
        print("ERROR: LLM returned no result for paradigm model.")
        return ""

    # Save
    out_file = out_dir / "paradigm_model.json"
    save_json(result, str(out_file))

    # Save raw input for reproducibility
    with open(out_dir / "raw_input.txt", "w", encoding="utf-8") as f:
        f.write(input_text)

    # Generate report
    report = _paradigm_report(result)
    report_file = out_dir / "paradigm_model_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Model: {out_file}")
    print(f"  Report: {report_file}")
    return str(out_file)


def run_process_analysis(config: GTConfig) -> str:
    """Perform process analysis from coding results. Returns path to output JSON."""
    config.validate("selective")

    out_dir = Path(config.output_dir) / "05_process_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running Process Analysis (Strauss & Corbin)...")
    input_text = _get_best_input(config)

    # If paradigm model exists, append it for richer context
    paradigm_path = Path(config.output_dir) / "04_paradigm_model" / "paradigm_model.json"
    if paradigm_path.exists():
        pm = load_json(str(paradigm_path))
        input_text += "\n\n## Previously Constructed Paradigm Model\n"
        input_text += f"Central Phenomenon: {pm.get('central_phenomenon', {}).get('name', '?')}\n"
        for s in pm.get("action_interaction_strategies", []):
            input_text += f"- Strategy: {s.get('name', '?')} -- {s.get('description', '')}\n"
        for c in pm.get("consequences", []):
            input_text += f"- Consequence: {c.get('name', '?')} -- {c.get('description', '')}\n"
        print("  (Paradigm model appended for context)")

    client = create_client(config)
    result = client.call(
        PROCESS_SYSTEM_PROMPT,
        input_text,
        json_mode=True,
        max_tokens_override=max(config.max_tokens, 16384),
    )

    if not result:
        print("ERROR: LLM returned no result for process analysis.")
        return ""

    out_file = out_dir / "process_analysis.json"
    save_json(result, str(out_file))

    with open(out_dir / "raw_input.txt", "w", encoding="utf-8") as f:
        f.write(input_text)

    report = _process_report(result)
    report_file = out_dir / "process_analysis_report.md"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Analysis: {out_file}")
    print(f"  Report: {report_file}")
    return str(out_file)


# ──────────────────────────────────────────────────────────────
# Report generators
# ──────────────────────────────────────────────────────────────

def _paradigm_report(pm: dict) -> str:
    lines = ["# Paradigm Model (Strauss & Corbin)\n"]

    cp = pm.get("central_phenomenon", {})
    lines.append(f"## Central Phenomenon: {cp.get('name', '?')}")
    lines.append(f"{cp.get('description', '')}")
    codes = ", ".join(cp.get("supporting_codes", []))
    lines.append(f"- Supporting codes: {codes}\n")

    for section, title in [
        ("causal_conditions", "Causal Conditions"),
        ("context", "Context"),
        ("intervening_conditions", "Intervening Conditions"),
        ("action_interaction_strategies", "Action/Interaction Strategies"),
        ("consequences", "Consequences"),
    ]:
        items = pm.get(section, [])
        lines.append(f"\n## {title} ({len(items)})\n")
        for item in items:
            lines.append(f"### {item.get('name', '?')}")
            lines.append(f"- {item.get('description', '')}")
            codes = ", ".join(item.get("supporting_codes", []))
            lines.append(f"- Supporting codes: {codes}")
            # Relationship field varies
            for rkey in ("relationship_to_phenomenon", "influence_on_strategies", "response_to", "resulting_from"):
                if rkey in item:
                    lines.append(f"- {rkey}: {item[rkey]}")
            lines.append("")

    rels = pm.get("relationships", [])
    if rels:
        lines.append("\n## Relationships\n")
        for r in rels:
            lines.append(f"- **{r.get('from', '?')}** -> **{r.get('to', '?')}**: {r.get('description', '')}")

    unclassified = pm.get("unclassified_codes", [])
    if unclassified:
        lines.append(f"\n## Unclassified Codes\n- {', '.join(unclassified)}")

    summary = pm.get("summary", "")
    if summary:
        lines.append(f"\n## Summary\n{summary}")

    # ASCII diagram
    lines.append("\n## Paradigm Model Diagram\n```")
    lines.append("  [Causal Conditions]")
    lines.append("          |")
    lines.append("          v")
    lines.append("  [Context] --> [CENTRAL PHENOMENON] <-- [Intervening Conditions]")
    lines.append("                       |")
    lines.append("                       v")
    lines.append("          [Action/Interaction Strategies]")
    lines.append("                       |")
    lines.append("                       v")
    lines.append("                [Consequences]")
    lines.append("```")

    return "\n".join(lines)


def _process_report(pa: dict) -> str:
    lines = ["# Process Analysis (Strauss & Corbin)\n"]
    lines.append(f"## Process: {pa.get('process_name', '?')}")
    lines.append(f"{pa.get('process_description', '')}\n")

    phases = pa.get("phases", [])
    lines.append(f"## Phases ({len(phases)})\n")
    for p in phases:
        lines.append(f"### Phase {p.get('phase_number', '?')}: {p.get('phase_name', '?')}")
        lines.append(f"{p.get('description', '')}")
        lines.append(f"- **Conditions**: {', '.join(p.get('conditions', []))}")
        lines.append(f"- **Strategies**: {', '.join(p.get('dominant_strategies', []))}")
        lines.append(f"- **Outcomes**: {', '.join(p.get('outcomes', []))}")
        codes = ", ".join(p.get("supporting_codes", []))
        lines.append(f"- **Codes**: {codes}")
        trans = p.get("transition_to_next", "")
        if trans:
            lines.append(f"- **Transition**: {trans}")
        lines.append("")

    tps = pa.get("turning_points", [])
    if tps:
        lines.append("\n## Turning Points\n")
        for tp in tps:
            bp = tp.get("between_phases", [])
            lines.append(f"- Phase {bp[0] if bp else '?'} -> {bp[1] if len(bp)>1 else '?'}: "
                         f"{tp.get('trigger', '')} -- {tp.get('description', '')}")

    fls = pa.get("feedback_loops", [])
    if fls:
        lines.append("\n## Feedback Loops\n")
        for fl in fls:
            lines.append(f"- Phase {fl.get('from_phase', '?')} -> Phase {fl.get('to_phase', '?')}: "
                         f"{fl.get('description', '')}")

    cas = pa.get("contingent_adaptations", [])
    if cas:
        lines.append("\n## Contingent Adaptations\n")
        for ca in cas:
            lines.append(f"- When: {ca.get('condition_change', '?')}")
            lines.append(f"  Response: {ca.get('adaptive_response', '')}")
            codes = ", ".join(ca.get("supporting_codes", []))
            if codes:
                lines.append(f"  Codes: {codes}")

    summary = pa.get("summary", "")
    if summary:
        lines.append(f"\n## Summary\n{summary}")

    # Phase flow diagram
    if phases:
        lines.append("\n## Process Flow\n```")
        for i, p in enumerate(phases):
            name = p.get("phase_name", f"Phase {i+1}")
            lines.append(f"  [{name}]")
            if i < len(phases) - 1:
                trans = p.get("transition_to_next", "")
                arrow = f"  -- {trans} -->" if trans else "      |"
                lines.append(arrow)
        lines.append("```")

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    cfg = GTConfig()
    if len(sys.argv) > 1 and sys.argv[1] == "process":
        run_process_analysis(cfg)
    else:
        run_paradigm_model(cfg)
