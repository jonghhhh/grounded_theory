#!/usr/bin/env python3
"""
Grounded Theory Framework - Iterative Constant Comparison Coding

근거이론의 핵심인 '지속적 비교(constant comparison)' 방법을 구현합니다.
문서를 하나씩 코딩하면서 잠정적 차원을 점진적으로 구성·수정하고,
새로운 개념이 더 이상 나오지 않으면 이론적 포화(theoretical saturation)로 판단합니다.

기존 배치 방식:  전체 코딩 → 전체 집계 → 전체 차원 도출
이 방식:         문서1 코딩 → 차원 갱신 → 문서2 코딩 → 차원 갱신 → ... → 포화 판단

Usage:
    python run.py --config config.json iterative
"""
import json
import time
from pathlib import Path

from config import GTConfig
from data_io import load_corpus, append_jsonl, save_json, load_json, load_progress, save_progress
from llm_client import create_client


# ── 1단계: 개별 문서 코딩 프롬프트 (기존과 동일) ──

OPEN_CODING_PROMPT = """You are a qualitative research coding assistant using Grounded Theory methodology.

## Task
Read the following document and extract all distinct concepts, themes, or claims.

## Rules
1. Extract only what the text actually says. No predefined categories.
2. For each concept:
   - "code": Short label (3-8 words)
   - "evidence": Direct quote from text (1-2 sentences)
   - "category": A thematic category you assign
3. Extract ALL distinct concepts. Merge duplicates within this document.
4. IMPORTANT: Write in the SAME LANGUAGE as the input document.

## Output (JSON only)
{"codes": [{"code": "...", "evidence": "...", "category": "..."}], "summary": "..."}
"""


# ── 2단계: 새 코드를 기존 차원과 비교하여 차원을 갱신하는 프롬프트 ──

_COMPARE_TEMPLATE_HEADER = """You are a Grounded Theory methodology expert performing constant comparison analysis.

## Current State
Below are the currently established **provisional dimensions** (themes) built from documents analyzed so far.

"""

_COMPARE_TEMPLATE_FOOTER = """

## Task
Compare these new codes against the existing dimensions and decide for EACH new code:

1. **ABSORB**: The code fits an existing dimension. Increase that dimension's frequency.
2. **NEW**: The code represents a genuinely new concept. Create a new dimension or add to an existing one with modification.
3. **MODIFY**: The code challenges or refines an existing dimension's definition. Update the dimension.
4. **IGNORE**: The code is too vague or redundant. Skip it.

After processing all new codes, also check if any existing dimensions should be **MERGED** because they now overlap, or **SPLIT** because they contain codes that are actually distinct.

## Output (JSON only)
Return a JSON object with these keys:
- "actions": array of objects, each with "new_code", "action" (ABSORB|NEW|MODIFY|IGNORE), "target_dimension" (or null), "reason"
- "updated_dimensions": array of objects, each with "name", "definition", "codes" (array), "frequency" (int), "representative_evidence" (array of 2-3 quotes), "status" (unchanged|modified|new|merged)
- "merges": array of objects with "merged_into", "absorbed", "reason" (empty array if none)
- "saturation_signal": boolean (true if no new concepts are emerging)
- "saturation_reason": string explanation (empty if saturation_signal is false)

IMPORTANT: Write dimension names and definitions in the same language as the codes.
Output valid JSON only."""


def _build_compare_prompt(current_dims_text: str, new_codes_text: str, doc_number: int) -> str:
    return (
        _COMPARE_TEMPLATE_HEADER
        + current_dims_text
        + "\n\n## New Codes\n"
        + f"The following codes were just extracted from document #{doc_number}:\n\n"
        + new_codes_text
        + _COMPARE_TEMPLATE_FOOTER
    )


def run_iterative_coding(config: GTConfig) -> str:
    """
    Run iterative constant comparison coding.

    문서를 하나씩 처리하며:
    1) 개방 코딩 (코드 추출)
    2) 기존 잠정 차원과 비교
    3) 차원 갱신 (흡수/신규/수정/병합)
    4) 이론적 포화 판단
    """
    config.validate("open")

    out_dir = Path(config.output_dir) / "iterative_coding"
    out_dir.mkdir(parents=True, exist_ok=True)

    codes_file = out_dir / "open_codes.jsonl"
    dims_file = out_dir / "dimensions_evolution.jsonl"  # 매 문서 후 차원 스냅샷
    final_file = out_dir / "final_dimensions.json"
    progress_file = out_dir / "progress.json"
    report_file = out_dir / "iteration_report.md"

    # Load corpus
    print(f"Loading corpus: {config.input_file}")
    corpus = load_corpus(config.input_file, config.text_fields, config.id_field)
    print(f"  {len(corpus)} documents loaded")

    # Load progress
    progress = load_progress(str(progress_file))
    completed_ids = set(progress["completed"])
    print(f"  {len(completed_ids)} already completed")

    # Load current dimensions state
    current_dims = _load_latest_dimensions(dims_file)

    client = create_client(config)

    # Tracking
    saturation_counter = 0  # 연속으로 새 개념이 안 나온 횟수
    saturation_threshold = 3  # 이 횟수 연속이면 포화 판단
    iteration_log = []

    for i, doc in enumerate(corpus):
        doc_id = doc["id"]
        if doc_id in completed_ids:
            continue

        text = doc["text"]
        if len(text) < config.min_text_length:
            progress["completed"].append(doc_id)
            save_progress(progress, str(progress_file))
            continue

        doc_number = len(completed_ids) + 1
        print(f"\n{'='*50}")
        print(f"[{doc_number}/{len(corpus)}] Document: {doc_id}")
        print(f"{'='*50}")

        # ── Step 1: 개방 코딩 (코드 추출) ──
        print("  Step 1: Open coding...")
        coding_result = client.call(OPEN_CODING_PROMPT, text)

        if not coding_result:
            print("  FAILED: open coding")
            progress["failed"].append(doc_id)
            save_progress(progress, str(progress_file))
            time.sleep(config.batch_sleep)
            continue

        codes = coding_result.get("codes", [])
        print(f"  → {len(codes)} codes extracted")

        # Save open codes
        append_jsonl({
            "id": doc_id,
            "doc_number": doc_number,
            "coding_result": coding_result,
        }, str(codes_file))

        # ── Step 2: 지속적 비교 (constant comparison) ──
        if not codes:
            progress["completed"].append(doc_id)
            save_progress(progress, str(progress_file))
            time.sleep(config.batch_sleep)
            continue

        print("  Step 2: Comparing with existing dimensions...")

        # Build comparison prompt
        dims_text = _format_dimensions(current_dims) if current_dims else "(No dimensions yet. This is the first document. Create new dimensions from these codes.)"
        codes_text = _format_new_codes(codes)

        compare_prompt = _build_compare_prompt(dims_text, codes_text, doc_number)

        update_result = client.call(
            compare_prompt,
            f"Process the new codes from document #{doc_number} against existing dimensions.",
            max_tokens_override=max(config.max_tokens, 8192),
        )

        if not update_result:
            print("  FAILED: comparison step, keeping codes without dimension update")
            progress["completed"].append(doc_id)
            save_progress(progress, str(progress_file))
            time.sleep(config.batch_sleep)
            continue

        # ── Step 3: 차원 갱신 ──
        actions = update_result.get("actions", [])
        updated_dims = update_result.get("updated_dimensions", [])
        merges = update_result.get("merges", [])
        sat_signal = update_result.get("saturation_signal", False)
        sat_reason = update_result.get("saturation_reason", "")

        # Count action types
        action_counts = {}
        for a in actions:
            act = a.get("action", "UNKNOWN")
            action_counts[act] = action_counts.get(act, 0) + 1

        new_count = action_counts.get("NEW", 0)
        modify_count = action_counts.get("MODIFY", 0)
        absorb_count = action_counts.get("ABSORB", 0)
        ignore_count = action_counts.get("IGNORE", 0)

        print(f"  → Actions: ABSORB={absorb_count}, NEW={new_count}, MODIFY={modify_count}, IGNORE={ignore_count}")
        if merges:
            print(f"  → Merges: {len(merges)}")
        print(f"  → Dimensions: {len(current_dims)} → {len(updated_dims)}")

        # Update current dimensions
        current_dims = updated_dims

        # Save dimension snapshot
        append_jsonl({
            "after_doc": doc_id,
            "doc_number": doc_number,
            "n_dimensions": len(updated_dims),
            "actions_summary": action_counts,
            "saturation_signal": sat_signal,
            "dimensions": updated_dims,
        }, str(dims_file))

        # Log
        iteration_log.append({
            "doc_number": doc_number,
            "doc_id": doc_id,
            "codes_extracted": len(codes),
            "actions": action_counts,
            "n_dimensions": len(updated_dims),
            "merges": len(merges),
            "saturation_signal": sat_signal,
        })

        # ── Step 4: 이론적 포화 판단 ──
        if new_count == 0 and modify_count == 0:
            saturation_counter += 1
            print(f"  ⚡ No new concepts (streak: {saturation_counter}/{saturation_threshold})")
        else:
            saturation_counter = 0

        if sat_signal:
            print(f"  🔴 LLM signals saturation: {sat_reason}")

        if saturation_counter >= saturation_threshold:
            print(f"\n{'='*50}")
            print(f"📌 THEORETICAL SATURATION reached after {doc_number} documents")
            print(f"   (No new concepts for {saturation_threshold} consecutive documents)")
            print(f"   Remaining {len(corpus) - doc_number} documents skipped")
            print(f"{'='*50}")
            break

        progress["completed"].append(doc_id)
        save_progress(progress, str(progress_file))
        time.sleep(config.batch_sleep)

    # ── 최종 저장 ──
    save_json({
        "dimensions": current_dims,
        "total_documents_processed": len(progress["completed"]),
        "saturation_reached": saturation_counter >= saturation_threshold,
        "iteration_log": iteration_log,
    }, str(final_file))

    # Generate report
    _generate_report(report_file, current_dims, iteration_log, saturation_counter, saturation_threshold)

    print(f"\n  Final dimensions: {final_file}")
    print(f"  Report: {report_file}")
    print(f"  Evolution log: {dims_file}")
    return str(final_file)


# ── Helper functions ──

def _load_latest_dimensions(dims_file: Path) -> list[dict]:
    """Load the latest dimension snapshot from the evolution log."""
    if not dims_file.exists():
        return []
    last_line = ""
    with open(dims_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                last_line = line
    if last_line:
        data = json.loads(last_line)
        return data.get("dimensions", [])
    return []


def _format_dimensions(dims: list[dict]) -> str:
    lines = []
    for d in dims:
        name = d.get("name", "?")
        defn = d.get("definition", "")
        freq = d.get("frequency", 0)
        codes = ", ".join(d.get("codes", [])[:10])
        lines.append(f"- **{name}** (freq: {freq}): {defn}")
        lines.append(f"  Codes: {codes}")
    return "\n".join(lines) if lines else "(empty)"


def _format_new_codes(codes: list[dict]) -> str:
    lines = []
    for c in codes:
        code = c.get("code", "?")
        cat = c.get("category", "?")
        ev = c.get("evidence", "")[:100]
        lines.append(f"- **{code}** [{cat}]: \"{ev}\"")
    return "\n".join(lines)


def _generate_report(report_file, dims, log, sat_counter, sat_threshold):
    lines = ["# Iterative Constant Comparison Report\n"]

    lines.append(f"## Summary")
    lines.append(f"- Documents processed: {len(log)}")
    lines.append(f"- Final dimensions: {len(dims)}")
    sat_status = "YES" if sat_counter >= sat_threshold else "NO"
    lines.append(f"- Theoretical saturation: {sat_status}\n")

    # Dimension evolution chart
    lines.append("## Dimension Evolution\n")
    lines.append("| Doc# | ID | Codes | NEW | ABSORB | MODIFY | Dimensions |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|")
    for entry in log:
        acts = entry.get("actions", {})
        lines.append(
            f"| {entry['doc_number']} | {entry['doc_id']} | {entry['codes_extracted']} "
            f"| {acts.get('NEW', 0)} | {acts.get('ABSORB', 0)} | {acts.get('MODIFY', 0)} "
            f"| {entry['n_dimensions']} |"
        )

    # Final dimensions
    lines.append("\n## Final Dimensions\n")
    for d in dims:
        name = d.get("name", "?")
        defn = d.get("definition", "")
        freq = d.get("frequency", 0)
        status = d.get("status", "")
        codes_list = ", ".join(d.get("codes", [])[:15])
        lines.append(f"### {name} (freq: {freq}) [{status}]")
        lines.append(f"- Definition: {defn}")
        lines.append(f"- Codes: {codes_list}")
        for ev in d.get("representative_evidence", [])[:2]:
            lines.append(f'  - "{ev}"')
        lines.append("")

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    cfg = GTConfig()
    run_iterative_coding(cfg)
