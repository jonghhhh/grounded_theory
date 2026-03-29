"""
Grounded Theory Framework - Stage 1: Open Coding
Extracts codes from each document using an LLM.
"""
import time
from pathlib import Path

from config import GTConfig
from data_io import load_corpus, append_jsonl, load_progress, save_progress
from llm_client import create_client


DEFAULT_SYSTEM_PROMPT = """You are a qualitative research coding assistant using Grounded Theory methodology.

## Task
Read the following document and extract all distinct concepts, themes, or claims present in the text.

## Rules
1. Do NOT use predefined categories unless instructed. Extract only what the text actually says.
2. For each concept found, provide:
   - "code": A short label summarizing the concept (3-8 words)
   - "evidence": A direct quote from the text supporting this code (1-2 sentences)
{category_instruction}
3. Extract ALL distinct concepts. Merge duplicates within the same document.
4. If the document is too short or has no meaningful content, return an empty codes list.
5. IMPORTANT: Write code names, categories, and summary in the SAME LANGUAGE as the input document.

## Output format (JSON only)
{{
  "codes": [
    {{"code": "...", "evidence": "..."{category_field}}}
  ],
  "summary": "One-sentence summary of the document's main point"
}}

Output valid JSON only. No other text."""


def _build_system_prompt(config: GTConfig) -> str:
    if config.open_coding_prompt:
        return config.open_coding_prompt

    if config.categories:
        cats = " | ".join(config.categories)
        category_instruction = (
            f'   - "category": Classify into one of: {cats}\n'
            "   Use these categories strictly. Each code belongs to exactly one."
        )
        category_field = ', "category": "..."'
    else:
        category_instruction = (
            '   - "category": A short thematic category you assign to this code'
        )
        category_field = ', "category": "..."'

    return DEFAULT_SYSTEM_PROMPT.format(
        category_instruction=category_instruction,
        category_field=category_field,
    )


def run_open_coding(config: GTConfig) -> str:
    """Run open coding on the corpus. Returns path to output JSONL."""
    config.validate("open")

    out_dir = Path(config.output_dir) / "01_open_coding"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_file = out_dir / "open_codes.jsonl"
    progress_file = out_dir / "progress.json"

    # Load corpus
    print(f"Loading corpus: {config.input_file}")
    corpus = load_corpus(config.input_file, config.text_fields, config.id_field)
    print(f"  {len(corpus)} documents loaded")

    # Load progress
    progress = load_progress(str(progress_file))
    completed_ids = set(progress["completed"])
    print(f"  {len(completed_ids)} already completed")

    # Init LLM
    client = create_client(config)
    system_prompt = _build_system_prompt(config)

    processed = 0
    errors = 0

    for i, doc in enumerate(corpus):
        doc_id = doc["id"]
        if doc_id in completed_ids:
            continue

        text = doc["text"]
        if len(text) < config.min_text_length:
            print(f"  [{i+1}/{len(corpus)}] {doc_id} - text too short, skipping")
            progress["completed"].append(doc_id)
            save_progress(progress, str(progress_file))
            continue

        result = client.call(system_prompt, text)

        if result:
            # Build metadata from raw record
            metadata = {}
            for mf in config.metadata_fields:
                metadata[mf] = doc["_raw"].get(mf, "")
            if config.group_field:
                metadata[config.group_field] = doc["_raw"].get(config.group_field, "")

            output = {
                "id": doc_id,
                "metadata": metadata,
                "coding_result": result,
            }
            append_jsonl(output, str(results_file))
            progress["completed"].append(doc_id)
            processed += 1

            n_codes = len(result.get("codes", []))
            print(f"  [{i+1}/{len(corpus)}] {doc_id} -> {n_codes} codes")
        else:
            progress["failed"].append(doc_id)
            errors += 1
            print(f"  [{i+1}/{len(corpus)}] {doc_id} -> FAILED")

        if (processed + errors) % 10 == 0:
            save_progress(progress, str(progress_file))

        time.sleep(config.batch_sleep)

    save_progress(progress, str(progress_file))
    print(f"\nOpen coding complete: {processed} processed, {errors} failed")
    print(f"Output: {results_file}")
    return str(results_file)


if __name__ == "__main__":
    cfg = GTConfig()
    cfg.validate("open")
    run_open_coding(cfg)
