#!/usr/bin/env python3
"""
Grounded Theory Framework - CLI Entry Point

Usage:
    python run.py --config config.json open       # Stage 1: Open Coding
    python run.py --config config.json axial      # Stage 2: Axial Coding
    python run.py --config config.json selective   # Stage 3: Selective Coding
    python run.py --config config.json all         # Run all stages

    # Without config file (use CLI args):
    python run.py --input data.csv --text-fields "text" --model gpt-4o-mini open
"""
import argparse
import sys
import os

# Add this directory to path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import GTConfig


def main():
    parser = argparse.ArgumentParser(
        description="Grounded Theory Analysis Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full pipeline with config file
  python run.py --config my_config.json all

  # Run open coding on a CSV file
  python run.py --input survey.csv --text-fields "response" --id-field "respondent_id" open

  # Use a local LLM (Ollama)
  python run.py --input data.json --text-fields "text" \\
    --api-base-url http://localhost:11434/v1 --api-key ollama \\
    --model llama3.1 open
        """,
    )

    # Config file
    parser.add_argument("--config", "-c", help="Path to JSON config file")

    # Input/Output
    parser.add_argument("--input", dest="input_file", help="Input corpus file (JSON/JSONL/CSV)")
    parser.add_argument("--text-fields", dest="text_fields", help="Comma-separated text field names")
    parser.add_argument("--id-field", dest="id_field", help="ID field name")
    parser.add_argument("--metadata-fields", dest="metadata_fields", help="Comma-separated metadata fields")
    parser.add_argument("--group-field", dest="group_field", help="Field for cross-tabulation")
    parser.add_argument("--output-dir", dest="output_dir", help="Output directory")

    # LLM
    parser.add_argument("--api-base-url", dest="api_base_url", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key", dest="api_key", help="API key")
    parser.add_argument("--model", help="Model name")
    parser.add_argument("--temperature", type=float)

    # Analysis params
    parser.add_argument("--categories", help="Comma-separated predefined categories")
    parser.add_argument("--min-frequency", dest="min_frequency", type=int)
    parser.add_argument("--batch-sleep", dest="batch_sleep", type=float)

    # Stage
    parser.add_argument(
        "stage",
        choices=["open", "axial", "selective", "paradigm", "process", "all", "full", "iterative", "init"],
        help="Stage: open/axial/selective/paradigm/process/all(1-3)/full(1-5)/iterative/init",
    )

    args = parser.parse_args()

    # Build config
    if args.stage == "init":
        _init_config(args)
        return

    config = GTConfig.from_args(args)

    if args.stage == "open":
        from open_coding import run_open_coding
        run_open_coding(config)

    elif args.stage == "axial":
        from axial_coding import run_axial_coding
        run_axial_coding(config)

    elif args.stage == "selective":
        from selective_coding import run_selective_coding
        run_selective_coding(config)

    elif args.stage == "iterative":
        from iterative_coding import run_iterative_coding
        from paradigm_model import run_paradigm_model, run_process_analysis

        stages = [
            ("ITERATIVE: Constant Comparison Coding", run_iterative_coding),
            ("PARADIGM MODEL", run_paradigm_model),
            ("PROCESS ANALYSIS", run_process_analysis),
        ]
        for title, func in stages:
            print("\n" + "=" * 60)
            print(title)
            print("=" * 60)
            func(config)

    elif args.stage == "paradigm":
        from paradigm_model import run_paradigm_model
        run_paradigm_model(config)

    elif args.stage == "process":
        from paradigm_model import run_process_analysis
        run_process_analysis(config)

    elif args.stage in ("all", "full"):
        from open_coding import run_open_coding
        from axial_coding import run_axial_coding
        from selective_coding import run_selective_coding
        from paradigm_model import run_paradigm_model, run_process_analysis

        stages = [
            ("STAGE 1: Open Coding", run_open_coding),
            ("STAGE 2: Axial Coding", run_axial_coding),
            ("STAGE 3: Selective Coding", run_selective_coding),
        ]
        if args.stage == "full":
            stages += [
                ("STAGE 4: Paradigm Model", run_paradigm_model),
                ("STAGE 5: Process Analysis", run_process_analysis),
            ]

        for title, func in stages:
            print("\n" + "=" * 60)
            print(title)
            print("=" * 60)
            func(config)

        print("\n" + "=" * 60)
        n = len(stages)
        print(f"ALL {n} STAGES COMPLETE")
        print(f"Results in: {config.output_dir}/")
        print("=" * 60)


def _init_config(args):
    """Generate a sample config file."""
    cfg = GTConfig(
        input_file="your_data.csv",
        text_fields=["text"],
        id_field="id",
        model="gemini-2.5-flash",
        output_dir="./gt_output",
        categories=[],
    )
    out_path = "gt_config.json"
    cfg.save(out_path)
    print(f"Sample config saved: {out_path}")
    print("Edit this file and run: python run.py --config gt_config.json all")


if __name__ == "__main__":
    main()
