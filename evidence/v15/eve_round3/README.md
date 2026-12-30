# Running evals fast

More than a few prompts: use batch mode, not one ./play.sh call per prompt.

    ./play.sh --batch-jsonl in.jsonl --out-jsonl out.jsonl --branches 8 --rounds 2

Input lines: {"id","prompt","tests"}. The answer is `best_draft`. Grade with `blood test . --timeout=2`,
and run held-out tests only for drafts that pass the dev test (v15_fast.py does this).
