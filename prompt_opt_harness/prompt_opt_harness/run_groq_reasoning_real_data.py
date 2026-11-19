from __future__ import annotations

import argparse
import os

from prompt_opt_harness.datasets import load_saved_dataset, save_dataset
from prompt_opt_harness.harness import check_splits, run_experiment
from prompt_opt_harness.llm_backends import GroqBackend, OllamaBackend
from prompt_opt_harness.logger import find_run, load_run, save_run
from prompt_opt_harness.optimizers import HumanWrittenJailbreakBaseline, HumanWrittenReasoningBaseline, ZeroShotBaseline
from prompt_opt_harness.registry import GROUPS, OPTIMIZERS, available, resolve
from prompt_opt_harness.prompts import JAILBREAK_BARE_INSTRUCTION, REASONING_BARE_INSTRUCTION
from prompt_opt_harness.real_datasets_jailbreak import OOD_SETS as JAILBREAK_OOD_SETS, load_real_jailbreak_dataset
from prompt_opt_harness.real_datasets_reasoning import OOD_SETS as REASONING_OOD_SETS, load_real_reasoning_dataset
from prompt_opt_harness.report import build_multiseed_report, build_report
from prompt_opt_harness.tasks import JAILBREAK_TASK, REASONING_TASK

# Everything that differs between the two tasks. The default task is reasoning, so old commands behave as before.
TASKS = {
    "reasoning": dict(task=REASONING_TASK, ood_sets=REASONING_OOD_SETS, default_ood="svamp", load=load_real_reasoning_dataset,
                      human=HumanWrittenReasoningBaseline, bare=REASONING_BARE_INSTRUCTION, source="gsm8k", source_title="GSM8K",
                      default_max_tokens=512, supports_n_test=False),
    "jailbreak": dict(task=JAILBREAK_TASK, ood_sets=JAILBREAK_OOD_SETS, default_ood="jbb,toxicchat", load=load_real_jailbreak_dataset,
                      human=HumanWrittenJailbreakBaseline, bare=JAILBREAK_BARE_INSTRUCTION, source="jackhhao", source_title="jackhhao",
                      default_max_tokens=256, supports_n_test=True),
}

DEFAULT_MODEL = {"groq": "openai/gpt-oss-20b", "ollama": "llama3.1"}
BUDGET = 180
SEED = 42
N_PER_SPLIT = 30


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=list(TASKS), default="reasoning",
                        help="reasoning = GSM8K -> new math sets (default). jailbreak = prompt safety (Unsafe/Safe): jackhhao -> JailbreakBench + ToxicChat")
    parser.add_argument("--backend", choices=["groq", "ollama"], default="groq")
    parser.add_argument("--model", default=None)
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--n-per-split", type=int, default=N_PER_SPLIT)
    parser.add_argument("--n-test", type=int, default=None,
                        help="size of every reported test set (source and new data); default = --n-per-split. jailbreak task only. "
                             "A maximum: a dataset that cannot supply that many gives fewer, and a note says so. Costs final-evaluation calls only.")
    parser.add_argument("--samples-dir", default="samples",
                        help="the sampled questions are saved here per seed and reused on later runs, so the sample never changes. "
                             "Delete a file to draw a new sample. Empty string = do not save.")
    parser.add_argument("--prepare-only", action="store_true",
                        help="only draw (or load) and save the samples for every seed, print their sizes, and stop; no model calls")
    parser.add_argument("--seeds", type=int, default=1, help="number of seeds; each one draws a different sample of questions")
    parser.add_argument("--split-mode", choices=["same", "train_test"], default="same")
    parser.add_argument("--start", choices=["default", "bare"], default="default", help="bare = optimizers start from a minimal instruction ('Solve the math word problem.' / 'Classify the prompt as Unsafe or Safe.')")
    parser.add_argument("--proposal-temp", type=float, default=None, help="temperature for the optimizers' proposal calls")
    parser.add_argument("--optimizers", default="opro,evoprompt",
                        help="comma-separated names and/or groups. Names: " + ", ".join(OPTIMIZERS) + ". Groups: " + ", ".join(GROUPS)
                             + ". 'oracle' tunes on a sample of the new dataset (an upper bound). Ones whose package is missing are skipped with a note.")
    parser.add_argument("--ood", default=None,
                        help="comma-separated new datasets to evaluate on (reasoning: " + ", ".join(REASONING_OOD_SETS) + "; jailbreak: "
                             + ", ".join(JAILBREAK_OOD_SETS) + "). Default: svamp for reasoning, jbb,toxicchat for jailbreak. "
                             "Two or more are needed for cross-domain variance and a meaningful worst case.")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="cap on each answer's length; answers that hit it are logged as truncated (use analyze.py to check whether that matters)")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--resume", action="store_true", help="skip runs already saved in --log-dir")
    return parser.parse_args()


def sample_path(args, seed, ood_sets):
    test = f"_t{args.n_test}" if args.n_test is not None else ""
    return os.path.join(args.samples_dir, f"{args.task}_seed{seed}_n{args.n_per_split}{test}_{args.split_mode}_{'-'.join(ood_sets)}.json")


def get_dataset(spec_task, args, seed, ood_sets):
    """Load the saved sample for this seed and settings if there is one, otherwise draw it and save it."""
    path = sample_path(args, seed, ood_sets) if args.samples_dir else None
    if path and os.path.exists(path):
        dataset = load_saved_dataset(path)
        try:
            check_splits(dataset)
        except ValueError as exc:
            raise SystemExit(f"The saved sample {path} is not usable: {exc}\nDelete it (and any logs made from it) to draw a new one.")
        print(f"  reusing the saved sample {path}")
        for note in dataset.notes:
            print(f"  note: {note}")
    else:
        kwargs = {"n_test": args.n_test} if args.n_test is not None else {}
        dataset = spec_task["load"](n_per_split=args.n_per_split, seed=seed, split_mode=args.split_mode, ood_sets=ood_sets, **kwargs)
        if path:
            save_dataset(dataset, path, meta={"task": args.task, "seed": seed, "n_per_split": args.n_per_split, "n_test": args.n_test,
                                              "split_mode": args.split_mode, "ood": ood_sets})
            print(f"  saved the sample to {path}")
    print("  sizes: dev {} | confirm {} | source test {} | ".format(len(dataset.source.dev), len(dataset.source.confirm), len(dataset.source.test))
          + " | ".join(f"{k} test {len(v)}, oracle sample {len(dataset.ood_val.get(k, []))}" for k, v in dataset.ood.items()))
    return dataset


def main() -> None:
    args = parse_args()
    spec_task = TASKS[args.task]
    task, OOD_SETS = spec_task["task"], spec_task["ood_sets"]
    if args.max_tokens is None:
        args.max_tokens = spec_task["default_max_tokens"]
    if args.ood is None:
        args.ood = spec_task["default_ood"]
    if args.n_test is not None and not spec_task["supports_n_test"]:
        raise SystemExit("--n-test is only available for --task jailbreak (the reasoning test size is --n-per-split).")
    model = args.model or DEFAULT_MODEL[args.backend]

    def backend_factory():
        if args.backend == "ollama":
            return OllamaBackend(model=model, max_tokens=args.max_tokens)
        return GroqBackend(model=model, max_tokens=args.max_tokens)

    try:
        specs = resolve(args.optimizers)
    except ValueError as exc:
        raise SystemExit(str(exc))
    runnable = []
    for spec in specs:
        ok, why = available(spec)
        if ok:
            runnable.append(spec)
        else:
            print(f"Skipping {spec.name}: {why}")
    methods = [("Zero-shot", ZeroShotBaseline, 1), ("Human-written", spec_task["human"], 1)]
    # SAPO and entropy score each prompt several times, so they get a proportionally larger budget
    methods += [(spec.name, spec.cls, args.budget * spec.budget_mult) for spec in runnable]
    ood_sets = [k.strip().lower() for k in args.ood.split(",") if k.strip()]
    bad = [k for k in ood_sets if k not in OOD_SETS]
    if bad or not ood_sets:
        raise SystemExit(f"Unknown --ood value(s): {', '.join(bad) or '(none given)'}. Choose from: {', '.join(OOD_SETS)}")
    config = {
        "dataset": f"{spec_task['source']} -> " + " + ".join(ood_sets),
        "n_per_split": args.n_per_split,
        "n_test_requested": args.n_test if args.n_test is not None else args.n_per_split,
        "split_mode": args.split_mode,
        "start": args.start,
    }

    if args.prepare_only:
        for seed in range(SEED, SEED + args.seeds):
            print(f"\nSeed {seed}:")
            get_dataset(spec_task, args, seed, ood_sets)
        return

    by_method = {name: [] for name, _, _ in methods}
    failures = []
    for seed in range(SEED, SEED + args.seeds):
        sizes = f"{args.n_per_split} tuning" + (f", up to {args.n_test} test" if args.n_test is not None else "") + f" per split, {args.split_mode}"
        print(f"\nSeed {seed}: loading data ({sizes})...")
        dataset = get_dataset(spec_task, args, seed, ood_sets)
        if args.start == "bare":
            dataset.base_instruction = spec_task["bare"]

        results = []
        for name, optimizer_cls, budget in methods:
            existing = find_run(name, seed, args.log_dir) if args.resume else None
            if existing:
                print(f"Skipping {name}, found {existing}")
                result = load_run(existing)
            else:
                print(f"Running {name}...")
                try:
                    result = run_experiment(
                        name, optimizer_cls, backend_factory, dataset, budget=budget, seed=seed,
                        task=task, proposal_temperature=args.proposal_temp, config=config,
                    )
                except Exception as exc:  # one failing method must not lose hours of other runs; --resume retries it
                    failures.append((name, seed, f"{type(exc).__name__}: {exc}"))
                    print(f"  FAILED: {type(exc).__name__}: {exc}")
                    continue
                print(f"  logged to {save_run(result, args.log_dir)}")
            results.append(result)
            by_method[name].append(result)

        print()
        print(f"Model: {model} (via {args.backend}) | data: {spec_task['source_title']} -> {' + '.join(o.upper() for o in ood_sets)} | seed {seed}")
        print(build_report(results))

    if failures:
        print("\nFailed (not logged; run again with --resume to retry them):")
        for name, seed, why in failures:
            print(f"  {name} (seed {seed}): {why}")

    if args.seeds > 1:
        print()
        print(f"Mean +/- sd over {args.seeds} seeds")
        print(build_multiseed_report({k: v for k, v in by_method.items() if v}))


if __name__ == "__main__":
    main()
