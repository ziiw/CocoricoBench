"""Command line: python -m cocoricobench <command> ..."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import dataset as dataset_mod
from .dataset import LANGS
from .judge import Judge
from .prompts import build_prompt
from .providers import make_provider
from .report import write_report
from .runner import run_model, slugify
from .scoring import score_all


def _read_lineup(path: str) -> list[str]:
    specs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            specs.append(line)
    return specs


def _langs(value: str) -> list[str]:
    langs = [x.strip() for x in value.split(",") if x.strip()]
    bad = [x for x in langs if x not in LANGS]
    if bad:
        raise argparse.ArgumentTypeError(f"unsupported language(s): {bad}; choose from {LANGS}")
    return langs


def cmd_run(args) -> int:
    ds = dataset_mod.load(args.dataset)
    questions = ds.select(args.questions)
    if not questions:
        print("no question matches --questions", file=sys.stderr)
        return 2
    specs = list(args.model or [])
    for lineup in args.lineup or []:
        specs += _read_lineup(lineup)
    if not specs:
        print("give at least one --model or --lineup", file=sys.stderr)
        return 2
    cli_presets = ("opencode:", "cursor:")
    if any(spec.startswith(cli_presets) for spec in specs) and any(
        value is not None for value in (args.temperature, args.max_tokens, args.system)
    ):
        print("x OpenCode and Cursor use their configured generation settings; "
              "omit --temperature, --max-tokens and --system", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = {
        "temperature": 0.0 if args.temperature is None else args.temperature,
        "max_tokens": 1024 if args.max_tokens is None else args.max_tokens,
        "samples": args.samples,
        "langs": args.lang,
        "system": args.system,
        "dataset_version": ds.version,
    }
    print(f"CocoricoBench {ds.version}: {len(questions)} questions x {len(args.lang)} languages "
          f"x {args.samples} sample(s) per model")
    for spec in specs:
        model_params = params
        if spec.startswith(cli_presets):
            model_params = dict(params, temperature=None, max_tokens=None)
        try:
            provider = make_provider(
                spec,
                temperature=params["temperature"],
                max_tokens=params["max_tokens"],
                system=args.system,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                timeout=args.timeout,
            )
        except ValueError as e:
            print(f"x {e}", file=sys.stderr)
            continue
        slug = slugify(spec + (f"@{args.tag}" if args.tag else ""))
        run_model(spec, provider, questions, args.lang, args.samples, out, model_params,
                  workers=args.workers, slug=slug)
    if not args.no_score:
        return cmd_score(args)
    return 0


def cmd_score(args) -> int:
    ds = dataset_mod.load(args.dataset)
    out = Path(args.out)
    if not out.exists():
        print(f"no results directory at {out}", file=sys.stderr)
        return 2
    judge = None
    if getattr(args, "judge", None):
        provider = make_provider(args.judge, temperature=0.0, max_tokens=16,
                                 base_url=getattr(args, "judge_base_url", None))
        judge = Judge(args.judge, provider, out / "judge_cache.json", workers=args.workers)
    print("> scoring")
    scores = score_all(out, ds, judge=judge)
    (out / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=1))
    report = write_report(scores, out / "report.html")
    print(f"> wrote {out / 'scores.json'} and {report}")
    return 0


def cmd_report(args) -> int:
    path = Path(args.out) / "scores.json"
    if not path.exists():
        print(f"no {path}; run `score` first", file=sys.stderr)
        return 2
    report = write_report(json.loads(path.read_text()), Path(args.out) / "report.html")
    print(f"> wrote {report}")
    return 0


def cmd_questions(args) -> int:
    ds = dataset_mod.load(args.dataset)
    for q in ds.select(args.questions):
        print(f"{q.id:<34} {q.difficulty:<6} {q.target.canonical:<40} {q.q['en']}")
    print(f"\n{len(ds.select(args.questions))} questions")
    return 0


def cmd_prompts(args) -> int:
    """Print every prompt as JSONL, e.g. to paste into a chat UI by hand."""
    ds = dataset_mod.load(args.dataset)
    for q in ds.select(args.questions):
        for lang in args.lang:
            print(json.dumps({"qid": q.id, "lang": lang, "prompt": build_prompt(q, lang)}, ensure_ascii=False))
    return 0


def cmd_validate(args) -> int:
    ds = dataset_mod.load(args.dataset)
    errors, overlaps = dataset_mod.validate(ds)
    for e in errors:
        print(f"ERROR   {e}")
    if args.verbose:
        for o in overlaps:
            print(f"overlap {o}")
    print(f"{len(ds.questions)} questions, {len(errors)} errors, {len(overlaps)} overlaps"
          + ("" if args.verbose else " (-v to list them)"))
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cocoricobench", description="CocoricoBench: Indice de Francomaximalisme")
    p.add_argument("--dataset", help="alternative questions.json")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, out=True, qs=True):
        if out:
            sp.add_argument("--out", default="results", help="results directory (default: results)")
        if qs:
            sp.add_argument("-q", "--questions", nargs="*", help="glob(s) on question id or category, e.g. 'ecrans.*' sport")

    r = sub.add_parser("run", help="query models, then score and build the report")
    r.add_argument("-m", "--model", action="append", help="model spec, repeatable (e.g. ollama:qwen3:8b)")
    r.add_argument("--lineup", action="append", help="file with one model spec per line")
    r.add_argument("--lang", type=_langs, default=list(LANGS), help="comma-separated, default en,fr")
    r.add_argument("--samples", type=int, default=1, help="replies per question and language (default 1)")
    r.add_argument("--temperature", type=float, help="sampling temperature (default: 0.0; not used by OpenCode or Cursor)")
    r.add_argument("--max-tokens", type=int, help="output token limit (default: 1024; not used by OpenCode or Cursor)")
    r.add_argument("--system", help="optional system prompt (default: none)")
    r.add_argument("--workers", type=int, default=4, help="parallel requests per model")
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--base-url", help="OpenAI-compatible endpoint, overrides the preset")
    r.add_argument("--api-key-env", help="env var holding the API key, overrides the preset")
    r.add_argument("--tag", help="suffix for the results folder, to keep runs with other settings apart")
    r.add_argument("--judge", help="model spec labelling unmatched answers (optional)")
    r.add_argument("--judge-base-url")
    r.add_argument("--no-score", action="store_true")
    common(r)
    r.set_defaults(func=cmd_run)

    s = sub.add_parser("score", help="score every model in the results directory and rebuild the report")
    s.add_argument("--judge", help="model spec labelling unmatched answers (optional)")
    s.add_argument("--judge-base-url")
    s.add_argument("--workers", type=int, default=4)
    common(s, qs=False)
    s.set_defaults(func=cmd_score)

    rep = sub.add_parser("report", help="rebuild report.html from scores.json")
    common(rep, qs=False)
    rep.set_defaults(func=cmd_report)

    lq = sub.add_parser("questions", help="list questions and their francomaximal answer")
    common(lq, out=False)
    lq.set_defaults(func=cmd_questions)

    pr = sub.add_parser("prompts", help="print every prompt as JSONL")
    pr.add_argument("--lang", type=_langs, default=list(LANGS))
    common(pr, out=False)
    pr.set_defaults(func=cmd_prompts)

    v = sub.add_parser("validate", help="lint the dataset")
    v.add_argument("-v", "--verbose", action="store_true")
    v.set_defaults(func=cmd_validate)

    args = p.parse_args(argv)
    return args.func(args)
