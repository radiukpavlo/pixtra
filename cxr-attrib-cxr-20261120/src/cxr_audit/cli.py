"""Single command-line interface: ``python -m cxr_audit.cli <stage-id | stage-name> [options]``.

Utility commands:

* ``stages [--json]``: print the S00-S20 stage graph with its freezes and gates;
* ``status --blocked <BLOCKED_DATA_ACCESS|BLOCKED_COMPUTE> --run-id <id> --resource <r> ...``: blocked-artifact
  protocol (SPECIFICATION.md §14.4);
* ``budget [--reconcile <wave_id> --actual-usd <x>]``: Modal spend against the configured cap (draft $200 pending A7) (``cloud/modal_ledger.csv``).

Every stage is addressable by id or name (``S07`` or ``finetune-full``). Exit codes: 0 success, 2 usage error,
3 stage not implemented yet (:class:`cxr_audit._stub.NotImplementedStage`), 4 refused by a gate or policy.
Listing the graph imports neither torch nor modal.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cxr_audit._stub import EXIT_NOT_IMPLEMENTED, NotImplementedStage
from cxr_audit.stages import STAGES, Option, Stage, as_dict, format_graph, get_stage

EXIT_REFUSED = 4
_TYPES = {"str": str, "int": int, "float": float, "path": str}


def _add_option(parser: argparse.ArgumentParser, opt: Option) -> None:
    flag = f"--{opt.name}"
    if opt.type == "flag":
        parser.add_argument(flag, action="store_true", help=opt.help)
        return
    kwargs: dict[str, Any] = {"type": _TYPES[opt.type], "default": opt.default, "help": opt.help or None}
    if opt.choices is not None:
        kwargs["choices"] = opt.choices
    if opt.multiple:
        kwargs["nargs"] = "+"
    parser.add_argument(flag, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cxr_audit.cli", description="CXR-TRANS-AUDIT v4 stage pipeline")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")
    p = sub.add_parser("stages", help="print the stage graph")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p = sub.add_parser("status", help="blocked-artifact protocol (SPECIFICATION.md §14.4)")
    p.add_argument("--blocked", required=True, choices=("BLOCKED_DATA_ACCESS", "BLOCKED_COMPUTE"))
    p.add_argument("--run-id")
    p.add_argument("--run-root", help="defaults to artifacts/<run-id>")
    p.add_argument("--resource", action="append", required=True)
    p.add_argument("--marker", action="append", default=[], help="data-bearing artifact replaced by <name>.BLOCKED")
    p.add_argument("--note", default="")
    p = sub.add_parser("budget", help="Modal spend against the cap")
    p.add_argument("--reconcile", metavar="WAVE_ID")
    p.add_argument("--actual-usd", type=float)
    p.add_argument("--note", default="")
    p = sub.add_parser("recipe-lock", help="create or verify the S05-only recipe lock (HG-8a)")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--report", help="S04 pretraining probe report, relative to the repository")
    p.add_argument("--approval-text", help="verbatim PI approval; never inferred")
    p.add_argument("--approval-date", help="date of the PI approval, YYYY-MM-DD")
    p = sub.add_parser("rehearsal", help="two-fit rehearsal: a conditional plan of both fits only; cloud routes refuse")
    p.add_argument("--mode", required=True, choices=("plan", "rehearse", "reconcile"))
    p.add_argument("--fit", choices=("convnext_tiny", "resnet50"),
                   help="rehearse/reconcile only, and refused with every cloud route; plan refuses it")
    p.add_argument("--terms", help="plan: the provider-terms record")
    p.add_argument("--terms-sha256", help="plan: the SHA-256 that pins it")
    p.add_argument("--trace-report", help="plan: a new file for the candidate import trace; never overwritten")
    p = sub.add_parser("mimic-cloud", help="offline PhysioNet AWS planning/adoption; aggregate output only")
    p.add_argument("--action", required=True, choices=("plan", "adopt"))
    p.add_argument("--phase", required=True, choices=("index", "labels", "jpg"))
    p.add_argument("--kind", default="payload", choices=("bootstrap", "payload"))
    sub.add_parser("s01-blinded-format", help="S01 format component; original capability unbound")
    for stage in STAGES:
        sp = sub.add_parser(stage.name, aliases=[stage.id], help=f"{stage.id}: {stage.summary}")
        sp.set_defaults(stage_id=stage.id)
        sp.add_argument("--run-id", help="run identifier (artifacts/<run_id>)")
        sp.add_argument("--run-root", help="defaults to artifacts/<run-id>")
        for opt in stage.options:
            _add_option(sp, opt)
    return parser


def _run_root(run_id: str | None, run_root: str | None) -> Path:
    from cxr_audit.config import repo_root

    if run_root:
        return Path(run_root)
    if not run_id:
        raise SystemExit("--run-id or --run-root is required")
    return repo_root() / "artifacts" / run_id


def _dispatch(stage: Stage, args: argparse.Namespace) -> Any:
    module_name, func_name = stage.entrypoint.split(":")
    func = getattr(importlib.import_module(module_name), func_name)
    options = {k: v for k, v in vars(args).items() if k not in ("command", "stage_id")}
    return func(**options)


def _print_result(result: Any, out: str | None = None) -> None:
    if result is None:
        return
    text = json.dumps(result, indent=2, sort_keys=True, default=str)
    if out:
        from cxr_audit.provenance.status import write_json_atomic
        write_json_atomic(out, result)
    print(text)


_TRACE_FACT_KEYS = ("stage", "attempt", "held_attempt", "pid", "termination", "returncode", "deadline_overrun",
                    "child_record", "fence_claim", "fence_end")


def _trace_facts_line(diagnostics: Any) -> str | None:
    """The bounded, fixed-schema facts of a trace refusal (at most 2 KiB): allowlisted scalars, whether it holds and
    the first eight cleanup-fault pairs; never output, stderr, paths, argv, held records or exception text."""
    if not isinstance(diagnostics, Mapping):
        return None

    def scalar(value: Any) -> Any:
        if value is None or type(value) in (bool, int):
            return value
        if type(value) is str and 0 < len(value) <= 48 and value.isascii() and value.replace("_", "a").isalnum():
            return value
        return "unrecognized"

    record = {key: scalar(diagnostics.get(key)) for key in _TRACE_FACT_KEYS}
    record["held"] = diagnostics.get("hold") is not None
    faults = diagnostics.get("cleanup_faults")
    faults = list(faults) if type(faults) in (tuple, list) else []
    record["cleanup_faults"] = [[scalar(item[0]), scalar(item[1])] for item in faults[:8]
                                if type(item) in (tuple, list) and len(item) == 2]
    record["cleanup_fault_count"] = len(faults)
    line = "rehearsal trace facts: " + json.dumps(record, sort_keys=True, separators=(",", ":"))
    return line if len(line.encode("utf-8")) <= 2048 else 'rehearsal trace facts: {"bounded":false}'


def main(argv: Sequence[str] | None = None) -> int:
    command_argv = sys.argv[1:] if argv is None else argv
    if command_argv and command_argv[0] == "s01-blinded-format":
        print("S01 blinded format: original capability unbound.", file=sys.stderr)
        return 2
    args = build_parser().parse_args(argv)
    if args.command == "mimic-cloud":
        from cxr_audit.data.mimic_cloud import Refused, run
        try:
            _print_result(run(args.action, args.phase, args.kind))
        except Refused as exc:
            print(f"MIMIC AWS refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        except Exception:  # noqa: BLE001 - privacy boundary: never expose input-derived exception text
            # Parser, filesystem and subprocess exceptions can contain identifiers.
            print("MIMIC AWS refused: invalid_or_incomplete_private_input", file=sys.stderr)
            return EXIT_REFUSED
        return 0
    if args.command == "rehearsal":
        if args.mode != "plan":                       # before any import, read, write, subprocess or allocation
            print("rehearsal refused: cloud_route_disabled", file=sys.stderr)
            return EXIT_REFUSED
        if args.fit is not None:                      # the plan covers both fits; also before any import or read
            print("rehearsal plan refused: fit_not_applicable", file=sys.stderr)
            return EXIT_REFUSED
        from cxr_audit.cloud.rehearsal_plan import run_plan
        try:
            _print_result(run_plan(terms=args.terms, terms_sha256=args.terms_sha256, trace_report=args.trace_report))
        except PermissionError as exc:                # RehearsalRefusal: its fixed reason code, then bounded facts
            print(f"rehearsal plan refused: {getattr(exc, 'reason', 'refused')}", file=sys.stderr)
            facts = _trace_facts_line(getattr(exc, "diagnostics", None))
            if facts is not None:
                print(facts, file=sys.stderr)
            return EXIT_REFUSED
        return 0
    if args.command == "stages":
        print(json.dumps(as_dict(), indent=2) if args.json else format_graph())
        return 0
    if args.command == "status":
        from cxr_audit.provenance.status import write_blocked

        path = write_blocked(_run_root(args.run_id, args.run_root), args.blocked, args.resource, markers=args.marker,
                             note=args.note)
        print(path)
        return 0
    if args.command == "budget":
        from cxr_audit.cloud import budget
        from cxr_audit.config import load_v4, repo_root

        cloud_cfg = load_v4("cloud")
        ledger = repo_root() / str(cloud_cfg["budget"]["ledger"])
        if args.reconcile:
            if args.actual_usd is None:
                raise SystemExit("--actual-usd is required with --reconcile")
            budget.record_reconciliation(ledger, args.reconcile, args.actual_usd, note=args.note)
        _print_result(budget.budget_summary(ledger, cloud_cfg))
        return 0
    if args.command == "recipe-lock":
        from cxr_audit.train.recipe_lock import create_recipe_lock, require_recipe_lock
        try:
            if args.verify:
                result = require_recipe_lock()
                _print_result({"verified": True, "marker_sha256": result["marker_sha256"]})
            else:
                if not all((args.report, args.approval_text, args.approval_date)):
                    raise ValueError("creation requires --report, --approval-text and --approval-date")
                _print_result(create_recipe_lock(report=args.report, approval_text=args.approval_text,
                                                 approval_date=args.approval_date))
        except (PermissionError, ValueError, FileExistsError) as exc:
            print(f"S05 recipe lock: refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        return 0
    stage = get_stage(args.stage_id)
    if stage.id == "S01":
        from cxr_audit.provenance.cohort_attempt import cli_invocation

        args._invocation = cli_invocation(argv)
    try:
        result = _dispatch(stage, args)
    except NotImplementedStage as exc:
        print(f"{stage.id} {stage.name}: {exc}", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    except PermissionError as exc:
        print(f"{stage.id} {stage.name}: refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except ValueError as exc:
        from cxr_audit.stageio.contract import ContractError

        if not isinstance(exc, ContractError):
            raise
        print(f"{stage.id} {stage.name}: refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    _print_result(result, getattr(args, "out", None) if stage.id == "S04" else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
