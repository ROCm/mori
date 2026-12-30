# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Command-line entry point for the ``mori`` package.

Exposes the bundled environment helper shell scripts (originally under
``tools/`` in the source repo) as subcommands so users can run e.g.::

    mori check [peer_ip]
    source $(mori setup --path)

after a plain ``pip install amd_mori``.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional


_SCRIPTS_DIR = Path(__file__).resolve().parent / "tools"

_SCRIPT_FILES = {
    "check": "env_check.sh",
    "setup": "env_setup.sh",
    "diagnose": "diagnose_env.sh",
    "probe": "mori_probe.py",
}


def _script_path(name: str) -> Path:
    fname = _SCRIPT_FILES[name]
    p = _SCRIPTS_DIR / fname
    if not p.is_file():
        raise FileNotFoundError(
            f"bundled script '{fname}' not found at {p}. "
            "The mori package may have been installed incorrectly."
        )
    return p


def _ensure_bash() -> str:
    bash = shutil.which("bash")
    if not bash:
        print(
            "[mori] bash not found in PATH; cannot run shell helpers.", file=sys.stderr
        )
        sys.exit(127)
    return bash


def _run_script(name: str, args: List[str]) -> int:
    path = _script_path(name)
    # Make sure it's executable for the user; harmless if already is.
    try:
        os.chmod(path, os.stat(path).st_mode | 0o111)
    except OSError:
        pass
    bash = _ensure_bash()
    os.execv(bash, [bash, str(path), *args])
    return 0  # unreachable


def _probe():
    """The bundled mori_probe.py as a module: the checks, `mori record` and `mori schema`."""
    import importlib

    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    return importlib.import_module("mori_probe")


def _cmd_check(rest: List[str]) -> int:
    if "--schema" in rest:  # the script does not know the version
        return _cmd_schema(["check"])
    return _run_script("check", rest)


def _cmd_record(rest: List[str]) -> int:
    from . import netmon_entry

    return _probe().record_main(
        rest, netmon_entry.binary_path(), netmon_entry.report_main
    )


def _cmd_skills(rest: List[str]) -> int:
    """``mori skills list | install``: the agent skills shipped with the package."""
    src = Path(__file__).resolve().parent / "skills"
    have = sorted(p.parent.name for p in src.glob("*/SKILL.md"))
    parser = argparse.ArgumentParser(
        prog="mori skills", description="Agent skills shipped with mori."
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("list", help="list the skills (default)")
    ins = sub.add_parser("install", help="copy them where the agent looks for skills")
    ins.add_argument("names", nargs="*", metavar="NAME", help="default: all")
    ins.add_argument(
        "--dir",
        default=".claude/skills",
        help="target directory (default: %(default)s)",
    )
    ins.add_argument("--force", action="store_true", help="replace existing copies")
    ns = parser.parse_args(rest)
    if ns.cmd != "install":
        print("\n".join(have))
        return 0
    unknown = set(ns.names) - set(have)
    if unknown or not have:
        parser.error(f"no such skill: {', '.join(sorted(unknown)) or 'none shipped'}")
    dst = Path(ns.dir).expanduser()
    kept = 0
    for name in ns.names or have:
        if (dst / name).exists():
            if not ns.force:
                print(f"kept {dst / name} (use --force to replace it)", file=sys.stderr)
                kept += 1
                continue
            shutil.rmtree(dst / name)
        shutil.copytree(src / name, dst / name)
        print(f"installed {dst / name}")
    return 1 if kept else 0


def _cmd_diagnose(rest: List[str]) -> int:
    return _run_script("diagnose", rest)


def _cmd_setup(rest: List[str]) -> int:
    """Handle ``mori setup``.

    ``env_setup.sh`` does two things:

    1. Configures PFC / DSCP / DCQCN on the detected NICs (ionic via
       ``nicctl``, bnxt via ``dcb``/configfs, mlx5 via ``mlnx_qos``/
       ``mlxconfig``). These are system-side changes that persist beyond
       the calling process — running the script as a normal subprocess
       is sufficient.
    2. Exports ``MORI_RDMA_SL`` / ``MORI_RDMA_TC`` for the calling
       shell. A Python entry point cannot mutate its parent shell's
       environment, so getting these into your current shell requires
       *sourcing* the script (e.g. ``source $(mori setup --path)``).

    Default behavior (``mori setup``): execute the script as a
    subprocess so the NIC configuration is applied. The exported
    variables will be lost once the script returns; if you need them in
    your shell, re-run via ``source $(mori setup --path)``.

    ``mori setup --path``: print only the absolute path, suitable for
    shell substitution: ``source $(mori setup --path)``.

    Ionic/Pollara QoS parameters are read from ``~/.mori/mori.conf``. On the
    first setup of an Ionic host, the bundled template is copied there.
    ``--config`` selects another path.
    """
    parser = argparse.ArgumentParser(
        prog="mori setup",
        description=(
            "Run env_setup.sh to configure PFC / DSCP / DCQCN on the detected "
            "ionic/bnxt/mlx5 NICs. To also pick up the exported MORI_RDMA_SL / "
            "MORI_RDMA_TC variables in your current shell, source the script "
            "instead: `source $(mori setup --path)`."
        ),
        epilog=(
            "Examples:\n"
            "    mori setup                   # apply NIC config (env vars do NOT persist)\n"
            "    mori setup --config FILE     # use an explicit Ionic QoS config\n"
            "    mori setup --dry-run         # list what would be written and what that changes\n"
            "    source $(mori setup --path)  # apply NIC config AND export MORI_RDMA_SL/TC\n"
            "    mori setup --path            # print only the absolute script path\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--path",
        action="store_true",
        help=(
            "print only the absolute path of env_setup.sh and exit "
            "(use with `source $(mori setup --path)` to export env vars)"
        ),
    )
    parser.add_argument(
        "--config",
        metavar="FILE",
        help=(
            "Ionic QoS configuration path (default: ~/.mori/mori.conf; "
            "created from the bundled template on first use)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "change nothing: list the vendor, NICs and ports that would be "
            "configured, the values, which of them differ from now, and the commands"
        ),
    )
    ns = parser.parse_args(rest)

    path = _script_path("setup")
    if ns.path:
        print(path)
        return 0

    script_args = ["--dry-run"] if ns.dry_run else []
    if ns.config:
        script_args.extend(["--config", str(Path(ns.config).expanduser())])
    if ns.dry_run:
        return _run_script("setup", script_args)

    # Run the script as a subprocess so NIC-side config (sudo nicctl ...)
    # is applied. Note the exported MORI_RDMA_SL / MORI_RDMA_TC will not
    # propagate back to the caller's shell — for that, source the script.
    print(
        "[mori] running env_setup.sh (NIC config will be applied; "
        "MORI_RDMA_SL/TC are printed, not exported: `source $(mori setup --path)` "
        "exports them, and configures the NICs once more)",
        file=sys.stderr,
    )
    return _run_script("setup", script_args)


def _cmd_path(rest: List[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="mori path",
        description="Print the absolute path of a bundled mori script.",
    )
    parser.add_argument(
        "name",
        choices=sorted(_SCRIPT_FILES.keys()),
        help="bundled script name",
    )
    ns = parser.parse_args(rest)
    print(_script_path(ns.name))
    return 0


def _cmd_netmon(rest: List[str]) -> int:
    """``mori netmon ...``: the ainic-netmon collector (``mori netmon --path`` prints it)."""
    from . import netmon_entry

    if rest[:1] == ["--path"]:
        print(netmon_entry.binary_path())
        return 0
    return netmon_entry.run(rest)


def _cmd_xgmi_netmon(rest: List[str]) -> int:
    """``mori xgmi-netmon ...``: the xgmi-netmon recorder (``--path`` prints its location)."""
    from . import xgmi_netmon_entry

    if rest[:1] == ["--path"]:
        print(xgmi_netmon_entry.binary_path())
        return 0
    return xgmi_netmon_entry.run(rest)


def _cmd_netmon_report(rest: List[str]) -> int:
    from . import netmon_entry

    return netmon_entry.report_main(rest)


def _cmd_netmon_import(rest: List[str]) -> int:
    from . import netmon_entry

    return netmon_entry.import_main(rest)


def _cmd_umbp(rest: List[str]) -> int:
    """Inspect and tune UMBP pool rules."""
    from . import umbp_entry

    return umbp_entry.main(rest) or 0


def _version() -> str:
    try:
        from . import __version__  # type: ignore[attr-defined]
    except Exception:
        try:
            from ._version import __version__  # type: ignore
        except Exception:
            __version__ = "unknown"
    return __version__


def _cmd_version(_rest: List[str]) -> int:
    print(f"mori {_version()}")
    return 0


def _cmd_schema(rest: List[str]) -> int:
    commands = {name: desc for name, (_fn, desc) in _COMMANDS.items()}
    return _probe().schema_main(rest, commands, _version())


_COMMANDS = {
    "check": (
        _cmd_check,
        "check this host [and a peer] with traffic; --json: read-only, no load",
    ),
    "record": (_cmd_record, "record NIC counters on several hosts, and summarize"),
    "skills": (_cmd_skills, "list or install the agent skills shipped with mori"),
    "setup": (
        _cmd_setup,
        "run env_setup.sh (use `source $(mori setup --path)` to export env vars)",
    ),
    "diagnose": (_cmd_diagnose, "run diagnose_env.sh"),
    "path": (_cmd_path, "print the absolute path of a bundled script"),
    "netmon": (_cmd_netmon, "AINIC counter collector (same as `ainic-netmon`)"),
    "netmon-report": (
        _cmd_netmon_report,
        "report/CSV for netmon recordings (same as `ainic-netmon-report`)",
    ),
    "netmon-import": (
        _cmd_netmon_import,
        "import netmon recordings into VictoriaMetrics (same as `ainic-netmon-import`)",
    ),
    "xgmi-netmon": (
        _cmd_xgmi_netmon,
        "XGMI bandwidth recorder (same as `xgmi-netmon`)",
    ),
    "umbp": (
        _cmd_umbp,
        "inspect or tune pool rules (state | apply | objects | profile | tune | settings)",
    ),
    "schema": (_cmd_schema, "options, output fields and errors as JSON, for agents"),
    "version": (_cmd_version, "print mori version"),
}


def _print_usage() -> None:
    lines = [
        "usage: mori <command> [args...]",
        "",
        "Commands:",
    ]
    width = max(len(c) for c in _COMMANDS)
    for name, (_fn, desc) in _COMMANDS.items():
        lines.append(f"  {name:<{width}}  {desc}")
    lines.extend(
        [
            "",
            "Examples:",
            "  mori check 10.0.0.2          # run env_check.sh against a peer: saturates the NICs,",
            "                               # so it asks first (a script passes --yes)",
            "  mori check --json            # read-only check of this host, no traffic",
            "  mori check 10.0.0.2 --json   # both hosts compared, and do their NICs connect",
            "  mori record 10.0.0.2 -d 30s  # NIC counters of both hosts at the same time",
            "  mori setup --dry-run         # what `mori setup` would write and where; changes nothing",
            "  mori setup                   # configure NICs (env vars do NOT persist in shell)",
            "  source $(mori setup --path)  # configure NICs AND export MORI_RDMA_SL/TC",
            "  mori path check              # print path to env_check.sh",
            "  mori netmon record -o DIR -d 60s   # record AINIC counters (see tools/netmon)",
            "  mori xgmi-netmon record -o DIR -d 60s   # record XGMI bandwidth (see tools/xgmi_netmon)",
            "  mori umbp state --address unix:/tmp/umbp.sock   # a UMBP store's pool-rules state",
        ]
    )
    print("\n".join(lines))


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if not args or args[0] in {"-h", "--help", "help"}:
        _print_usage()
        return 0

    cmd, *rest = args
    entry = _COMMANDS.get(cmd)
    if entry is None:
        if "--json" in rest:
            err = {"kind": "usage", "message": f"unknown command '{cmd}'"}
            print(
                json.dumps({"error": {**err, "hint": "mori schema"}}), file=sys.stderr
            )
            return 2
        print(f"mori: unknown command '{cmd}'\n", file=sys.stderr)
        _print_usage()
        return 2

    fn, _desc = entry
    return fn(rest) or 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
