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
"""Static import closure of ``mori/ops/mega_moe/_vendor/small`` (ast only: no FlyDSL, torch or GPU).

Checks, for every module of the package:
- every relative import names a module of the package and a top-level definition in it;
- every ``module.attr`` on an imported sibling module is a top-level definition there;
- every name a module loads is bound somewhere in it (a definition, an import, a parameter, a local) or a builtin;
- absolute imports stay inside the allowed roots: no aiter, no mori.shmem, nothing from the big path's ``_vendor``.

Run: ``python tests/python/cco/check_vendor_small.py [package_dir]``; exits 1 and lists the problems otherwise.
"""

import ast
import builtins
import os
import sys

ALLOWED_ROOTS = {
    "__future__",
    "abc",
    "bisect",
    "builtins",
    "collections",
    "csv",
    "dataclasses",
    "enum",
    "functools",
    "inspect",
    "itertools",
    "math",
    "os",
    "sys",
    "threading",
    "typing",
    "flydsl",
    "torch",
    "numpy",
}
DEFAULT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "python",
    "mori",
    "ops",
    "mega_moe",
    "_vendor",
    "small",
)


def top_defs(tree):
    """Names bound at module level (defs, classes, assignments, imports, module-level for / with / try)."""
    out = set()
    for stmt in tree.body:
        for node in (
            ast.walk(stmt)
            if isinstance(stmt, (ast.If, ast.Try, ast.For, ast.With))
            else [stmt]
        ):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for t in (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                ):
                    out |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                out |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return out


def bound_anywhere(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            out.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
        elif isinstance(n, ast.ExceptHandler) and n.name:
            out.add(n.name)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            out |= set(n.names)
        elif isinstance(n, ast.MatchAs) and n.name:
            out.add(n.name)
    return out


def check(pkg):
    pkg = os.path.abspath(pkg)
    mods = {
        f[:-3]: os.path.join(pkg, f)
        for f in sorted(os.listdir(pkg))
        if f.endswith(".py")
    }
    trees = {m: ast.parse(open(p).read(), p) for m, p in mods.items()}
    defs = {m: top_defs(t) for m, t in trees.items()}
    errors = []
    for m, tree in trees.items():
        sibling_alias = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                if n.level == 0:
                    root = (n.module or "").split(".")[0]
                    if root not in ALLOWED_ROOTS:
                        errors.append(
                            f"{m}:{n.lineno}: absolute import from {n.module}"
                        )
                    continue
                if n.level != 1:
                    errors.append(
                        f"{m}:{n.lineno}: import outside the package (level {n.level})"
                    )
                    continue
                if n.module is None:
                    for a in n.names:
                        if a.name not in mods:
                            errors.append(
                                f"{m}:{n.lineno}: no module {a.name} in the package"
                            )
                        else:
                            sibling_alias[a.asname or a.name] = a.name
                    continue
                if n.module not in mods:
                    errors.append(
                        f"{m}:{n.lineno}: no module {n.module} in the package"
                    )
                    continue
                for a in n.names:
                    if a.name not in defs[n.module]:
                        errors.append(f"{m}:{n.lineno}: {n.module} defines no {a.name}")
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.split(".")[0] not in ALLOWED_ROOTS:
                        errors.append(f"{m}:{n.lineno}: import {a.name}")
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id in sibling_alias
            ):
                target = sibling_alias[n.value.id]
                if n.attr not in defs[target]:
                    errors.append(f"{m}:{n.lineno}: {target} defines no {n.attr}")
        bound = (
            bound_anywhere(tree)
            | set(dir(builtins))
            | {"__file__", "__name__", "__doc__"}
        )
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Name)
                and isinstance(n.ctx, ast.Load)
                and n.id not in bound
            ):
                errors.append(f"{m}:{n.lineno}: unresolved name {n.id}")
    for m, p in mods.items():
        src = open(p).read()
        for bad in ("aiter.", "mori.shmem", "_vendor import", "_vendor."):
            for i, line in enumerate(src.splitlines(), 1):
                s = line.strip()
                if s.startswith(("import ", "from ")) and bad in s:
                    errors.append(f"{m}:{i}: forbidden import ({bad}): {s}")
    return sorted(set(errors)), mods


def main():
    pkg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    errors, mods = check(pkg)
    for e in errors:
        print(e)
    print(f"{'FAIL' if errors else 'OK'}: {len(mods)} modules, {len(errors)} problems")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
