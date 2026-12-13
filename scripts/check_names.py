"""Flag names that are used but never defined anywhere in a file (a cheap stand-in for pyflakes, which the env lacks).

    python scripts/check_names.py FILE [FILE ...]

(2026-11-14: a missing helper, wait_for_quiet, crashed the loop on the robot; compiling alone does not catch that.) Prints each file with
its undefined names (module-level dunders excepted) and exits 1 if any file has one.
"""
import ast
import builtins
import sys

IGNORE = {"__file__", "__name__", "__doc__"}


def undefined(path):
    tree = ast.parse(open(path).read())
    defined = set(dir(builtins)) | IGNORE
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            for x in a.args + a.kwonlyargs + a.posonlyargs + [v for v in (a.vararg, a.kwarg) if v]:
                defined.add(x.arg)
        elif isinstance(node, ast.Import):
            defined.update((x.asname or x.name).split(".")[0] for x in node.names)
        elif isinstance(node, ast.ImportFrom):
            defined.update(x.asname or x.name for x in node.names)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            defined.update(node.names)
        elif isinstance(node, ast.NamedExpr):
            defined.add(node.target.id)
    return sorted({(n.id, n.lineno) for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in defined},
                  key=lambda t: t[1])


if __name__ == "__main__":
    bad = False
    for f in sys.argv[1:]:
        u = undefined(f)
        print(f, "OK" if not u else f"UNDEFINED: {u[:20]}")
        bad |= bool(u)
    sys.exit(1 if bad else 0)
