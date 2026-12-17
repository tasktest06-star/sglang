"""Import-cost guards for `sglang.srt.managers.scheduler` (issue #10492).

`from sglang.srt.managers.scheduler import Scheduler` executes every
module-level import in the scheduler's transitive closure, so a module-level
`from sglang.srt.x import Y` added for a code path that only a minority of
launches reach is paid by every launch. Two guards:

* a live `sys.modules` check on `sglang.srt.debug_utils.pr_fix_toggle`, which
  is light enough to import on a CPU runner;
* a static pin on `scheduler.py`'s own module-level imports, because importing
  the scheduler itself needs an accelerator image.
"""

import ast
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import sglang
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Module-level imports `scheduler.py` must not grow back, mapped to the method
# that imports each one now. Every entry is a module whose own module-level
# subtree is large and that only a gated scheduler code path reaches.
DEFERRED_SUBTREES = {
    # Pulls `lora_manager` and 16 more; only --enable-lora-overlap-loading.
    "sglang.srt.lora.lora_overlap_loader": "init_lora_overlap_loader",
    # Pulls the Rust server config and `starlette`; only SGLANG_RUST_SERVER.
    "sglang.srt.rust_server.server": "maybe_init_rust_server",
    # Triton mamba kernels; only a hybrid/linear-attention model goes there.
    "sglang.kernels.ops.mamba.triton_ops": "init_mamba_backend",
    # Only a decode worker that offloads its KV cache builds this.
    "sglang.srt.disaggregation.decode_kvcache_offload_manager": (
        "maybe_init_decode_offload_manager"
    ),
    # Only an Unlimited-OCR v2 checkpoint builds this.
    "sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime": (
        "maybe_init_uocr_runtime"
    ),
}


def _package_root() -> Path:
    """The directory holding the `sglang` package, without importing `srt`."""
    return Path(sglang.__file__).resolve().parent.parent


def _module_file(module: str) -> Path | None:
    base = _package_root().joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _module_level_imports(path: Path) -> dict[str, int]:
    """Every module this file imports when Python executes it top to bottom.

    `if TYPE_CHECKING:` bodies and function bodies are excluded: neither runs
    on import. `if`/`try`/class bodies are included, because they do run.
    """

    def is_type_checking(test: ast.expr) -> bool:
        if isinstance(test, ast.Name):
            return test.id == "TYPE_CHECKING"
        return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"

    imports: dict[str, int] = {}

    def walk(statements) -> None:
        for node in statements:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.setdefault(alias.name, node.lineno)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                base = node.module or ""
                imports.setdefault(base, node.lineno)
                for alias in node.names:
                    imports.setdefault(f"{base}.{alias.name}", node.lineno)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue  # a function body runs on call, not on import
            elif isinstance(node, ast.If):
                if not is_type_checking(node.test):
                    walk(node.body)
                walk(node.orelse)
            elif isinstance(node, ast.Try):
                walk(node.body)
                walk(node.orelse)
                walk(node.finalbody)
                for handler in node.handlers:
                    walk(handler.body)
            elif isinstance(node, ast.ClassDef):
                walk(node.body)

    walk(ast.parse(path.read_text(encoding="utf-8")).body)
    return imports


class TestSchedulerDeferredImports(CustomTestCase):
    def test_gated_subtrees_stay_out_of_the_module_level_imports(self):
        source = _module_file("sglang.srt.managers.scheduler")
        self.assertIsNotNone(source, "scheduler.py not found next to sglang/")
        imports = _module_level_imports(source)
        regressed = sorted(
            {
                f"line {lineno}: {prefix} -- import it in {method} instead"
                for name, lineno in imports.items()
                for prefix, method in DEFERRED_SUBTREES.items()
                if name == prefix or name.startswith(prefix + ".")
            }
        )
        self.assertEqual(
            regressed,
            [],
            "scheduler.py imports these module trees at module level again, so "
            "every `import sglang.srt.managers.scheduler` pays for them:\n  "
            + "\n  ".join(regressed),
        )

    def test_the_pin_still_names_real_modules(self):
        """A renamed module would make the pin above silently vacuous."""
        for prefix in DEFERRED_SUBTREES:
            self.assertIsNotNone(
                _module_file(prefix), f"{prefix} is gone; update DEFERRED_SUBTREES"
            )


class TestPrFixToggleImportCost(CustomTestCase):
    """`maybe_revert_pr_fix()` runs on every scheduler start and does nothing
    unless SGLANG_DEBUG_REVERT_PR is set, so its source-patcher dependency
    (yaml, pydantic, the AST rewriter) must load only when it fires."""

    def test_importing_the_toggle_does_not_load_the_source_patcher(self):
        script = textwrap.dedent(
            """
            import sys

            before = set(sys.modules)
            import sglang.srt.debug_utils.pr_fix_toggle  # noqa: F401
            pulled = set(sys.modules) - before
            forbidden = sorted(
                name
                for name in pulled
                if name == "sglang.srt.debug_utils.source_patcher"
                or name.startswith("sglang.srt.debug_utils.source_patcher.")
                or name in ("yaml", "pydantic")
            )
            print("PULLED:" + ",".join(forbidden))
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("PULLED:", completed.stdout)
        pulled = completed.stdout.split("PULLED:", 1)[1].strip()
        self.assertEqual(
            pulled,
            "",
            "importing pr_fix_toggle loaded the source patcher again; keep the "
            "`apply_patches_from_config` import inside `_revert_pr_fix`",
        )


if __name__ == "__main__":
    unittest.main()
