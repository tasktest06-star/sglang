"""Unit tests for sglang.srt.environ: EnvField semantics, the deprecated-env
registry, and the single cache root every compiled-kernel cache hangs off."""

import os
import re
import unittest
import warnings
from unittest.mock import patch

import sglang.srt.environ as environ_module
from sglang.srt.environ import (
    _DEPRECATED_ENVS,
    EnvField,
    _DeprecatedEnv,
    envs,
    freeze_env_reads,
    redirect_third_party_caches,
    third_party_cache_defaults,
    validate_env_values,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


NV_MEGA_RUNTIME_CHILDREN = (
    "SGLANG_OPT_DSV41_DSPARK_POST_FOLD",
    "SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS",
    "SGLANG_OPT_DSV41_BLOCKWISE_REJECTION",
    "SGLANG_OPT_MXFP4_DEFERRED_FINALIZED_SHAPE",
    "SGLANG_OPT_CUTEDSL_EP_DEFERRED_FINALIZE",
    "SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH",
    "SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE",
    "SGLANG_OPT_DSV41_DSPARK_MID_FOLD",
    "SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW",
    "SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH",
    "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH",
    "SGLANG_OPT_SPEC_RELAY_IN_PLACE",
    "SGLANG_OPT_FREEZE_ENV_READS",
    "SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED",
    "SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS",
    "SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD",
    "SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY",
    "SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING",
    "SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST",
    "SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP",
    "SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND",
    "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
)


DSPARK_MOVED_ENVS = (
    "SGLANG_DSPARK_FUSED_ACCEPT_TAIL",
    "SGLANG_DSPARK_ACCEPT_TAIL_MIN_BS",
    "SGLANG_DSPARK_ACCEPT_TAIL_MAX_BS",
    "SGLANG_DSPARK_DEFER_CONTEXT_KV",
    "SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK",
    "SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD",
    "SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE",
    "SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE",
    "SGLANG_OPT_DSV41_TARGET_METADATA_EARLY",
    "SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH",
)


class TestEnvField(unittest.TestCase):
    def setUp(self):
        self.env_fields = {
            name: field
            for name, field in vars(type(envs)).items()
            if isinstance(field, EnvField)
        }
        envs.SGLANG_TEST_RETRACT.clear()
        self.addCleanup(envs.SGLANG_TEST_RETRACT.clear)

    def test_set_get_clear_is_set(self):
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

        envs.SGLANG_TEST_RETRACT.set(True)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)

        envs.SGLANG_TEST_RETRACT.clear()
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

    def test_set_to_none_is_distinct_from_clear(self):
        envs.SGLANG_TEST_RETRACT.set(None)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())

        envs.SGLANG_TEST_RETRACT.clear()
        self.assertFalse(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), False)

    def test_override_restores_previous_state(self):
        envs.SGLANG_TEST_RETRACT.set(True)
        with envs.SGLANG_TEST_RETRACT.override(None):
            self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
            self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())
        self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)

        envs.SGLANG_TEST_RETRACT.set(None)
        with envs.SGLANG_TEST_RETRACT.override(True):
            self.assertIs(envs.SGLANG_TEST_RETRACT.get(), True)
        self.assertTrue(envs.SGLANG_TEST_RETRACT.is_set())
        self.assertIsNone(envs.SGLANG_TEST_RETRACT.get())

    def test_remaining_nv_mega_children_follow_master(self):
        with patch.dict(os.environ, {name: "" for name in NV_MEGA_RUNTIME_CHILDREN}):
            for enabled in (False, True):
                with envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(enabled):
                    for name in NV_MEGA_RUNTIME_CHILDREN:
                        with self.subTest(master=enabled, child=name):
                            self.assertIs(self.env_fields[name].get(), enabled)

    def test_implicit_bool_raises(self):
        message = re.escape(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

        with self.assertRaisesRegex(RuntimeError, message):
            if envs.SGLANG_TEST_RETRACT:
                pass

        with self.assertRaisesRegex(RuntimeError, message):
            if (1 != 1) or envs.SGLANG_TEST_RETRACT:
                pass

        with self.assertRaisesRegex(RuntimeError, message):
            if envs.SGLANG_TEST_RETRACT or (1 == 1):
                pass

    def test_invalid_value_raises_naming_variable_and_type(self):
        for field, value, kind in (
            (envs.SGLANG_TEST_RETRACT, "not-a-bool", "boolean"),
            (envs.SGLANG_PORT, "not-a-port", "integer"),
            (envs.SGLANG_WARMUP_TIMEOUT, "not-a-float", "float"),
            (envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG, "{invalid-json", "JSON"),
        ):
            with self.subTest(name=field.name), field.override(value):
                with self.assertRaisesRegex(
                    ValueError, f"Invalid value for {field.name}: .*{kind}"
                ):
                    field.get()

    def test_empty_value_reads_as_unset_except_for_strings(self):
        for field in (
            envs.SGLANG_TEST_RETRACT,
            envs.SGLANG_PORT,
            envs.SGLANG_WARMUP_TIMEOUT,
            envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG,
        ):
            with self.subTest(name=field.name), field.override(""):
                self.assertFalse(field.is_set())
                self.assertEqual(field.get(), field.default)
                validate_env_values()

        for field in (envs.SGLANG_ROLE_NAMESPACES, envs.SGLANG_DISABLED_MODEL_ARCHS):
            with self.subTest(name=field.name), field.override(""):
                self.assertTrue(field.is_set())


class TestDeprecatedEnvRegistry(unittest.TestCase):
    def _apply(self, old_name, deprecation):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            deprecation.apply(old_name)
        return caught

    def test_removed_env_warns_without_forwarding(self):
        old_name = "SGLANG_TEST_REMOVED_ENV"
        os.environ[old_name] = "1"
        self.addCleanup(os.environ.pop, old_name, None)

        caught = self._apply(old_name, _DeprecatedEnv())
        self.assertIn(f"{old_name} is deprecated", str(caught[0].message))

    def test_moved_dspark_envs_warn_without_forwarding(self):
        for name in DSPARK_MOVED_ENVS:
            for value in ("0", "1"):
                with self.subTest(name=name, value=value):
                    self.assertNotIn(name, vars(type(envs)))
                    deprecation = _DEPRECATED_ENVS[name]
                    self.assertIsNone(deprecation.replacement)
                    with patch.dict(os.environ, {name: value}):
                        caught = self._apply(name, deprecation)
                    self.assertEqual(len(caught), 1)
                    self.assertIn(name, str(caught[0].message))
                    self.assertIn(
                        "Only the NVIDIA megakernel plugin runs this path now; the "
                        "variable has no effect.",
                        str(caught[0].message),
                    )

    def test_renamed_env_forwards_value(self):
        old_name, new_name = "SGLANG_TEST_OLD_ENV", "SGLANG_TEST_NEW_ENV"
        os.environ[old_name] = "abc"
        self.addCleanup(os.environ.pop, old_name, None)
        self.addCleanup(os.environ.pop, new_name, None)

        caught = self._apply(old_name, _DeprecatedEnv(replacement=new_name))
        self.assertIn(new_name, str(caught[0].message))
        self.assertEqual(os.environ[new_name], "abc")

    def test_renamed_env_applies_transform(self):
        old_name, new_name = "SGLANG_TEST_OLD_ENV", "SGLANG_TEST_NEW_ENV"
        os.environ[old_name] = "abc"
        self.addCleanup(os.environ.pop, old_name, None)
        self.addCleanup(os.environ.pop, new_name, None)

        self._apply(old_name, _DeprecatedEnv(replacement=new_name, transform=str.upper))
        self.assertEqual(os.environ[new_name], "ABC")


class TestFreezeEnvReads(unittest.TestCase):
    def test_field_writes_drop_the_memo(self):
        self.addCleanup(setattr, environ_module, "_frozen_reads", None)
        field = envs.SGLANG_TEST_RETRACT
        with envs.SGLANG_OPT_FREEZE_ENV_READS.override(True), field.override(False):
            freeze_env_reads()
            self.assertIs(field.get(), False)
            # Every EnvField write drops the memo (a raw os.environ write would not).
            with field.override(True):
                self.assertIs(field.get(), True)
            self.assertIs(field.get(), False)
            field.set(True)
            self.assertIs(field.get(), True)
            field.clear()
            self.assertIs(field.get(), field.default)


class TestUnifiedCacheRoot(unittest.TestCase):
    """SGLANG_CACHE_DIR is the one root every compiled-kernel cache hangs off.

    Upstream issue sgl-project/sglang#19612 asked for a single place an operator
    sets to relocate, warm or volume-mount every JIT and precompilation
    artifact. These assertions are what "single" means in practice: an unset
    per-cache variable derives from the root, moving the root moves all of them
    together, and an explicit per-cache value still wins.

    Base class note: the other classes in this file deliberately keep it free of
    torch so that it also guards environ's stdlib-only contract, and
    `CustomTestCase` imports torch. These are deterministic path assertions with
    nothing to retry, so they follow the file.
    """

    # Per-cache variables whose default tracks SGLANG_CACHE_DIR, with the
    # subdirectory each takes under it.
    CACHE_DIR_SUBDIRS = (
        ("SGLANG_JIT_CACHE_DIR", "jit"),
        ("SGLANG_DG_CACHE_DIR", "deep_gemm"),
        ("SGLANG_CUTE_AOT_CACHE_DIR", "cute_aot"),
        ("SGLANG_QWEN4_PLE_FILE_DIR", "ple"),
    )
    # A root no CI runner would already be using, so a stale ambient value
    # cannot make an assertion pass for the wrong reason.
    ROOT = "/mnt/nvme0/sglang-cache"

    def setUp(self):
        # Snapshot the whole environment: these tests unset variables, which
        # `override` cannot express, and a CI runner may well have set some.
        patcher = patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fields = [
            (getattr(envs, name), subdir) for name, subdir in self.CACHE_DIR_SUBDIRS
        ]
        for field, _ in self.fields:
            field.clear()
        envs.SGLANG_CACHE_DIR.clear()

    def test_defaults_resolve_under_the_default_root(self):
        root = os.path.expanduser(envs.SGLANG_CACHE_DIR.get())
        for field, subdir in self.fields:
            with self.subTest(env=field.name):
                self.assertEqual(field.get(), os.path.join(root, subdir))

    def test_moving_the_root_moves_every_cache_dir(self):
        with envs.SGLANG_CACHE_DIR.override(self.ROOT):
            for field, subdir in self.fields:
                with self.subTest(env=field.name):
                    self.assertEqual(field.get(), os.path.join(self.ROOT, subdir))

    def test_an_explicit_per_cache_dir_still_wins(self):
        elsewhere = "/mnt/scratch/kernel-cache"
        with envs.SGLANG_CACHE_DIR.override(self.ROOT):
            for field, _ in self.fields:
                with self.subTest(env=field.name), field.override(elsewhere):
                    self.assertEqual(field.get(), elsewhere)

    def test_third_party_cache_defaults_stay_under_the_root(self):
        with envs.SGLANG_CACHE_DIR.override(self.ROOT):
            defaults = third_party_cache_defaults()
        # The two the issue named explicitly; Inductor's default would otherwise
        # be a /tmp/torchinductor_<user> directory shared with other users.
        self.assertIn("TRITON_CACHE_DIR", defaults)
        self.assertIn("TORCHINDUCTOR_CACHE_DIR", defaults)
        for key, value in defaults.items():
            with self.subTest(env=key):
                self.assertEqual(os.path.commonpath([self.ROOT, value]), self.ROOT)

    def test_redirect_claims_an_unset_variable_but_keeps_an_explicit_one(self):
        explicit = "/mnt/scratch/triton-cache"
        with envs.SGLANG_CACHE_DIR.override(self.ROOT):
            os.environ["TRITON_CACHE_DIR"] = explicit
            os.environ.pop("TORCHINDUCTOR_CACHE_DIR", None)
            redirect_third_party_caches()

            # An operator's own value is never overwritten.
            self.assertEqual(os.environ["TRITON_CACHE_DIR"], explicit)
            # An unset one is claimed here, at `import sglang` time. That is
            # what keeps Inductor's CachingAutotuner from setting
            # TRITON_CACHE_DIR itself: it only does so while the variable reads
            # as unset, and it points it under TORCHINDUCTOR_CACHE_DIR.
            self.assertEqual(
                os.environ["TORCHINDUCTOR_CACHE_DIR"],
                os.path.join(self.ROOT, "inductor"),
            )


if __name__ == "__main__":
    unittest.main()
