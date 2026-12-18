"""Piggybacked load reporting: the producer side of issue #11186.

A scheduler already publishes a ``LoadSnapshot`` to shared memory for DP
dispatch and ``/v1/loads`` (the "watch" path). With
``SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT`` on, it also projects that same snapshot
to a compact ``LoadReport`` and attaches it to the generation output batches
already streaming back, so a consumer of the token stream sees load without
asking for it.

What these tests pin:

* the report round-trips over the real msgpack IPC path, on both the
  scheduler's ``BatchTokenIDOutput`` and the detokenizer's ``BatchStrOutput``;
* a batch encoded without the field decodes to the documented default
  (``None``), and one encoded with a field this tree does not know yet still
  decodes -- the append-only positional contract;
* the report is a projection of an already-published snapshot, so nothing is
  recomputed per token, and a throttled publish keeps the previous report
  rather than dropping it (the staleness bound);
* the watch path's payload is unchanged.

CPU-only: no scheduler, no sockets, no model.
"""

import unittest
from array import array

import msgspec
import msgspec.msgpack

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import (
    BatchStrOutput,
    BatchTokenIDOutput,
    LoadReport,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.load_snapshot import (
    LoadSnapshot,
    QueueMetrics,
    snapshot_decoder,
    snapshot_encoder,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    SchedulerOutputStreamer,
    _GenerationStreamAccumulator,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


_REPORT = LoadReport(
    dp_rank=2,
    timestamp=1700000000.5,
    num_running_reqs=17,
    num_waiting_reqs=4,
    num_used_tokens=20480,
    num_total_tokens=28672,
    num_waiting_uncached_tokens=6144,
    max_total_num_tokens=65536,
    max_running_requests=256,
)


def _batch_output(cls, **fields):
    """A cls with every required field empty, then fields."""
    empty = {f.name: [] for f in msgspec.structs.fields(cls) if f.required}
    if "output_ids_flat" in empty:
        empty["output_ids_flat"] = array("q", [7])
        empty["output_ids_offsets"] = [0, 1]
    if "rids" not in fields:
        empty["rids"] = ["rid-0"]
    return cls(**{**empty, **fields})


def _as_wire_array(obj) -> list:
    """The tagged msgpack array an IPC struct encodes to, as plain values.

    Decoding untyped keeps the extension-typed columns (``output_ids_flat``) as
    ``msgspec.msgpack.Ext``, which re-encodes byte for byte -- so a test can
    lengthen or shorten the array and hand it back to the real decoder.
    """
    return msgspec.msgpack.decode(msgpack_encode(obj))


def _snapshot() -> LoadSnapshot:
    return LoadSnapshot(
        dp_rank=2,
        timestamp=1700000000.5,
        num_running_reqs=17,
        num_waiting_reqs=4,
        num_waiting_uncached_tokens=6144,
        num_used_tokens=20480,
        num_total_tokens=28672,
        num_active_tokens=28672,
        max_total_num_tokens=65536,
        max_running_requests=256,
        token_usage=0.3125,
        gen_throughput=812.5,
        recent_cache_hit_rate=0.25,
        queues=QueueMetrics(
            waiting=4, grammar=0, paused=0, retracted=0, prealloc_ready=0
        ),
    )


def _streamer(**overrides) -> SchedulerOutputStreamer:
    """A streamer whose only live collaborator is the load report.

    Every field below is stored and never read by the methods under test;
    `__post_init__` reads only `rust_server` (absent -> no Rust egress) and
    `skip_tokenizer_init`.
    """
    kwargs = dict(
        send_to_detokenizer=None,
        tree_cache=None,
        server_args=None,
        is_generation=True,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        skip_tokenizer_init=False,
        enable_hicache_storage=lambda: False,
    )
    kwargs.update(overrides)
    return SchedulerOutputStreamer(**kwargs)


def _accumulator(**overrides) -> _GenerationStreamAccumulator:
    kwargs = dict(
        return_logprob=False,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=50,
        build_request_stats=lambda req: None,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version=None,
        output_sink=OutputSink.DETOKENIZER,
    )
    kwargs.update(overrides)
    return _GenerationStreamAccumulator(**kwargs)


class TestLoadReportWire(CustomTestCase):
    def test_the_field_is_last_on_both_output_structs(self):
        # Both structs are `array_like`, so they encode positionally and a
        # field may only be appended. A field inserted ahead of `load` shifts
        # every later position and silently breaks a decoder of the other
        # version -- which is what this assertion catches.
        self.assertEqual(BatchTokenIDOutput.__struct_fields__[-1], "load")
        self.assertEqual(BatchStrOutput.__struct_fields__[-1], "load")

    def test_report_round_trips_on_the_scheduler_batch(self):
        output = _batch_output(BatchTokenIDOutput, load=_REPORT)
        self.assertEqual(msgpack_decode(msgpack_encode(output)).load, _REPORT)

    def test_report_round_trips_on_the_detokenized_batch(self):
        output = _batch_output(BatchStrOutput, output_strs=["hello"], load=_REPORT)
        self.assertEqual(msgpack_decode(msgpack_encode(output)).load, _REPORT)

    def test_a_batch_encoded_without_the_field_decodes_to_none(self):
        # What a producer that predates the field sends: the same array, one
        # element shorter. It must still decode, with the documented default.
        output = _batch_output(BatchTokenIDOutput, load=_REPORT)
        older = _as_wire_array(output)[:-1]
        decoded = msgpack_decode(msgspec.msgpack.encode(older))
        self.assertIsNone(decoded.load)
        self.assertEqual(decoded.rids, ["rid-0"])
        self.assertEqual(list(decoded.output_ids_flat), [7])

    def test_a_field_this_tree_does_not_know_is_ignored(self):
        # The other direction of the same rolling upgrade: a producer that
        # appends the next field sends a longer array, which this decoder must
        # read up to the fields it knows and ignore the rest.
        output = _batch_output(BatchTokenIDOutput, load=_REPORT)
        newer = _as_wire_array(output) + ["a-field-from-the-future"]
        decoded = msgpack_decode(msgspec.msgpack.encode(newer))
        self.assertEqual(decoded.load, _REPORT)
        self.assertEqual(decoded.rids, ["rid-0"])

    def test_a_report_missing_its_tail_fills_defaults(self):
        # `LoadReport` evolves the same way: a producer that knows only the
        # leading fields sends a short array and the rest default.
        decoder = msgspec.msgpack.Decoder(LoadReport)
        partial = decoder.decode(msgspec.msgpack.encode([3, 1700000000.5, 9]))
        self.assertEqual(partial.dp_rank, 3)
        self.assertEqual(partial.num_running_reqs, 9)
        self.assertEqual(partial.num_waiting_reqs, 0)
        self.assertEqual(partial.max_total_num_tokens, 0)

    def test_an_idle_batch_carries_the_report_and_no_rows(self):
        # A fully idle DP rank streams a row-less heartbeat batch; that is the
        # only way its drained load reaches the frontend through this path.
        payload = _accumulator().to_payload(dp_rank=2, is_idle_batch=True, load=_REPORT)
        self.assertEqual(payload.rids, [])
        self.assertEqual(payload.load, _REPORT)

    def test_a_payload_carries_no_report_by_default(self):
        payload = _accumulator().to_payload(dp_rank=0, is_idle_batch=True)
        self.assertIsNone(payload.load)


class TestLoadSnapshotProjection(CustomTestCase):
    def test_to_report_projects_the_router_relevant_fields(self):
        self.assertEqual(_snapshot().to_report(), _REPORT)

    def test_to_report_does_not_touch_the_snapshot(self):
        snapshot = _snapshot()
        snapshot.to_report()
        self.assertEqual(snapshot, _snapshot())

    def test_the_watch_payload_is_unchanged(self):
        # The shared-memory watch path that /v1/loads and DP dispatch read is
        # untouched by the piggyback: the snapshot gained no field, so it
        # round-trips through its own encoder as before and reports no `load`.
        snapshot = _snapshot()
        self.assertEqual(
            snapshot_decoder.decode(snapshot_encoder.encode(snapshot)), snapshot
        )
        self.assertNotIn("load", snapshot.to_dict())
        self.assertNotIn("load", LoadSnapshot.__struct_fields__)


class TestPiggybackGating(CustomTestCase):
    def test_a_published_snapshot_is_ignored_by_default(self):
        streamer = _streamer()
        self.assertFalse(streamer.piggyback_load)
        streamer.update_load_report(_snapshot())
        self.assertIsNone(streamer.load_report)

    def test_an_enabled_streamer_takes_the_published_snapshot(self):
        with envs.SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT.override(True):
            streamer = _streamer()
        self.assertTrue(streamer.piggyback_load)
        streamer.update_load_report(_snapshot())
        self.assertEqual(streamer.load_report, _REPORT)

    def test_a_throttled_publish_keeps_the_previous_report(self):
        # `publish_load_snapshot` returns None when the interval has not
        # elapsed. Keeping the last report is what bounds how stale a batch's
        # load can be -- by the publish interval, not by the batch rate -- and
        # it is why nothing is computed per token.
        with envs.SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT.override(True):
            streamer = _streamer()
        streamer.update_load_report(_snapshot())
        streamer.update_load_report(None)
        self.assertEqual(streamer.load_report, _REPORT)

    def test_a_newer_snapshot_replaces_the_report(self):
        with envs.SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT.override(True):
            streamer = _streamer()
        streamer.update_load_report(_snapshot())
        newer = msgspec.structs.replace(
            _snapshot(), timestamp=1700000001.5, num_running_reqs=18
        )
        streamer.update_load_report(newer)
        self.assertEqual(streamer.load_report.timestamp, 1700000001.5)
        self.assertEqual(streamer.load_report.num_running_reqs, 18)


if __name__ == "__main__":
    unittest.main()
