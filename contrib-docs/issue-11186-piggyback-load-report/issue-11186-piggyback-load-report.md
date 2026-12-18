# Piggyback server load report (issue #11186)

## Summary

Issue #11186 asks for a third way to get a scheduler's load out of the engine:
besides the existing polling and watch paths, load information should **ride
along on the token messages the scheduler already streams back**, and the watch
mode must keep working so the HTTP worker always holds the latest load for
external queries. This branch builds the producer half. A scheduler that has
`SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT=1` set projects the `LoadSnapshot` it
already publishes for data-parallel balancing into a compact `LoadReport` and
attaches it to each generation output batch, as a new optional trailing field on
`BatchTokenIDOutput` and `BatchStrOutput`. Nothing is recomputed per token, no
existing load path changes, and with the flag off the field is `None` on every
message. The consumer half — the tokenizer manager storing the report and
sgl-router reading it — is specified here but **not implemented**.

| | |
| --- | --- |
| Issue | [sgl-project/sglang#11186](https://github.com/sgl-project/sglang/issues/11186) — "[Feature] Support piggyback server load report." |
| Upstream link | https://github.com/sgl-project/sglang/issues/11186 |
| Branch | `feat/issue-11186-piggyback-load-report` |
| Type | Feat |
| Affected modules | `srt/managers/io_struct.py`, `srt/managers/load_snapshot.py`, `srt/managers/scheduler.py`, `srt/managers/scheduler_components/output_streamer.py`, `srt/managers/detokenizer_manager.py`, `srt/managers/multi_tokenizer_mixin.py`, `srt/environ.py` |

## Background

### What "load" means for an inference server

An LLM inference server is not a stateless web server. A request occupies the
engine for as long as it generates, and while it does, it holds a slice of the
KV cache — the per-token attention state that is the engine's real scarce
resource. So "load" is not one number:

- **Running requests** — how many requests are currently decoding. Each one
  costs a row in every decode step.
- **Waiting requests** — how many are queued for prefill and have not started.
  A long queue means new work will wait behind it.
- **KV tokens in use** (`num_used_tokens`) and **capacity**
  (`max_total_num_tokens`) — how full the KV cache is. A server at 95% KV
  occupancy will start retracting or rejecting requests, no matter how few
  requests it is running.
- **Uncached prompt tokens awaiting prefill**
  (`num_waiting_uncached_tokens`) — the compute a queued request still owes,
  net of prefix-cache hits. Twenty queued one-token requests and one queued
  200k-token request are both "20 waiting" and "1 waiting", but their prefill
  cost differs by four orders of magnitude.

A router that balances on request count alone will happily send a 200k-token
prompt to the replica whose KV cache is already full. That is why SGLang reports
a struct, not a counter.

### Why a router needs it in real time

Two consumers want this data:

- **sgl-router**, the external request router, sits in front of several engine
  replicas and must pick one per request. Its fallback signal is a router-side
  in-flight counter, which cannot see queue depth, KV pressure, or a replica
  that is slow because of cache misses.
- **The data-parallel controller** (`DataParallelController`) sits *inside* one
  deployment and dispatches each request to one of N data-parallel ranks. With
  `--load-balance-method total_tokens` it needs per-rank load before every
  dispatch.

Both decide in the time it takes to accept a request — microseconds. A load
reading that is a second old sends a burst to the rank that was idle a second
ago, which is the imbalance the issue is about.

### The three load paths

Today SGLang has two, and this branch adds a third.

**Poll** — a client asks. `GET /v1/loads` reaches
`TokenizerManager.get_loads`, which reads the shared-memory snapshot file and
returns one `LoadSnapshot` per DP rank. Freshness is whatever the writer last
wrote; the HTTP request itself does not reach the scheduler.

**Watch** — the scheduler writes. Every scheduler owns a
`ShmLoadSnapshotWriter` (or a `ZmqLoadSnapshotWriter` for multi-node DP
attention) and calls `Scheduler.publish_load_snapshot` from its event loop.
That writes a full `LoadSnapshot` into the rank's slot of a `/dev/shm` mmap
file. Every reader — the tokenizer manager serving `/v1/loads`, the DP
controller's `refresh_load_budget` — reads the latest slot contents. This is
what the issue means by "always storing the latest load information in http
worker for external query", and it is the path that must not change. A separate
`SchedulerLoadPublisher` publishes a trimmed `LoadStat` on a dedicated ZMQ PUB
socket for a router that only knows the worker URL.

**Piggyback** (this branch) — the load rides the output socket the tokens
already use. The scheduler attaches its latest report to each generation batch
it streams, so anything downstream of the token stream sees load as often as it
sees tokens, with no socket, no port, and no request of its own.

### The scheduler's output path

The struct that carries generated tokens back is
`BatchTokenIDOutput` (`python/sglang/srt/managers/io_struct.py:1949` after this
change). The scheduler builds one per step in
`_GenerationStreamAccumulator.to_payload` and sends it to the detokenizer, which
decodes the token ids and forwards a `BatchStrOutput` to the tokenizer manager.

Both are `msgspec.Struct` subclasses declared
`tag=True, kw_only=True, array_like=True`, encoded with
`io_struct.msgpack_encode`. `array_like=True` means a message is a msgpack
**array**: `["BatchTokenIDOutput", <field 0>, <field 1>, ...]`. Field *position*
is the contract, not field name — which is why the new field has to go at the
end.

### What a host-visible field costs here

`to_payload` runs once per scheduler step, on the thread that launches the next
forward. On a decode step that is once per generated token per request, so
anything measured in "per batch" here is effectively "per token" for latency
purposes. That is the constraint behind the design below: the report must be a
value that already exists.

## Root cause / motivation

The issue states it directly:

> Current implementation uses a polling mechanism and a watch-based
> communicator to query load from the scheduler. However, this is flexible and
> elegant.
>
> - Implement a piggyback load reporting mechanism, in which load information is
>   carried through restreaming token messages.
> - Also keep the watching mode, always storing the latest load information in
>   http worker for external query.

The gap with poll and watch alone:

1. **A reader must know where to look.** Both paths terminate in a shared-memory
   file, or a dedicated PUB socket that has to be advertised, bound, and
   subscribed to. A consumer that already receives the token stream — the
   tokenizer manager, a multi-tokenizer worker, an embedded frontend — has to
   open a second channel to learn the load of the very scheduler it is reading
   tokens from.
2. **Freshness costs a poll.** The DP controller throttles
   `refresh_load_budget` to one shared-memory read per 20 ms precisely because
   reading more often is wasted work (`data_parallel_controller.py:399`).
   Between reads it guesses, with a speculative `+1` per dispatch. A reading
   that arrives with the tokens needs no poll at all.
3. **The engine already pays for the value.** `publish_load_snapshot` walks the
   queues and builds a full snapshot on a schedule. Two sinks already reuse that
   one snapshot rather than walking again. A third sink that reuses it is free.

Note on history: PR #11469 ("DP: support piggyback server load report") landed
an earlier version of this and **removed the watch thread**, which the issue
explicitly asked to keep. The load reporting subsystem has since been rebuilt
around `LoadSnapshot` + `SchedulerLoadInquirer` + `SchedulerLoadPublisher`, and
the piggyback field is gone from the tree: `BatchTokenIDOutput` has no `load`
field on `main`, and nothing matching `piggyback.*load` exists under
`python/sglang/srt/managers/`. This branch reintroduces it additively, on top of
the current subsystem, with the watch path untouched.

## Code walkthrough — before

### `python/sglang/srt/managers/scheduler.py:1014` (on `main`)

```python
    def publish_load_snapshot(self, force: bool = False):
        """Returns the LoadSnapshot it published, or None when disabled,
        throttled, or failed — so co-located sinks (the router-facing load
        publisher) can reuse it instead of walking the queues again."""
        writer = self.load_snapshot_writer
        if writer is None:
            return None
        if not force:
            writer.publish_counter += 1
            if writer.publish_counter < writer.publish_interval:
                return None
        writer.publish_counter = 0
        try:
            load = self.load_inquirer.get_loads()
            writer.write(load)
            return load
        except Exception as e:
            logger.warning("load snapshot publish failed: %s", e)
            return None
```

This is the watch path's single producer. Two things matter for the design:

- `self.load_inquirer.get_loads()` is the expensive call. It sums `req.seqlen`
  over every waiting queue and, in prefill mode, over the bootstrap queue too
  (`scheduler_components/load_inquirer.py:91` and `:139`) — O(queue) per call.
  Both existing sinks go out of their way to avoid calling it twice; a comment
  at `scheduler.py:517` exists only to bound its cost on the stalled no-batch
  path.
- It **returns** the snapshot instead of keeping it, so co-located sinks can
  reuse it. That return value is the hook this branch uses.

### `python/sglang/srt/managers/scheduler.py:6695` (unchanged by this branch)

```python
        force_publish = batch.forward_mode.is_extend() or batch.forward_mode.is_idle()
        snapshot = self.publish_load_snapshot(force=force_publish)
        # Router-facing gauge on the dedicated PUB socket, reusing the
        # snapshot above rather than walking the queues again.
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads,
            force=force_publish,
            snapshot=snapshot,
        )
```

The publish runs at the top of `process_batch_result`, **before** the batch
result processors call `stream_output`. So on any step that publishes, the
snapshot is already in hand by the time the step's output payload is built.

### `python/sglang/srt/managers/io_struct.py:1949` (on `main`)

```python
class BatchTokenIDOutput(BaseBatchReq, kw_only=True):
    # http_worker_ipcs: by row, the route the row carries, else None to use its
    # stored DetokenizeHeader's. Every row carries one under OutputSink.TOKENIZER,
    # finished rows under DETOKENIZER, none under RUST; the field is None when no
    # row carries one, except on an idle TOKENIZER batch, which sends [].

    # The finish reason
    finished_reasons: List[Optional[FinishReasonDict]]
```

Every field is a **per-row parallel array**: `finished_reasons[i]`,
`completion_tokens[i]`, and so on describe request `i`. There is no batch-level
field on the struct. That shape is load-bearing for the multi-tokenizer router
(see below), and a scheduler-level gauge does not fit it.

### `python/sglang/srt/managers/multi_tokenizer_mixin.py:273` (on `main`)

```python
    split_fields = {
        field.name: _extract_field_by_index(
            output,
            field.name,
            i,
            check_length=field.name not in _UNCHECKED_LENGTH_FIELDS,
        )
        for field in _cached_output_fields(type(output))
        if field.name not in _NOT_SPLIT_FIELDS
    }
```

With `--tokenizer-worker-num > 1`, one output batch is split per destination
worker. This comprehension walks **every** struct field and indexes into it.
A new field that is not a per-row list would be sliced as one — `len(report)`
raises `TypeError` — unless it is named in `_NOT_SPLIT_FIELDS`. This is the trap
a batch-level field has to step around.

### `python/sglang/srt/managers/load_snapshot.py:221` (on `main`)

```python
class LoadSnapshot(msgspec.Struct, omit_defaults=True):
    """Per-DP-rank load metrics: the SHM/zmq wire format and the /v1/loads source."""

    timestamp: float = 0.0
    dp_rank: int = 0
    num_running_reqs: int = 0
```

`LoadSnapshot` has about forty fields plus five nested sub-structs, is
map-encoded (field names on the wire), and is sized for a 16 KB shared-memory
slot. It is the right payload for a file written every fifteen decode steps and
the wrong one for a message sent every step.

## Code walkthrough — after

### `python/sglang/srt/managers/io_struct.py:1949` — the carrier

```python
class LoadReport(
    msgspec.Struct,
    array_like=True,  # type: ignore[call-arg]
    frozen=True,  # type: ignore[call-arg]
    gc=False,  # type: ignore[call-arg]
):
    """One scheduler's load, piggybacked on its generation output batches.
    ...
    """

    # The reporting scheduler's DP rank, and ``time.time()`` when it read its
    # queues: a consumer ages a report by it and drops one it has already seen.
    dp_rank: int = 0
    timestamp: float = 0.0
    num_running_reqs: int = 0
    # Requests queued for prefill, in every queue the deployment mode has.
    num_waiting_reqs: int = 0
    num_used_tokens: int = 0  # KV tokens in use
    num_total_tokens: int = 0  # KV tokens in use plus queued requests' tokens
    num_waiting_uncached_tokens: int = 0  # Uncached prompt tokens awaiting prefill
    max_total_num_tokens: int = 0  # KV capacity; 0 when unknown
    max_running_requests: int = 0  # Scheduler running-request limit
```

Decisions, in order of how much they matter:

- **A new compact struct, not `LoadSnapshot`.** Nine scalars encode to roughly
  twenty msgpack bytes; the snapshot would be hundreds, map-encoded, on a
  message sent every step. The field set is not arbitrary: `dp_rank`,
  `timestamp`, `num_running_reqs`, `num_waiting_reqs` and `num_total_tokens` are
  exactly what `DPBudget.update_budget` consumes today
  (`data_parallel_controller.py:136`), and the remaining four are the
  `LoadStat` prefix that a load-aware router already decodes
  (`scheduler_components/load_publisher.py:71`). A consumer of either existing
  path can therefore be fed from this one without new fields.
- **`msgspec.Struct`, not a dataclass.** Required for new data containers by the
  contribution guide, and the only option that round-trips over the msgpack IPC
  without a `PickleWrapper` hop.
- **`array_like=True`.** Matches the containing structs, so the nested value is
  a positional array rather than a map of field names. The cost is that fields
  may only be appended; the benefit is that nine ints cost nine msgpack scalars
  and nothing else.
- **`frozen=True`.** The same report object is handed to every sub-batch when
  the multi-tokenizer router splits a batch. Freezing makes that sharing
  provably safe instead of conventionally safe.
- **`gc=False`.** Every field is a scalar, so the struct can never be part of a
  reference cycle and does not need to be GC-tracked. `LoadStat` does the same,
  for the same reason: these are allocated on the hot path.
- **Every field has a default.** A report encoded by a producer that knew fewer
  fields still decodes.
- **It is not a `BaseReq`/`BaseBatchReq` subclass**, and its name does not end
  in `Req`/`Input`/`Output`, so `io_struct._check_all_req_types()` correctly
  leaves it alone: it is never sent as a top-level IPC message, only nested.

### `python/sglang/srt/managers/io_struct.py:2092` and `:2183` — the field

```python
    # The sending scheduler's load (``SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT``),
    # None when the feature is off or no snapshot has been published yet. Keep
    # it last: the field is appended positionally (see LoadReport).
    load: Optional[LoadReport] = None
```

Appended as the **last** field of `BatchTokenIDOutput`, and the same on
`BatchStrOutput` at `:2183`. Because both structs are `array_like`, the position
is the contract:

- a decoder that predates the field reads a one-element-longer array and
  ignores the trailing element;
- a decoder that postdates a producer reads a one-element-shorter array and
  fills the `None` default.

This is msgspec's documented schema-evolution rule for array-like structs, and
`test_the_field_is_last_on_both_output_structs` pins the "last" half of it so a
later field cannot be inserted ahead of `load` and silently shift every position
after it.

### `python/sglang/srt/managers/load_snapshot.py:325` — the projection

```python
    def to_report(self) -> LoadReport:
        """The compact projection piggybacked on generation output batches.

        A pure projection: the scheduler calls it on the snapshot it just
        published, so the piggyback sink costs no second walk of the queues.
        Only fields a request router balances on, so the hot per-batch message
        grows by a short array of scalars rather than the whole snapshot.
        """
        return LoadReport(
            dp_rank=self.dp_rank,
            timestamp=self.timestamp,
            ...
        )
```

The projection lives next to the snapshot's own field declarations, as a sibling
of `to_dict()`, so a field added to the snapshot is one scroll away from the
code that decides whether the piggyback carries it. It is nine attribute reads
and one allocation — no queue walk, no system call.

### `python/sglang/srt/managers/scheduler.py:1028` — where the value comes from

```python
        try:
            load = self.load_inquirer.get_loads()
            writer.write(load)
            self.output_streamer.update_load_report(load)
            return load
```

One line, inside the existing publisher. This is the whole answer to "where does
the value come from and how stale can it be":

- **Source.** The piggybacked report is always a projection of the snapshot the
  watch path just wrote. It is never computed for the piggyback. The
  O(queue) `get_loads()` call count is byte-for-byte unchanged by this branch.
- **Placement.** Inside `publish_load_snapshot` rather than at its three call
  sites, because the piggyback has no throttle of its own: it carries whatever
  was published last, so it belongs where the publish happens. The two existing
  sinks keep consuming the return value as before.
- **Why it is a delegate.** `Scheduler` is governed by the `large-class-style`
  skill: this statement constructs nothing and computes nothing, it threads one
  collaborator's result into another collaborator's method, which is the
  "coordinate" form that skill allows.

### `python/sglang/srt/managers/scheduler_components/output_streamer.py:109` — the state

```python
    output_sink: OutputSink = field(init=False)
    # The load piggybacked on every generation batch streamed from here, and
    # whether anything refreshes it. None keeps the field off the payload: the
    # feature is off, or no snapshot has been published yet.
    load_report: Optional[LoadReport] = None
    piggyback_load: bool = field(init=False)

    def __post_init__(self, skip_tokenizer_init: bool) -> None:
        self.piggyback_load = envs.SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT.get()
```

The flag is read once per process, in `__post_init__`, and cached on the
instance — not at module scope, which would add a module-level runtime global of
the kind `sglang-runtime-context` asks you to avoid, and not per batch.

### `python/sglang/srt/managers/scheduler_components/output_streamer.py:241` — the gate

```python
    def update_load_report(self, snapshot: Optional[LoadSnapshot]) -> None:
        """Refresh the load piggybacked on the batches streamed from here.
        ...
        """
        if not self.piggyback_load or snapshot is None:
            return
        self.load_report = snapshot.to_report()
```

The disabled case is the first branch and returns immediately, so a default
server pays one boolean test per publish — not per batch, and not per token.
`snapshot is None` (a throttled or failed publish) keeps the previous report
instead of clearing it: clearing would make the field flicker on and off
fifteen times more often than it carries data, and a consumer would have to
treat "absent" as both "disabled" and "throttled".

### `python/sglang/srt/managers/scheduler_components/output_streamer.py:358` and `:1021` — the attach

```python
        payload = acc.to_payload(
            dp_rank=get_parallel().dp_rank,
            is_idle_batch=is_idle_batch,
            load=self.load_report,
        )
```

```python
            dp_ranks=dp_ranks,
            # Batch-level, not per row: the scheduler's load when it streamed
            # this batch. None on the common path, which keeps the wire
            # payload unchanged.
            load=load,
        )
```

Passed as a keyword rather than assigned onto the payload afterwards, so the
struct is still constructed once, fully, in one place.

Note which batches this covers. `to_payload` returns a payload when the batch
has rows **or** when `is_idle_batch` is set. A fully idle attention-DP rank
streams a row-less heartbeat batch (`batch_result_processor.py:1317`), so a
drained rank's zero load still reaches the frontend through this path — which is
the case a router most needs and the one an in-flight counter gets wrong.

### `python/sglang/srt/managers/detokenizer_manager.py:472` — the hop

```python
            dp_ranks=recv_obj.dp_ranks,
            # Batch-level, so it rides through unchanged; an idle batch has no
            # row to decode and carries only this (see io_struct.LoadReport).
            load=recv_obj.load,
        )
```

The detokenizer rebuilds the batch as a `BatchStrOutput`; the report is copied
across unchanged. It is already handling row-less idle batches
(`output_strs = ... if len(recv_obj.rids) > 0 else []`), so a heartbeat batch
carrying only a report needs nothing new.

### `python/sglang/srt/managers/multi_tokenizer_mixin.py:268`, `:297`, `:327` — the split

```python
        "pooled_hidden_states",
        # Batch-level: one report describes the scheduler, not a row, so every
        # group gets the same one (see io_struct.LoadReport).
        "load",
```

```python
        split_fields.update(_extract_output_ids_by_indices(output, [i]))
        split_fields["load"] = output.load
```

```python
        load=output.load,
```

`_NOT_SPLIT_FIELDS` keeps the generic per-row slicer away from the field, and
each of the two split constructors then copies it whole. Without the first part
the splitter would call `len()` on a `LoadReport`; without the second, the
report would be dropped for every deployment running more than one tokenizer
worker. `test_split_copies_the_piggybacked_load_to_every_group` covers both.

### `python/sglang/srt/environ.py:793` — the switch

```python
    SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT = EnvBool(False)
```

An env var rather than a CLI flag, per `env-var-conventions` rule 6: the knob is
an expert toggle for a mechanism whose consumers are not in the tree yet, not
something a deployment is expected to flip. If and when sgl-router reads the
report, the right move is a `--enable-piggyback-load-report` flag plus a
`_DEPRECATED_ENVS` entry pointing at it, which is the migration that rule
describes. **This default is an assumption, not a maintainer instruction**: the
issue does not say, and the one merged attempt (#11469) had no flag at all.
`False` is the conservative choice because it leaves every byte on the wire
exactly as it is today.

## Flowcharts

### Diagram 1 — the three load paths, side by side

```mermaid
flowchart LR
    subgraph SCHED["Scheduler process (one per DP rank)"]
        LI["SchedulerLoadInquirer.get_loads()<br/>O(queue): walks every waiting queue"]
        PLS["Scheduler.publish_load_snapshot()<br/>throttled: every N decode steps,<br/>forced on extend / idle"]
        OS["SchedulerOutputStreamer<br/>load_report (latest projection)"]
        LI -->|LoadSnapshot| PLS
        PLS -->|"to_report()"| OS
    end

    SHM[("/dev/shm snapshot file<br/>one 16 KB slot per DP rank")]
    PUB["SchedulerLoadPublisher<br/>ZMQ PUB, LoadStat<br/>(--load-publish-endpoint)"]
    DETOK["DetokenizerManager<br/>BatchTokenIDOutput -> BatchStrOutput"]
    TM["TokenizerManager<br/>(HTTP worker)"]
    LOADS["GET /v1/loads"]
    DPC["DataParallelController<br/>refresh_load_budget()"]
    ROUTER["sgl-router"]

    PLS -->|"WATCH: writer.write(load)"| SHM
    SHM -->|"POLL: reader.read_all()"| TM
    SHM -->|"POLL: reader.read_all()"| DPC
    TM --> LOADS
    LOADS -->|"POLL: HTTP GET"| ROUTER
    LI -->|"WATCH: publish_load_stat"| PUB
    PUB -->|"ZMQ SUB"| ROUTER
    OS -->|"PIGGYBACK: batch.load<br/>on the token stream"| DETOK
    DETOK -->|"PIGGYBACK: batch.load"| TM
    TM -.->|"not implemented:<br/>see 'Consumer side'"| ROUTER

    classDef new fill:#e8f4ff,stroke:#2b6cb0,stroke-width:2px
    classDef todo fill:#fff4e5,stroke:#b7791f,stroke-dasharray: 4 3
    class OS new
    class LOADS,ROUTER todo
```

**Reading it.** All three paths start from the same expensive call,
`get_loads()`, at the top left. The **watch** path is the scheduler pushing: it
writes a full `LoadSnapshot` into its shared-memory slot and, when
`--load-publish-endpoint` is set, a trimmed `LoadStat` onto a dedicated PUB
socket. The **poll** path is a reader pulling from that slot — the tokenizer
manager on an HTTP `GET /v1/loads`, or the DP controller before a dispatch. The
**piggyback** path (blue) is new: the same snapshot is projected to a
`LoadReport` and handed to the output streamer, which attaches it to the token
batches already flowing to the detokenizer and on to the tokenizer manager. Note
that nothing on the piggyback branch calls `get_loads()` — it feeds entirely off
the watch path's snapshot. The dashed arrow is the specified-but-unbuilt
consumer.

### Diagram 2 — one message's lifecycle: where the load is attached and read

```mermaid
sequenceDiagram
    participant LQ as waiting queues / KV pool
    participant SC as Scheduler.process_batch_result
    participant PS as publish_load_snapshot
    participant ST as SchedulerOutputStreamer
    participant AC as _GenerationStreamAccumulator
    participant DT as DetokenizerManager
    participant TM as TokenizerManager

    Note over SC: step k: forward done, result in hand
    SC->>PS: publish_load_snapshot(force=is_extend or is_idle)
    alt publish due (forced, or Nth decode step)
        PS->>LQ: get_loads()  — O(queue), the only walk
        LQ-->>PS: LoadSnapshot
        PS->>PS: writer.write(snapshot)  — WATCH path, unchanged
        PS->>ST: update_load_report(snapshot)
        ST->>ST: load_report = snapshot.to_report()
    else throttled, disabled, or failed
        PS-->>SC: None
        Note over ST: load_report keeps step k-j's value<br/>(j < publish interval)
    end
    SC->>ST: stream_output(reqs)
    ST->>AC: to_payload(dp_rank, is_idle_batch, load=load_report)
    AC-->>ST: BatchTokenIDOutput(..., load=<report or None>)
    ST->>DT: msgpack over zmq
    DT->>DT: decode token ids; copy load across
    DT->>TM: BatchStrOutput(..., load=<same report>)
    Note over TM: SPECIFIED, NOT BUILT:<br/>store per dp_rank, serve to the router
```

**Reading it.** Follow one scheduler step. The publish happens first, at the top
of `process_batch_result`, and it is the *only* place the queues are walked. If
the publish is due, the snapshot goes to the watch path's writer and, in the same
`try`, to the output streamer as a projected report. If it is not due, the
streamer keeps the report from whichever earlier step published, so the field
is never absent just because this step was throttled. Only then does
`stream_output` build the payload, with the report attached as a keyword. From
there the report is pure pass-through: the detokenizer copies it onto the
`BatchStrOutput`, and the tokenizer manager receives it. The last step —
storing and serving it — is the consumer half, which this branch does not build.

### Staleness bound

The report attached to a batch is the newest snapshot the scheduler published.
Publishes happen at:

| Trigger | Frequency | Code |
| --- | --- | --- |
| Extend (prefill) step | every such step, forced | `scheduler.py:6695` |
| Idle attention-DP batch | every such step, forced | `scheduler.py:6695` |
| Decode step | every `--load-snapshot-publish-interval` steps (default **15**) | `scheduler.py:6695` |
| No-batch stall (queues parked) | at most once per `LOAD_STALL_REFRESH_S` = 0.05 s | `scheduler.py:6932` |
| Fully idle | every idle loop iteration, forced | `scheduler.py:6972` |

So on a steady decode stream the bound is **at most 14 decode steps**, i.e.
`14 × inter-token-latency`, and it resets to 0 on the publishing step and on
every prefill. Two further caveats, both sub-step:

- The snapshot is taken *before* the step's results are processed, so the report
  does not include requests that this very step finished. That is one step of
  additional age, not more.
- A `get_loads()` that raises leaves the previous report in place and logs; the
  age is then unbounded until the next successful publish. The same is already
  true of the watch path's shared-memory slot, so a consumer must age a report
  by its `timestamp` regardless. That is what `timestamp` is for.

Do not quote a millisecond figure from this document: inter-token latency is
model- and hardware-dependent and nothing here was measured on a GPU.
`TODO: measure the end-to-end report age on an H100 before quoting a number.`

## Behavioural contract

### What callers may rely on

- With `SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT` unset or false, `load` is `None` on
  every `BatchTokenIDOutput` and `BatchStrOutput`. The only observable change is
  one extra `nil` element in the msgpack array, which costs one byte and is
  unavoidable for an `array_like` struct.
- With it on, `load` is either `None` (no snapshot published yet on this rank)
  or a `LoadReport` whose fields are a projection of a `LoadSnapshot` that was
  written to the watch path at the same instant. The two never disagree.
- `load` is **batch-level**. It describes the scheduler, not row `i`. It carries
  no per-request information and must not be indexed.
- `LoadReport.timestamp` is `time.time()` from the publishing scheduler, i.e.
  the same clock and the same value as `LoadSnapshot.timestamp` for that
  publish. A consumer may compare reports from one rank by it and must use it
  to age a reading.
- `LoadReport.dp_rank` identifies the reporting scheduler. In an attention-DP
  deployment one batch comes from one rank, so one report describes one rank.
- Fields may be **appended** to `LoadReport`, and `load` stays the last field of
  both batch structs. A consumer must decode positionally and ignore trailing
  elements it does not know.

### What callers may not rely on

- **Not every batch carries a fresh report.** A report may repeat across many
  batches (throttled publishes) and may be `None` on the first batches after
  startup. Treat it as a gauge, not an event stream.
- **Not a delivery guarantee.** A row-less idle heartbeat batch is produced only
  by an attention-DP rank joining a collective, or by the idle path; a
  single-rank server that is completely idle sends no generation batch at all
  and so reports nothing through this path until traffic resumes. The watch path
  is what covers that case, which is one reason the issue insists on keeping it.
- **The Rust frontend does not forward it.** With `SGLANG_RUST_SERVER=1` the
  payload goes through `RustServer.push_generation`, which builds its own
  positional header from named fields and does not carry `load`. The field is
  set on the payload but inert there.

### Intentionally left unchanged

- `Scheduler.publish_load_snapshot`'s throttle, its callers, and its return
  value.
- `ShmLoadSnapshotWriter` / `ShmLoadSnapshotReader` / `ZmqLoadSnapshotWriter`
  and the `LoadSnapshot` wire format. The snapshot gained **no** field;
  `to_report` is a method.
- `TokenizerManager.get_loads` and `GET /v1/loads`.
- `DataParallelController.refresh_load_budget` and `DPBudget`.
- `SchedulerLoadPublisher` and the `LoadStat` PUB-socket contract, so no
  coordinated sgl-router release is needed.
- The whole of `sgl-router` and `rust/`. Not one byte.

### Consumer side — specified, not implemented

Scope was deliberately limited to the producer. For the record, the consumer
this design is built for:

1. **Store it in the HTTP worker.** In
   `TokenizerManager._handle_batch_output` (`tokenizer_manager.py:3974`), before
   the per-row loop, keep the newest report per rank:

   ```python
   if (report := recv_obj.load) is not None:
       self.piggyback_loads.offer(report)   # newest-by-timestamp per dp_rank
   ```

   `_handle_batch_output` already tolerates `recv_obj.rids == []`, so a
   heartbeat batch needs no other change. `offer` must compare `timestamp` and
   keep the newer one: with several tokenizer workers, batches for one rank
   arrive at several processes and out of order.

2. **Serve it.** `GET /v1/loads` should keep returning the shared-memory
   snapshot as its base — that is the watch guarantee the issue asks for — and
   should *not* silently splice piggybacked fields into it, which would produce
   a snapshot whose fields come from two different instants. Expose the
   piggybacked reading as its own key (for example
   `"piggyback": {"<dp_rank>": {...}}`) or behind an `include=piggyback`
   section, so a router can see both and choose.

3. **The DP controller.** `DPBudget.update_budget` already skips a snapshot
   whose `timestamp` it has seen, and `LoadReport` carries the same five fields
   it reads. Feeding it piggybacked reports is therefore a matter of routing
   them from the tokenizer manager to the controller — which needs a channel
   that does not exist today, since the token stream does not pass through the
   controller. That is the one piece of this issue that piggybacking does not
   naturally solve, and it should be designed before it is built.

4. **sgl-router.** No Rust change is proposed. The router's existing load
   signals are `GET /v1/loads` and the `LoadStat` PUB socket; a piggybacked
   report reaches it only once step 2 exposes it over HTTP. Building the Rust
   side was explicitly out of scope — there is no Rust toolchain in the
   environment this branch was written in, so it could not even be
   compile-checked.

## Testing and verification

### What was run

```bash
/workshop/tools/run-precommit.sh /workshop/work/11186 <each changed file>
```

All hooks passed, including `check python ast`, `isort`, `ruff`, `ruff format`,
`codespell`, `validate registered test CI registries`,
`reject new constructor bypasses (X.__new__) in tests`, and
`reject importing a name through a module that only re-imports it`.

```bash
/usr/bin/python3.13 -m compileall -q <each changed .py>
```

Clean.

### What was not run, and why

**The test suite was not executed.** The sandbox has no GPU, `sglang` is not
installed and cannot be (2 CPUs, ~7 GB RAM), and `msgspec` is not importable by
any interpreter present, so not even the pure-msgspec assertions could be
exercised locally. Everything below was written against the code and msgspec's
documented behaviour and has **never been run**.

A reviewer with a working environment should run:

```bash
python3 -m pytest test/registered/unit/managers/test_piggyback_load_report.py -v
python3 -m pytest test/registered/unit/managers/test_multi_tokenizer_mixin.py -v
python3 -m pytest test/registered/unit/managers/test_msgpack_ipc_roundtrip.py -v
python3 -m pytest test/registered/unit/managers/test_load_snapshot_backends.py -v
python3 -m pytest test/registered/unit/managers/test_loadstat_wire.py -v
```

and, for the end-to-end behaviour no unit test can reach:

```bash
# Baseline: the field must be absent and /v1/loads unchanged.
python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000
curl -s localhost:30000/v1/loads | jq .

# Enabled: same /v1/loads output, and the scheduler attaches a report.
SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT=1 \
  python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000
python3 -m sglang.bench_serving --backend sglang --port 30000 \
  --dataset-name random --num-prompts 200
curl -s localhost:30000/v1/loads | jq .

# The case the unit tests cannot build: several DP ranks and several
# tokenizer workers, where the batch splitter has to copy the report.
SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT=1 \
  python3 -m sglang.launch_server --model-path Qwen/Qwen3-8B --port 30000 \
  --dp-size 2 --enable-dp-attention --tokenizer-worker-num 2 \
  --load-balance-method total_tokens
```

`TODO: measure the per-step overhead with and without the flag on an H100
before claiming the cost is negligible.`

### What the added tests assert

`test/registered/unit/managers/test_piggyback_load_report.py`:

| Test | Invariant |
| --- | --- |
| `test_the_field_is_last_on_both_output_structs` | `load` is the final positional field of both structs, so appending stays safe |
| `test_report_round_trips_on_the_scheduler_batch` | a report survives `msgpack_encode`/`msgpack_decode` on `BatchTokenIDOutput` |
| `test_report_round_trips_on_the_detokenized_batch` | the same on `BatchStrOutput` |
| `test_a_batch_encoded_without_the_field_decodes_to_none` | a shorter array (older producer) decodes, `load is None`, other fields intact |
| `test_a_field_this_tree_does_not_know_is_ignored` | a longer array (newer producer) decodes and the extra element is ignored |
| `test_a_report_missing_its_tail_fills_defaults` | a short `LoadReport` array fills the documented defaults |
| `test_an_idle_batch_carries_the_report_and_no_rows` | a row-less heartbeat batch still carries the report |
| `test_a_payload_carries_no_report_by_default` | `to_payload` without `load` produces `None` |
| `test_to_report_projects_the_router_relevant_fields` | the projection maps the snapshot's fields correctly |
| `test_to_report_does_not_touch_the_snapshot` | the projection is pure |
| `test_the_watch_payload_is_unchanged` | the snapshot round-trips as before and gained no field |
| `test_a_published_snapshot_is_ignored_by_default` | flag off: no report is ever attached |
| `test_an_enabled_streamer_takes_the_published_snapshot` | flag on: the published snapshot becomes the report |
| `test_a_throttled_publish_keeps_the_previous_report` | the staleness bound: `None` keeps the previous value |
| `test_a_newer_snapshot_replaces_the_report` | a later publish supersedes it |

`test/registered/unit/managers/test_multi_tokenizer_mixin.py` gains
`test_split_copies_the_piggybacked_load_to_every_group`: the per-worker batch
split copies the report whole to every group, for both struct types, instead of
slicing it per row.

None of these constructs a `Scheduler`, launches a server, or uses `__new__`.
The streamer tests build a real `SchedulerOutputStreamer` with inert
collaborators.

## Risk, blast radius and rollback

**Hardware and backends.** None. There is no device code here — the change is
CPU-side IPC plumbing and is identical on NVIDIA, AMD, Intel and NPU targets.

**Blast radius with the flag off (the default).** Three structural changes are
unconditional:

1. `BatchTokenIDOutput` and `BatchStrOutput` each gain one trailing `None`
   field, so every output message grows by one msgpack byte.
2. `publish_load_snapshot` makes one extra method call per publish, which
   returns on its first branch.
3. `SchedulerOutputStreamer` gains two instance attributes.

The `multi_tokenizer_mixin` and `detokenizer_manager` edits are pure
pass-through of a `None`.

**Risks worth a reviewer's attention.**

- *Positional wire evolution.* The design rests on msgspec ignoring trailing
  elements of an `array_like` struct and defaulting missing ones. This is
  msgspec's documented schema-evolution contract and the same property
  `LoadStat` already relies on, but it is **asserted by tests that have not been
  run**. If `test_a_field_this_tree_does_not_know_is_ignored` fails, the
  backward-compatibility claim is wrong and the field placement needs
  rethinking, not the test.
- *Rolling upgrade.* Within one deployment this boundary is not actually
  cross-version: the scheduler, detokenizer and tokenizer manager are all
  started by one `launch_server` from one wheel, so they always agree. The
  genuinely cross-version boundary — the `LoadStat` PUB socket that sgl-router
  subscribes to — is untouched, which is why no coordinated router release is
  needed. Were the output socket ever to span versions, the append-only rule
  above is what makes it survive: an older reader ignores the element, a newer
  reader defaults it.
- *A field inserted before `load`.* A future change that adds a field to the
  middle of either struct breaks positional decoding for anyone who had the
  earlier layout. `test_the_field_is_last_on_both_output_structs` is the guard.
- *The report could be read as per-row.* It is a batch-level field on structs
  whose every other field is a per-row array. `_NOT_SPLIT_FIELDS` and the two
  explicit copies in `multi_tokenizer_mixin` are what keep the generic slicer
  away from it; a new generic field walker would have to do the same.

**Rollback.** Two levels:

1. Operationally, unset `SGLANG_ENABLE_PIGGYBACK_LOAD_REPORT`. The field goes
   back to `None` on every message, with no restart coordination needed beyond
   the engine's own.
2. In code, revert the branch. Nothing depends on `LoadReport`: no existing
   caller reads `load`, and `to_report` has one call site.

## References

- Upstream issue: [sgl-project/sglang#11186](https://github.com/sgl-project/sglang/issues/11186)
- Earlier merged attempt, since superseded:
  [sgl-project/sglang#11469](https://github.com/sgl-project/sglang/pull/11469)
  ("DP: support piggyback server load report", merged 2025-12-25) — it removed
  the watch thread, which #11186 asked to keep, and its `load` field is no
  longer in the tree.
- Referenced in the `LoadStat` docstring and `test_loadstat_wire.py`:
  the sgl-router engine load subscriber, #38108, and the wire prefix from
  #34608.
- Files changed:
  - `python/sglang/srt/managers/io_struct.py`
  - `python/sglang/srt/managers/load_snapshot.py`
  - `python/sglang/srt/managers/scheduler.py`
  - `python/sglang/srt/managers/scheduler_components/output_streamer.py`
  - `python/sglang/srt/managers/detokenizer_manager.py`
  - `python/sglang/srt/managers/multi_tokenizer_mixin.py`
  - `python/sglang/srt/environ.py`
  - `docs/docs/references/environment_variables.mdx`
  - `test/registered/unit/managers/test_piggyback_load_report.py` (new)
  - `test/registered/unit/managers/test_multi_tokenizer_mixin.py`
- Files read but not changed:
  - `python/sglang/srt/managers/scheduler_components/load_inquirer.py`
  - `python/sglang/srt/managers/scheduler_components/load_publisher.py`
  - `python/sglang/srt/managers/data_parallel_controller.py`
  - `python/sglang/srt/managers/tokenizer_control_mixin.py`
  - `python/sglang/srt/entrypoints/v1_loads.py`
- Repo skills used:
  - `.agents/skills/large-class-style/SKILL.md` — the `Scheduler` change is a
    single delegate inside an existing method; no new `__init__` logic, and the
    new state lives on the `SchedulerOutputStreamer` collaborator.
  - `.agents/skills/env-var-conventions/SKILL.md` — `EnvBool(False)` descriptor
    in `Envs` under an existing section comment, `ENABLE_` verb, read through
    `.get()`, overridden in tests with `.override(...)`.
  - `.agents/skills/sglang-runtime-context/SKILL.md` — no new module-level
    runtime global; the flag is read once in `__post_init__` and cached on the
    instance.
  - `.agents/skills/write-sglang-test/SKILL.md` and
    `test/registered/unit/README.md` — `CustomTestCase`, `register_cpu_ci`,
    `maybe_stub_sgl_kernel()`, `__main__` block, mirrored under
    `test/registered/unit/managers/`.
