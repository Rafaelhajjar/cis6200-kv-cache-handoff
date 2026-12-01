# Independent cost resource-stop and recovery review

**Disposition: no clear recovery is permitted within the unchanged V3 measurement protocol.** Preserve the completed first-seed QA and every timing record, report the serving-cost stage as incomplete, and stop/review before further model execution. This is a resource-validity stop, not evidence of a QA or mathematical-parity failure.

## Independently checked evidence

The standard-library [audit](audit.py) reconstructs validity from all recorded OS trace samples, without importing the producer or loading models/tensor payloads. [REVIEW.json](REVIEW.json) contains every attempt's metadata and the disposition; [SOURCE-HASHES.json](SOURCE-HASHES.json) pins the exact evidence and source files. Inputs were rehashed through the end of review.

- `cost-firstseed-part0/v1` has 68 attempt files covering all 64 configured indices, but only 63 environment-valid blocks: 32 controlled and 31 natural. Block 95, natural document `zzgensmp`, has no valid observation.
- Its initial attempt has 478.38MiB peak swap growth; the sole retry has 604.06MiB. Both exceed the frozen 256MiB threshold. Each has maximum OS pressure 2 and minimum internal free space 18.20/18.22GiB, so critical-pressure and disk-reserve conditions did not trigger. The swap condition is independently sufficient.
- Earlier invalid attempts80r0,90r0 and92r0 each have a valid permitted retry. The complete invalid set is80r0,90r0,92r0,95r0,95r1. Independent validity classifications and whole paired-method/boundary coverage checks agree with the producer for every file.
- The child records `Paired cost block failed both attempts`; its controller records exit1. Both PID 99947 and controller 99946 are absent. There is a FAILED marker and no successful summary. Elapsed time 8,191.36s is below its 4h wall cap; the binding stop is the resource rule, not elapsed time.
- The failure proof attests unchanged code/config, inputs, LM states, physical model files, restored hooks/forwards, frozen evaluation mode and unopened test. All eight current implementation-at-freeze sources match their protocol pins; the seven present in the attempt code list also match their archived copies. `test_serving.py` is pinned as a protocol regression test, not an executed/archived attempt dependency. Model tensor hashes are producer attestations here, not independently recomputed.
- The part1 and standalone-B first-seed attempts are absent. The final-test release and access receipt are absent; no protected payload was opened or hashed by this review.

## Why the original run cannot simply continue

The approved plan at line 137 permits **at most one complete paired-block retry** and forbids removing merely slow valid observations. COST-PROTOCOL-V3 fixes `complete_block_retry_max=1`, a whole-paired-block validity unit and preservation of resource failures. The executable uses exactly retries 0 and 1, then raises. The independent full-matrix acceptor requires successful parent/child acceptance, all 128 global indices, one last valid observation per block, four controlled repetitions, two natural repetitions and all 135 natural questions. The failed part0 cannot satisfy that acceptance gate, even if part1 or B-only were run separately.

Plan line 167 makes insufficient resources a mandatory stop/review condition. A quality gain, passing parity or remaining time does not override this measurement rule. The existing accepted QA/checkpoints remain evidence; the 63 valid partial blocks do not constitute the full serving-cost comparison or support an accepted population-wide winner/latency claim.

| Proposed action | Disposition |
|---|---|
| Wait for a quieter system and run block95 again | A third attempt would exceed its already consumed retry allowance. |
| Restart all part0 under a fresh name/version and call V3 complete | Not a clear permitted continuation: it resets observed block-attempt history and bypasses the failed-parent gate. |
| Drop block95, accept one invalid attempt, raise the threshold, or choose favorable retries | Changes frozen coverage/validity/selection after observations. |
| Run part1/B-only or replicas now | Does not repair failed part0; the approved sequence requires accepted first-seed costs before the replication/test completion stages. |
| Change process granularity or reset model/allocator state between blocks | A possible future resource intervention, but a new prospective measurement protocol and implementation, not unchanged V3 completion. |
| Inspect saved traces/source and preserve all outputs | Permitted; performed here without new model work. |

## Scope of a possible future recovery

Fresh processes per paired block, stronger isolation or a different resource strategy might be worth testing. Their effectiveness is unverified, and they change process residency/history, startup/warmup context or executable pins. A prospective amendment/new benchmark would need explicit protocol disposition, bounded resource/parity checks, independently reviewed gates, the same declared participants/cases/order/counts and consistent treatment of all methods. It must retain this V3 failure, conserve the existing study's counters/deadline, and report the new version honestly rather than retroactively accepting these timings. No such run is launched or authorized by this review.

The saved sampling context does **not** establish that a particular method caused swap growth, that there was a persistent graph leak, or that 24GiB is intrinsically insufficient for the declared methods. The supported finding is narrower: the whole paired block remained resource-invalid after its single permitted retry in this runtime. There is no verified one-line bookkeeping/parity correction that restores valid V3 completion.

Only this review folder was written. No scientific record, protocol, queue, process or existing source file was changed; no GPU/model job, new timing, large tensor read or protected-source access occurred.
