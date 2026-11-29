# Formal verification

Simulation checks the cases we think of; bounded model checking (BMC) checks
*every* input up to a bound. We use chiseltest's formal backend with the Z3
solver on the control path. The proofs are in
[`src/test/scala/tpu/formal/`](../src/test/scala/tpu/formal/) and run with
`sbt test` (Z3 on `PATH`; CI installs it).

## The problem

The Sequencer detects the last K-tile with `kOff + rows === k`. If `k` is zero
or not a multiple of `rows`, this never holds, and the Sequencer issues tiles
forever: the TPU stays busy until reset. The same holds for `n`. The C++ host
never sends such sizes, but the hardware did not check them, so any other
sender or a corrupted frame could hang the board.

## Approach: assume-guarantee

Rather than verify the whole TPU (too large for a solver), we proved each side
of the decoder-sequencer interface separately:

```
UART bytes ──► CommandDecoder ──► Sequencer
               GUARANTEES:        ASSUMES:
               valid k, n, m      valid k, n
```

Together, the two proofs show that no byte stream on the UART can hang the
Sequencer. Each proof is a test-only wrapper around the unchanged design, so
nothing reaches the bitstream.

**Sequencer** (2x2 array, `k, n <= 4`, bound 12). The environment assumes
that the neighbouring blocks may stall but never for two cycles in a row, and
that a `tileDone` only follows a tile whose two commands were accepted. The
proof asserts four properties:

- unaccepted commands stay valid and unchanged (Decoupled);
- exactly `(k/rows)·(n/cols)` tiles are issued;
- never more commands than tiles;
- never more than 4 busy cycles without progress.

The last two imply termination. A direct "finishes within N cycles" needs a
bound above N, and Z3 had not finished after an hour. As two local properties,
the proof takes about a minute and a half.

Without the assumption on `k` and `n`, the solver finds a hang 2 cycles after
reset with `k = 4, n = 0`. This test expects the failure and documents the
contract. With the assumption, there is no violation.

**Decoder** (any byte stream, bound 26 = one full MATMUL frame). Every
forwarded MATMUL has non-zero `k` and `n` that are multiples of `banks`, and
`1 <= m <= maxM`. To make this hold, the decoder now drops such frames and sets
the error flag (`mmBadDims` in
[`CommandDecoder.scala`](../src/main/scala/tpu/io/CommandDecoder.scala)).
Because `banks` is a power of two, the check only tests the low bits.
`CommandDecoderSpec` adds simulation regression tests for each case.

## Checking the proofs

- **Vacuity.** We injected one bug per proof, and both were caught: the
  Sequencer without its `!accSent` guard (3 cycles), and the decoder without
  `mmBadDims` (24 cycles, so the bound reaches the property).
- **Assumptions.** Our first counterexample was spurious, caused by an
  environment that was too permissive. A proof is only as good as its
  assumptions.

## Limits

- **Bounded.** The proofs cover 12 and 26 cycles, not all time. k-induction is
  not available in chiseltest 0.6.
- **One instance.** We proved a 2x2 instance, not the 8x8 bitstream.
- **Assumed environment.** The behaviour of the data mover and the accumulators
  is assumed, not proven. That would be the next link in the assume-guarantee
  chain.
