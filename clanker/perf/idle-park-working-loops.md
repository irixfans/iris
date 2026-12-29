# Idle parking took NT's working loops for its idle loop

**Symptom.** NT 4.0 text-mode Setup on the Indigo2 copied files in 2856 s with
`idle-pause` and 318 s with parking held off (same binary): 213,000 parks, 99%
ended by the guest's clock tick about 8 ms later.

**Cause.** The detector looked only at PCs. A memory-compare loop and what
looks like a decompression loop are long kernel clusters with interrupts on.

**Rule.** A loop that comes back to a PC, from the same caller (`ra`), with
other GPRs or HI/LO is working. k0/k1 are left out: every exception handler
overwrites them. The history is two sample windows, and the sample moves about
within each 32 calls, because a fixed period only ever sees some PCs of some
loop lengths (67- and 89-instruction counting loops parked 190+ of 200
batches). Simulated counting loops of 12 to 399 instructions now park at most
6 of 200. `idle status` counts refusals as `progressing`.

**Limit.** A loop that keeps its progress only in memory, and reloads the same
values into registers, still looks idle. A comparison is only made when a
(PC, `ra`) is sampled twice, so detection is by sampling, not certain.

## Measured, one run each, v2026.12.28 release features, before -> after

| Guest, idle IRIX 6.5.22 login, 22 min | parks/s | host CPU, % of one core | probes |
|---|---|---|---|
| Indy, jitv2 | 933-966 -> 879-963 | 42-48 -> 47-54 | 14k -> 425k |
| Indy, no jitv2 | 34-63 -> 5-10 | 96-97 -> 95-99 | - |

The Indigo2 never parked at its IRIX login or NT desktop, before or after (NT:
most updates see IE=0 and the cluster is under the size threshold; measured on
the first version of this change).

IRIX 6.5's idle loop rotates registers ([idle-pause-work.md](idle-pause-work.md)),
so the check refuses many of its windows (398k on the jitv2 run). The Indy still
parks there through learned signatures, at the cost of far more probe runs.
Without jitv2 it barely parked before and parks less now.

`sample()` went from 1.1 to 3.2 ns a call. With `lightning` it is called every
ten guest instructions (about 0.2 ns an instruction); without, every
instruction (about 2 ns).
