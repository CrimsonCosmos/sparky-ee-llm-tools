# Task D2: ring flow control and a link model (criteria written BEFORE building)

v13 assumes every link is ideal (one beat per cycle, one cycle of latency): a step ends when the receive side finishes, and an incoming beat is assumed to belong to the current step. With a slow or long
link both assumptions can fail. v16 adds **credit-based flow control** (a receive FIFO; a sender spends one credit per beat and gets it back when the receiver consumes the beat; the receiver
consumes only beats of its current step) and ends a step only when sending AND receiving are complete.
**Link model** (testbench RTL, all runtime inputs): rate = `bn/bd` beats per core cycle (covers a narrower or slower-clocked serialiser: rate = lane bytes x link clock / (beat bytes x core clock)),
one-way latency `L` core cycles in both the data and the credit direction (stands for wire, SerDes and clock-domain-crossing delay; the crossing logic itself is NOT modelled), credit limit = FIFO depth `D` in beats.
Not modelled: bit errors, retries, packet headers, asymmetric links except as a test of safety.

| id | criterion |
|---|---|
| D2.1 | results bit-equal to the same independent numpy ring reference as v13, over chips, lengths, latencies, rates and FIFO depths, including D = 1 |
| D2.2 | safety under asymmetry: random per-link rates and latencies give identical results (no step mixing); with flow control disabled (unlimited credits and a small FIFO) a test must FAIL |
| D2.3 | a cycle law for symmetric links, exact against the RTL over the sweep |
| D2.4 | the law states the buffer needed for full rate (bandwidth-delay product) and the scale-out projection uses the law with link parameters as inputs |
