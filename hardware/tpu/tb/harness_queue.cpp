// Persistent Verilator harness that streams a LIST of GEMM commands into a tpu_core (v10+ port list), so a queued core (v21) and a one-command core run under the same host and memory model.
//   in : int32 header[8] = {ncmd, bwn, bwd, lat, 0,0,0,0} (ncmd < 0 -> quit); then per command int32 d[5] = {m, k, n, gk, barrier}, int8 x[m][k], int8 w[k][n]
//   out: int64 cycles (first activation write to the last cmd_done), then per command int32 c[groups][m][n]
// Host: while cmd_ready it writes one activation entry per cycle for the next command, then issues it. barrier=1: not before every earlier command is done (data dependency). Host compute takes no time.
// Memory: requests are accepted at once and answered strictly in order; a request's first beat comes no earlier than `lat` cycles after it was accepted; one N-byte beat whenever the credit counter
// (+bwn per cycle, -bwd per beat) allows. Weight address spaces of different commands are disjoint.
#include "Vtpu_core.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>
#include <type_traits>
#ifndef NN
#define NN 16
#endif
#ifndef MMAXV
#define MMAXV 64
#endif
#ifndef KTMAXV
#define KTMAXV 8
#endif
static Vtpu_core* d;
template <class T> static void setb(T& sig, const uint8_t* bytes) {
  if constexpr (std::is_integral<T>::value) { uint64_t v = 0; for (size_t i = 0; i < NN; i++) v |= (uint64_t)bytes[i] << (8 * i); sig = (T)v; }
  else { for (size_t w = 0; w < sizeof(sig.m_storage) / 4; w++) { uint32_t v = 0; for (int b = 0; b < 4; b++) { size_t i = w * 4 + b; if (i < NN) v |= (uint32_t)bytes[i] << (8 * b); } sig[w] = v; } }
}
template <class T> static uint32_t word(const T& sig, int idx) {
  if constexpr (std::is_integral<T>::value) return (uint32_t)(((uint64_t)sig) >> (32 * idx)); else return sig[idx];
}
static void tick() { d->clk = 0; d->eval(); d->clk = 1; d->eval(); }
struct Cmd { int m, k, n, gk, barrier, kt, nt, ng; uint32_t base; std::vector<int8_t> x; std::vector<int32_t> out; long got = 0; };
struct Req { uint32_t base, total, sent; int64_t ready_at; };
int main() {
  d = new Vtpu_core;
  d->clk = 0; d->rst_n = 0; d->cmd_valid = 0; d->abuf_we = 0; d->mem_req_ready = 0; d->mem_rvalid = 0; d->eval();
  for (int i = 0; i < 4; i++) tick();
  d->rst_n = 1; tick(); tick();
  int32_t h[8];
  while (fread(h, 4, 8, stdin) == 8) {
    int ncmd = h[0], bwn = h[1], bwd = h[2], lat = h[3];
    if (ncmd < 0) break;
    std::vector<Cmd> cmds(ncmd);
    std::vector<uint8_t> dram;                                    // all commands' tiles, [nt][kt] order, rows ascending
    for (auto& c : cmds) {
      int32_t q[5]; if (fread(q, 4, 5, stdin) != 5) return 2;
      c.m = q[0]; c.k = q[1]; c.n = q[2]; c.gk = q[3]; c.barrier = q[4];
      c.kt = (c.k + NN - 1) / NN; c.nt = (c.n + NN - 1) / NN; c.ng = c.gk > 0 ? (c.kt + c.gk - 1) / c.gk : 1;
      if (c.m > MMAXV || c.kt > KTMAXV) { fprintf(stderr, "shape exceeds build limits m=%d kt=%d\n", c.m, c.kt); return 3; }
      c.x.resize((size_t)c.m * c.k); std::vector<int8_t> w((size_t)c.k * c.n);
      if (fread(c.x.data(), 1, c.x.size(), stdin) != c.x.size() || fread(w.data(), 1, w.size(), stdin) != w.size()) return 2;
      c.base = (uint32_t)(dram.size() / NN);
      dram.resize(dram.size() + (size_t)c.nt * c.kt * NN * NN, 0);
      uint8_t* p = dram.data() + (size_t)c.base * NN;
      for (int j = 0; j < c.nt; j++) for (int i = 0; i < c.kt; i++) for (int r = 0; r < NN; r++) for (int e = 0; e < NN; e++) {
        int kk = i * NN + r, nn = j * NN + e; p[(((size_t)(j * c.kt + i) * NN) + r) * NN + e] = (kk < c.k && nn < c.n) ? (uint8_t)w[(size_t)kk * c.n + nn] : 0;
      }
      c.out.assign((size_t)c.ng * c.m * c.n, 0);
    }
    std::deque<Req> fifo; int next = 0, fill = 0, done = 0, credit = 0; bool have_beat = false; uint8_t held[NN] = {0}; int64_t cycles = 0;
    while (done < ncmd) {
      d->abuf_we = 0; d->cmd_valid = 0; d->eval();
      if (next < ncmd && d->cmd_ready && !(cmds[next].barrier && done < next)) {
        Cmd& c = cmds[next];
        if (fill < c.kt * c.m) {
          int i = fill / c.m, r = fill % c.m; uint8_t b[NN];
          for (int e = 0; e < NN; e++) { int kk = i * NN + e; b[e] = kk < c.k ? (uint8_t)c.x[(size_t)r * c.k + kk] : 0; }
          setb(d->abuf_wdata, b); d->abuf_waddr = i * MMAXV + r; d->abuf_we = 1; fill++;
        } else {
          d->cmd_m = c.m; d->cmd_kt = c.kt; d->cmd_nt = c.nt; d->cmd_wbase = c.base * NN; d->cmd_gk = c.gk; d->cmd_ng = c.ng; d->cmd_tiles = c.kt * c.nt; d->cmd_outs = c.m * c.nt * c.ng;
          d->cmd_valid = 1; next++; fill = 0;
        }
        d->eval();
      }
      if (d->out_valid) {
        if (done >= next) { fprintf(stderr, "output with no command outstanding\n"); return 5; }
        Cmd& c = cmds[done]; int nti = d->out_nt, mi = d->out_m, gi = d->out_g;
        if (mi >= c.m || gi >= c.ng || nti >= c.nt) { fprintf(stderr, "output index out of range (command %d)\n", done); return 5; }
        for (int e = 0; e < NN; e++) { int col = nti * NN + e; if (col < c.n) c.out[((size_t)gi * c.m + mi) * c.n + col] = (int32_t)word(d->out_data, e); }
        c.got++;
      }
      if (d->cmd_done) {
        if (done >= next) { fprintf(stderr, "cmd_done with no command outstanding\n"); return 5; }
        Cmd& c = cmds[done]; if (c.got != (long)c.m * c.nt * c.ng) { fprintf(stderr, "command %d: %ld outputs, expected %ld\n", done, c.got, (long)c.m * c.nt * c.ng); return 5; }
        done++;
      }
      int nrvalid = 0, nready = 0;
      if (have_beat && d->mem_rready) have_beat = false;
      if (d->mem_req_valid && !d->mem_req_ready) { nready = 1; if (fifo.empty()) credit = 0; fifo.push_back({d->mem_req_addr / NN, d->mem_req_beats, 0, cycles + lat}); }
      if (!have_beat && !fifo.empty() && cycles >= fifo.front().ready_at) {
        credit += bwn;
        if (credit >= bwd) { Req& q = fifo.front(); credit -= bwd; have_beat = true; memcpy(held, &dram[(size_t)(q.base + q.sent) * NN], NN); if (++q.sent == q.total) fifo.pop_front(); }
      }
      if (have_beat) nrvalid = 1;
      if (done < ncmd) cycles++;
      tick();
      d->mem_req_ready = nready; d->mem_rvalid = nrvalid; if (nrvalid) setb(d->mem_rdata, held); d->eval();
      if (cycles > 2000000000LL) { fprintf(stderr, "timeout: %d of %d commands done\n", done, ncmd); return 4; }
    }
    d->abuf_we = 0; d->cmd_valid = 0;
    for (int i = 0; i < 4 * NN + 8; i++) { d->eval(); if (d->out_valid || d->cmd_done || d->mem_rready || d->mem_req_valid) { fprintf(stderr, "activity after the last command\n"); return 6; } tick(); d->mem_req_ready = 0; d->mem_rvalid = 0; }
    fwrite(&cycles, 8, 1, stdout); for (auto& c : cmds) fwrite(c.out.data(), 4, c.out.size(), stdout); fflush(stdout);
  }
  return 0;
}
