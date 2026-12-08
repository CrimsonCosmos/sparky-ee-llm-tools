// v21 TPU core: v20 + a command queue of two slots with a double-buffered activation buffer (docs/NEXT_C2_QUEUE.md). Host rule: write the activation buffer only while cmd_ready (the writes go to
// the bank of the next command), then raise cmd_valid; the following command may be filled and issued while earlier ones run. Weight requests of both slots may be outstanding at once and the memory
// answers them in order; tiles of consecutive commands follow each other through the array without draining it. cmd_done pulses once per command, in order, with its last output vector.
// cmd_outs is accepted for port compatibility and not used (the last output is tagged instead of counted). Needs N >= 2 (limits are registered while the first tile is still loading).
// v20 TPU core: v19 + shorter post-route paths: (1) the accumulator's clear goes into the RAM's read register (tpu_ram `rclr`), not in front of the adder; (2) mem_rready no longer re-checks
// f_more and the end-of-tile beat compare is a register; (3) the request address register loads every cycle. Cycle counts are intended to equal v19's.
// v19 TPU core: v18 with the high-fan-out control paths split (docs/NEXT_G_CLOCK.md). (1) the activation buffer is ABANKS byte lanes, each with its own REGISTERED read pointer (tpu_abank);
// (2) the accumulator is ABANKS column groups, each with its own write-enable / clear / address flip-flops (tpu_accbank); (3) the output registers load every cycle (out_valid qualifies them);
// (4) the "run" flag exists once per consumer group (tpu_runbit). The copies live in keep_hierarchy modules because synthesis merges identical flip-flops even when marked keep.
// Latency and schedule are v18's: cycle counts are identical.
// v18 TPU core: v17 with the registered-operand array (LAT = 2N+2) and the 32-bit "limit - 1" values computed in two cycles (low half and borrow, then high half).
// v17 TPU core: v14 + clock-speed changes (docs/NEXT_G_CLOCK.md). (1) the array multiplier has two stages (LAT = 2N+1); (2) control no longer computes "count - 1" or "count + 1 == limit" in the
// cycle that uses it: the limits minus one are registered once per command (they are first needed after at least one whole tile has been loaded), and "last row of the tile" and "more tiles"
// are registers. The tile schedule is v10's; every command takes exactly one cycle more.
// v14 TPU core: v10 with both on-chip buffers behind a synchronous 1-write / 1-read RAM module (tpu_ram.v), so they can be SRAM macros instead of flip-flops. The accumulator was already
// read synchronously (v10's stage 1). The activation buffer was read combinationally; its read ADDRESS is now issued one cycle early (the value the compute engine's row / K-tile registers
// take at the coming edge), so the array sees the same data in the same cycle: the schedule, and therefore every cycle count, is unchanged from v10.
// v10 TPU core: v9 + timing fixes found with the core-level synthesis/STA check (tools/tpu_synth_sta.py ... core): (1) the accumulator is PIPELINED: stage 1 reads the accumulator row into a register,
// stage 2 adds and writes it back (a row recurs at least N cycles apart, so the 1-cycle read-modify-write distance is hazard free); (2) no runtime multipliers in the control logic: the host supplies the
// total tile count (cmd_tiles = kt*nt) and the total number of output vectors (cmd_outs = m*nt*groups).
// v9 TPU core: v6/v7/v8 + K-GROUP PARTIAL SUMS. The K tiles of a column block are accumulated in groups of cmd_gk tiles (0 = all K); one int32 output vector per (group, column block, row) leaves
// the core with its group index (out_g). The host applies a separate activation/weight scale per group (finer-grained quantisation: tools/tpu_quality_groups.py, +1.60 % -> +0.40 % perplexity).
// v6 TPU core: v5 + zero-bubble tile hand-over: the swap of tile t+1 may be decided in the SAME cycle as its last weight beat (sh_valid_eff), so tiles issue every
// max(M, N) cycles instead of max(M, N+1). Hazard check: the shadow write of PE(i,j) for the next tile happens at >= the swap cycle t0 (ts >= t0 is safe, nonblocking), and the
// last row (i=N-1) is written at e+j while its swap read is at t0+N-1+j = e+N+j.
// v4 TPU core (v3 + pipelined MAC, LAT = 2N):
// v3 TPU core: v2's decoupled fetch/compute over a shadow-weight array, plus ONE streaming memory request per command (all tiles are contiguous) with valid/ready
// backpressure (`mem_rready`), so the per-tile request handshake of v2 disappears and decode runs at the weight-streaming limit of the memory port.
// Tile layout in memory: tiles [nt][kt], rows of a tile in ASCENDING order (row 0 first), N bytes per beat.
module tpu_core #(parameter N = 16, parameter MMAX = 64, parameter KTMAX = 8, parameter ABANKS = (N >= 4) ? 4 : 1) (   // ABANKS: physical fan-out split, must divide N
  input  wire               clk,
  input  wire               rst_n,
  input  wire               cmd_valid,
  output wire               cmd_ready,
  input  wire [15:0]        cmd_m,
  input  wire [15:0]        cmd_kt,
  input  wire [15:0]        cmd_nt,
  input  wire [15:0]        cmd_gk,             // K tiles per group (0 = one group = all K tiles)
  input  wire [15:0]        cmd_ng,
  input  wire [31:0]        cmd_tiles,          // kt * nt (host computed)
  input  wire [31:0]        cmd_outs,           // m * nt * groups (host computed)             // number of groups = ceil(kt / group size) (host computed)
  input  wire [31:0]        cmd_wbase,
  output reg                cmd_done,
  input  wire               abuf_we,
  input  wire [15:0]        abuf_waddr,
  input  wire [N*8-1:0]     abuf_wdata,
  output reg                mem_req_valid,
  input  wire               mem_req_ready,
  output reg  [31:0]        mem_req_addr,
  output wire [31:0]        mem_req_beats,      // whole command: nt*kt*N beats of N bytes, tiles in [nt][kt] order
  input  wire               mem_rvalid,
  output wire               mem_rready,
  input  wire [N*8-1:0]     mem_rdata,
  output reg                out_valid,
  output reg  [15:0]        out_nt,
  output reg  [15:0]        out_m,
  output reg  [15:0]        out_g,
  output reg  [N*32-1:0]    out_data
);
  localparam LAT = 2 * N + 2;
  localparam AAW = (KTMAX * MMAX > 1) ? $clog2(KTMAX * MMAX) : 1;
  localparam MAW = (MMAX > 1) ? $clog2(MMAX) : 1;
  localparam KTW = $clog2(KTMAX) + 1;           // holds a K-tile index below KTMAX
  localparam LC = N / ABANKS;                   // columns per lane

  // ---------------- command slots ----------------
  // Slots alternate 0,1,0,1 for every engine: wr_slot (next command accepted), rq_slot (next weight request), f_slot (tile being loaded), c_slot (tile being computed).
  reg        wr_slot, rq_slot, f_slot, c_slot;
  reg [1:0]  busy;                              // accepted and not yet fully issued to the array
  reg [1:0]  req_done, loaded;                  // weight request accepted / all its tiles received
  reg [15:0] m_r [0:1], kt_r [0:1], nt_r [0:1], gk_r [0:1];
  reg [31:0] wbase_r [0:1], tiles_r [0:1];
  // limits minus one, registered after the command is accepted (the 32-bit one in two steps); nothing reads them before the first tile has been requested and loaded
  reg [15:0] m_m1 [0:1], m_m2 [0:1], kt_m1 [0:1], nt_m1 [0:1], gk_m1 [0:1], tiles_lo [0:1];
  reg        tiles_b [0:1];
  reg [31:0] tiles_m1 [0:1];
  reg [1:0]  m_is_one;
  assign cmd_ready = !busy[wr_slot];
  wire   accept = cmd_valid && cmd_ready;
  wire   cmd_end;                               // the compute engine issues the last row of slot c_slot's command in this cycle
  integer s;
  always @(posedge clk) begin
    for (s = 0; s < 2; s = s + 1) begin
      m_m1[s] <= m_r[s] - 16'd1; m_m2[s] <= m_r[s] - 16'd2; kt_m1[s] <= kt_r[s] - 16'd1; nt_m1[s] <= nt_r[s] - 16'd1; gk_m1[s] <= gk_r[s] - 16'd1; m_is_one[s] <= (m_r[s] == 16'd1);
      tiles_lo[s] <= tiles_r[s][15:0] - 16'd1; tiles_b[s] <= (tiles_r[s][15:0] == 16'd0); tiles_m1[s] <= {tiles_r[s][31:16] - {15'd0, tiles_b[s]}, tiles_lo[s]};
    end
    if (rst_n && accept) begin
      m_r[wr_slot] <= cmd_m; kt_r[wr_slot] <= cmd_kt; nt_r[wr_slot] <= cmd_nt; wbase_r[wr_slot] <= cmd_wbase; tiles_r[wr_slot] <= cmd_tiles; gk_r[wr_slot] <= (cmd_gk == 0) ? cmd_kt : cmd_gk;
    end
  end
  always @(posedge clk) begin
    if (!rst_n) begin wr_slot <= 1'b0; busy <= 2'b00; end
    else begin
      if (cmd_end) busy[c_slot] <= 1'b0;
      if (accept) begin busy[wr_slot] <= 1'b1; wr_slot <= !wr_slot; end        // never the slot being released: that one is still busy, so it cannot be accepted into
    end
  end

  // ---------------- weight requests (one per command, tiles in [nt][kt] order) ----------------
  reg [31:0] req_tiles;
  assign mem_req_beats = req_tiles * N;
  always @(posedge clk) begin
    if (!mem_req_valid) begin mem_req_addr <= wbase_r[rq_slot]; req_tiles <= tiles_r[rq_slot]; end
    if (!rst_n) begin mem_req_valid <= 1'b0; rq_slot <= 1'b0; req_done <= 2'b00; end
    else begin
      if (cmd_end) req_done[c_slot] <= 1'b0;
      if (mem_req_valid) begin
        if (mem_req_ready) begin mem_req_valid <= 1'b0; req_done[rq_slot] <= 1'b1; rq_slot <= !rq_slot; end
      end else if (busy[rq_slot] && !req_done[rq_slot]) mem_req_valid <= 1'b1;
    end
  end

  // ---------------- fetch engine ----------------
  reg [15:0] f_beat;
  reg        beat_end;                    // == (f_beat == N - 1), kept as a register
  reg [31:0] f_fetched;
  reg        sh_valid;                    // shadow holds a fully loaded tile not yet activated
  reg        cs_active;
  reg [15:0] row, c_kt, c_nt, c_kg, c_grp;
  assign mem_rready = req_done[f_slot] && !loaded[f_slot] && !sh_valid;
  wire       wload = mem_rvalid && mem_rready;
  wire       last_beat = wload && beat_end;
  wire       sh_valid_eff = sh_valid || last_beat;
  reg        row_last;                    // == (row == m - 1) whenever cs_active
  wire       can_start = sh_valid_eff && !cs_active;
  wire       chain     = cs_active && row_last && sh_valid_eff;
  wire       swap_now  = can_start || chain;          // the next cycle carries row 0 of a new tile (with the swap tag)
  always @(posedge clk) begin
    if (!rst_n) begin f_slot <= 1'b0; loaded <= 2'b00; f_beat <= 0; beat_end <= 1'b0; f_fetched <= 0; sh_valid <= 1'b0; end
    else begin
      if (cmd_end) loaded[c_slot] <= 1'b0;
      if (wload) begin
        beat_end <= (f_beat == N - 2);
        if (beat_end) begin
          f_beat <= 0; sh_valid <= 1'b1;
          if (f_fetched == tiles_m1[f_slot]) begin f_fetched <= 0; loaded[f_slot] <= 1'b1; f_slot <= !f_slot; end
          else f_fetched <= f_fetched + 1;
        end else f_beat <= f_beat + 1;
      end
      if (swap_now) sh_valid <= 1'b0;
    end
  end

  // ---------------- compute engine ----------------
  wire       a_valid = cs_active;
  wire       a_first = cs_active && (row == 0);
  wire       last_tile = (c_kt == kt_m1[c_slot]) && (c_nt == nt_m1[c_slot]);     // the tile being computed is its command's last
  assign     cmd_end = cs_active && row_last && last_tile;
  // activation buffer: each lane keeps the address of the row to present in the NEXT cycle in its own registers and steps it whenever the following cycle starts or continues a tile
  wire       a_adv = (cs_active && !row_last) || swap_now;
  wire [N*8-1:0] a_vec;
  wire       a_we = abuf_we && cmd_ready;       // a busy bank is never written
  genvar g;
  generate for (g = 0; g < ABANKS; g = g + 1) begin : g_abank
    tpu_abank #(.W(LC * 8), .MMAX(MMAX), .AW(AAW), .MAW(MAW), .KTW(KTW)) u (.clk(clk), .rst_n(rst_n), .adv(a_adv), .m_is_one(m_is_one),
      .m_m2({m_m2[1][MAW:0], m_m2[0][MAW:0]}), .kt_m1({kt_m1[1][KTW-1:0], kt_m1[0][KTW-1:0]}), .nt_m1({nt_m1[1], nt_m1[0]}),
      .we(a_we), .wbank(wr_slot), .waddr(abuf_waddr[AAW-1:0]), .wdata(abuf_wdata[g*LC*8 +: LC*8]), .rdata(a_vec[g*LC*8 +: LC*8]));
  end endgenerate
  always @(posedge clk) begin
    if (!rst_n) begin cs_active <= 1'b0; c_slot <= 1'b0; row <= 0; row_last <= 1'b0; c_kt <= 0; c_nt <= 0; c_kg <= 0; c_grp <= 0; end
    else if (cs_active) begin
      if (!row_last) begin row <= row + 1; row_last <= (row == m_m2[c_slot]); end
      else begin
        if (last_tile) begin c_kt <= 0; c_nt <= 0; c_kg <= 0; c_grp <= 0; c_slot <= !c_slot; end
        else if (c_kt == kt_m1[c_slot]) begin c_kt <= 0; c_nt <= c_nt + 1; c_kg <= 0; c_grp <= 0; end
        else begin c_kt <= c_kt + 1; if (c_kg == gk_m1[c_slot]) begin c_kg <= 0; c_grp <= c_grp + 1; end else c_kg <= c_kg + 1; end
        if (chain) begin row <= 0; row_last <= m_is_one[last_tile ? !c_slot : c_slot]; end
        else cs_active <= 1'b0;
      end
    end else if (can_start) begin
      cs_active <= 1'b1; row <= 0; row_last <= m_is_one[c_slot];
    end
  end

  // ---------------- array, tags, accumulators ----------------
  wire [N*32-1:0] y_vec; wire y_valid;
  tpu_array #(.N(N)) array (.clk(clk), .rst_n(rst_n), .wload(wload), .wl_idx(f_beat[$clog2(N)-1:0]), .w_row(mem_rdata), .a_vec(a_vec), .a_valid(a_valid), .a_first(a_first), .y_vec(y_vec), .y_valid(y_valid));

  reg [15:0] tag_m [0:LAT-1]; reg tag_f [0:LAT-1]; reg tag_l [0:LAT-1]; reg tag_e [0:LAT-1]; reg [15:0] tag_nt [0:LAT-1]; reg [15:0] tag_g [0:LAT-1];
  integer t;
  always @(posedge clk) begin
    tag_m[0] <= row; tag_f[0] <= (c_kg == 0); tag_l[0] <= (c_kg == gk_m1[c_slot]) || (c_kt == kt_m1[c_slot]); tag_e[0] <= row_last && last_tile; tag_nt[0] <= c_nt; tag_g[0] <= c_grp;
    for (t = 1; t < LAT; t = t + 1) begin tag_m[t] <= tag_m[t-1]; tag_f[t] <= tag_f[t-1]; tag_l[t] <= tag_l[t-1]; tag_e[t] <= tag_e[t-1]; tag_nt[t] <= tag_nt[t-1]; tag_g[t] <= tag_g[t-1]; end
  end
  // ---- pipelined accumulator ----
  // synchronous read in stage 1, write in stage 2; the two never address the same row in one cycle (a row recurs at least N cycles apart)
  wire             we_in = rst_n && y_valid && !tag_l[LAT-1];
  wire [N*32-1:0]  sum;
  generate for (g = 0; g < ABANKS; g = g + 1) begin : g_accbank
    tpu_accbank #(.C(LC), .D(MMAX), .AW(MAW)) u (.clk(clk), .f_in(tag_f[LAT-1]), .we_in(we_in), .addr_in(tag_m[LAT-1][MAW-1:0]), .y_in(y_vec[g*LC*32 +: LC*32]), .sum(sum[g*LC*32 +: LC*32]));
  end endgenerate
  reg              emit, s1_end;                   // stage 2 holds the last tile of a group: this sum is an output vector (s1_end: the command's last one)
  reg [15:0]       s1_m, s1_nt, s1_g;
  always @(posedge clk) begin
    emit <= rst_n && y_valid && tag_l[LAT-1];
    s1_end <= tag_e[LAT-1];
    s1_m <= tag_m[LAT-1]; s1_nt <= tag_nt[LAT-1]; s1_g <= tag_g[LAT-1];
  end
  always @(posedge clk) begin
    out_valid <= emit; cmd_done <= emit && s1_end;
    out_nt <= s1_nt; out_g <= s1_g; out_m <= s1_m; out_data <= sum;        // meaningful only while out_valid
  end
endmodule
