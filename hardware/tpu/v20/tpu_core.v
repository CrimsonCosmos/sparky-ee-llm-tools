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

  reg [15:0] m_r, kt_r, nt_r, gk_r, ng_r;
  reg [31:0] wbase_r, tiles_r, outs_r;
  wire fin;                               // last output vector leaves this cycle
  // one copy of the run flag per consumer group: _a command registers, _c compute engine, _f fetch engine, _o output counter and activation pointers
  wire run_a, run_c, run_f, run_o, start_a, start_c, start_f, start_o;
  tpu_runbit rb_a (.clk(clk), .rst_n(rst_n), .cmd_valid(cmd_valid), .fin(fin), .run(run_a), .start(start_a));
  tpu_runbit rb_c (.clk(clk), .rst_n(rst_n), .cmd_valid(cmd_valid), .fin(fin), .run(run_c), .start(start_c));
  tpu_runbit rb_f (.clk(clk), .rst_n(rst_n), .cmd_valid(cmd_valid), .fin(fin), .run(run_f), .start(start_f));
  tpu_runbit rb_o (.clk(clk), .rst_n(rst_n), .cmd_valid(cmd_valid), .fin(fin), .run(run_o), .start(start_o));
  assign cmd_ready = !run_a;

  // shared handshake signals
  localparam F_IDLE = 0, F_REQ = 1, F_LOAD = 2;
  reg [1:0]  fs;
  reg [15:0] f_beat;
  reg        beat_end;                    // == (f_beat == N - 1), kept as a register
  reg        f_more;
  reg [31:0] f_fetched;
  reg        sh_valid;                    // shadow holds a fully loaded tile not yet activated
  reg        cs_active;
  reg [15:0] row, c_kt, c_nt, c_kg, c_grp;
  reg [31:0] tiles_started;
  wire [31:0] tiles_total = tiles_r;
  assign mem_req_beats = tiles_total * N;
  // per-command limits, valid two cycles after the command is accepted; nothing reads them before the first tile has been loaded (>= N + 2 cycles)
  reg [15:0] tiles_lo, outs_lo; reg tiles_b, outs_b;
  reg [15:0] m_m1, m_m2, kt_m1, gk_m1;
  reg [31:0] tiles_m1, outs_m1;
  reg        m_is_one;
  always @(posedge clk) begin
    m_m1 <= m_r - 16'd1; m_m2 <= m_r - 16'd2; kt_m1 <= kt_r - 16'd1; gk_m1 <= gk_r - 16'd1;
    tiles_lo <= tiles_r[15:0] - 16'd1; tiles_b <= (tiles_r[15:0] == 16'd0); tiles_m1 <= {tiles_r[31:16] - {15'd0, tiles_b}, tiles_lo};
    outs_lo <= outs_r[15:0] - 16'd1;   outs_b <= (outs_r[15:0] == 16'd0);   outs_m1 <= {outs_r[31:16] - {15'd0, outs_b}, outs_lo};
    m_is_one <= (m_r == 16'd1);
  end
  reg        row_last;                    // == (row == m_r - 1) whenever cs_active
  reg        more;                        // == (tiles_started < tiles_total) during a command
  assign mem_rready = (fs == F_LOAD) && !sh_valid;     // f_more is always set in F_LOAD
  wire       wload = mem_rvalid && mem_rready;
  wire       last_beat = wload && beat_end;
  wire       sh_valid_eff = sh_valid || last_beat;
  wire       can_start = sh_valid_eff && !cs_active && run_c && more;
  wire       chain     = cs_active && row_last && sh_valid_eff && more;
  wire       swap_now  = can_start || chain;          // the next cycle carries row 0 of a new tile (with the swap tag)

  // ---------------- fetch engine ----------------
  always @(posedge clk) begin
    if (!rst_n) begin fs <= F_IDLE; mem_req_valid <= 1'b0; sh_valid <= 1'b0; f_more <= 1'b0; end
    else begin
      if (start_f) begin f_more <= 1'b1; f_beat <= 0; beat_end <= 1'b0; f_fetched <= 0; sh_valid <= 1'b0; fs <= F_IDLE; end
      else begin
        case (fs)
          F_IDLE: if (run_f && f_more) begin mem_req_valid <= 1'b1; fs <= F_REQ; end
          F_REQ: if (mem_req_ready) begin mem_req_valid <= 1'b0; fs <= F_LOAD; end
          F_LOAD: if (wload) begin
            beat_end <= (f_beat == N - 2);
            if (beat_end) begin
              f_beat <= 0; sh_valid <= !swap_now; f_fetched <= f_fetched + 1;
              if (f_fetched == tiles_m1) begin f_more <= 1'b0; fs <= F_IDLE; end
            end else f_beat <= f_beat + 1;
          end
          default: fs <= F_IDLE;
        endcase
        if (swap_now) sh_valid <= 1'b0;
      end
    end
  end

  // a command makes one request, so the address register simply follows the command's base address (meaningful only while mem_req_valid)
  always @(posedge clk) mem_req_addr <= wbase_r;

  // ---------------- compute engine ----------------
  wire       a_valid = cs_active;
  wire       a_first = cs_active && (row == 0);
  // activation buffer: each lane keeps the address of the row to present in the NEXT cycle in its own registers and steps it whenever the following cycle starts or continues a tile
  wire       a_adv = (cs_active && !row_last) || swap_now;
  wire [N*8-1:0] a_vec;
  genvar g;
  generate for (g = 0; g < ABANKS; g = g + 1) begin : g_abank
    tpu_abank #(.W(LC * 8), .MMAX(MMAX), .D(KTMAX * MMAX), .AW(AAW), .MAW(MAW), .KTW(KTW)) u (.clk(clk), .init(start_o), .init_m_is_one(cmd_m == 16'd1), .adv(a_adv), .m_is_one(m_is_one),
      .m_m2(m_m2[MAW:0]), .kt_m1(kt_m1[KTW-1:0]), .we(abuf_we), .waddr(abuf_waddr[AAW-1:0]), .wdata(abuf_wdata[g*LC*8 +: LC*8]), .rdata(a_vec[g*LC*8 +: LC*8]));
  end endgenerate
  always @(posedge clk) begin
    if (rst_n && start_a) begin
      m_r <= cmd_m; kt_r <= cmd_kt; nt_r <= cmd_nt; wbase_r <= cmd_wbase; tiles_r <= cmd_tiles; outs_r <= cmd_outs; gk_r <= (cmd_gk == 0) ? cmd_kt : cmd_gk; ng_r <= (cmd_gk == 0) ? 16'd1 : cmd_ng;
    end
  end
  always @(posedge clk) begin
    if (!rst_n) cs_active <= 1'b0;
    else if (start_c) begin
      c_kt <= 0; c_nt <= 0; c_kg <= 0; c_grp <= 0; row <= 0; cs_active <= 1'b0; tiles_started <= 0; more <= 1'b1;
    end else begin                                  // can_start and cs_active are only ever true while a command runs
      if (can_start || chain) more <= (tiles_started != tiles_m1);
      if (cs_active) begin
        if (!row_last) begin row <= row + 1; row_last <= (row == m_m2); end
        else begin
          if (c_kt == kt_m1) begin c_kt <= 0; c_nt <= c_nt + 1; c_kg <= 0; c_grp <= 0; end
          else begin c_kt <= c_kt + 1; if (c_kg == gk_m1) begin c_kg <= 0; c_grp <= c_grp + 1; end else c_kg <= c_kg + 1; end
          if (chain) begin row <= 0; row_last <= m_is_one; tiles_started <= tiles_started + 1; end
          else cs_active <= 1'b0;
        end
      end else if (can_start) begin
        cs_active <= 1'b1; row <= 0; row_last <= m_is_one; tiles_started <= tiles_started + 1;
      end
    end
  end

  // ---------------- array, tags, accumulators ----------------
  wire [N*32-1:0] y_vec; wire y_valid;
  tpu_array #(.N(N)) array (.clk(clk), .rst_n(rst_n), .wload(wload), .wl_idx(f_beat[$clog2(N)-1:0]), .w_row(mem_rdata), .a_vec(a_vec), .a_valid(a_valid), .a_first(a_first), .y_vec(y_vec), .y_valid(y_valid));

  reg [15:0] tag_m [0:LAT-1]; reg tag_f [0:LAT-1]; reg tag_l [0:LAT-1]; reg [15:0] tag_nt [0:LAT-1]; reg [15:0] tag_g [0:LAT-1];
  integer t;
  always @(posedge clk) begin
    tag_m[0] <= row; tag_f[0] <= (c_kg == 0); tag_l[0] <= (c_kg == gk_m1) || (c_kt == kt_m1); tag_nt[0] <= c_nt; tag_g[0] <= c_grp;
    for (t = 1; t < LAT; t = t + 1) begin tag_m[t] <= tag_m[t-1]; tag_f[t] <= tag_f[t-1]; tag_l[t] <= tag_l[t-1]; tag_nt[t] <= tag_nt[t-1]; tag_g[t] <= tag_g[t-1]; end
  end
  // ---- pipelined accumulator ----
  // synchronous read in stage 1, write in stage 2; the two never address the same row in one cycle (a row recurs at least N cycles apart)
  wire             we_in = rst_n && y_valid && !tag_l[LAT-1];
  wire [N*32-1:0]  sum;
  generate for (g = 0; g < ABANKS; g = g + 1) begin : g_accbank
    tpu_accbank #(.C(LC), .D(MMAX), .AW(MAW)) u (.clk(clk), .f_in(tag_f[LAT-1]), .we_in(we_in), .addr_in(tag_m[LAT-1][MAW-1:0]), .y_in(y_vec[g*LC*32 +: LC*32]), .sum(sum[g*LC*32 +: LC*32]));
  end endgenerate
  reg              emit;                           // stage 2 holds the last tile of a group: this sum is an output vector
  reg [15:0]       s1_m, s1_nt, s1_g;
  always @(posedge clk) begin
    emit <= rst_n && y_valid && tag_l[LAT-1];
    s1_m <= tag_m[LAT-1]; s1_nt <= tag_nt[LAT-1]; s1_g <= tag_g[LAT-1];
  end
  reg [31:0] out_cnt;
  assign fin = emit && (out_cnt == outs_m1);
  always @(posedge clk) begin
    out_valid <= emit; cmd_done <= fin;
    out_nt <= s1_nt; out_g <= s1_g; out_m <= s1_m; out_data <= sum;        // meaningful only while out_valid
    if (start_o) out_cnt <= 0;
    else if (emit) out_cnt <= out_cnt + 1;
  end
endmodule
