// v16: v13's ring all-reduce node with CREDIT-BASED FLOW CONTROL (docs/NEXT_D2_LINK.md): a receive FIFO of 2^FL2 beats, one credit per beat, consumption only of the current step's beats, and a
// step that ends only when both its sending and its receiving are complete. Same arithmetic and chunk order as v13 (the same reference applies). Uses fp32_add_p from v13_fp32_add_p.v.
module tpu_ring_fc_node #(parameter C = 4, parameter RANK = 0, parameter W = 16, parameter NBCL2 = 6, parameter FL2 = 6) (
  input  wire                  clk,
  input  wire                  rst_n,
  input  wire                  lwe,
  input  wire [$clog2(C)+NBCL2-1:0] laddr,
  input  wire [W*8-1:0]        ldata,
  input  wire [$clog2(C)+NBCL2-1:0] raddr,
  output wire [W*8-1:0]        rdata,
  input  wire                  start,
  input  wire [15:0]           nbc,
  input  wire                  rs_only,           // 1: stop after the reduce-scatter; node RANK then holds the fully reduced chunk (RANK+1) mod C in `res`
  output reg                   done,
  input  wire                  rin_valid,
  input  wire [W*8-1:0]        rin_data,
  output wire                  credit_out,        // one pulse per beat consumed from the receive FIFO (returned to the previous node)
  input  wire                  credit_in,         // from the next node
  input  wire [15:0]           credit_limit,      // beats this node may have outstanding; must be <= the next node's FIFO depth 2^FL2
  input  wire                  tx_ready,          // the link serialiser can take a beat
  output wire                  overflow,          // a beat arrived with the FIFO full (cannot happen when credit_limit <= 2^FL2)
  output reg                   rout_valid,
  output reg  [W*8-1:0]        rout_data
);
  localparam L = W / 4;
  localparam NBC = 1 << NBCL2;
  localparam CW = $clog2(C);
  reg [W*8-1:0] loc [0:C*NBC-1];
  reg [W*8-1:0] res [0:C*NBC-1];
  reg [W*8-1:0] buf0 [0:NBC-1];
  reg [W*8-1:0] buf1 [0:NBC-1];
  reg cur;
  reg [1:0]  phase;                 // 0 idle, 1 reduce-scatter, 2 all-gather
  reg [15:0] step, sb, rb, nbc_r;
  reg [CW-1:0] cs, cr;
  assign rdata = res[raddr];
  always @(posedge clk) if (lwe) loc[laddr] <= ldata;

  // ---- receive FIFO and credits ----
  localparam FD = 1 << FL2;
  reg [W*8-1:0] fifo [0:FD-1];
  reg [FL2:0] fcount;
  reg [FL2-1:0] fwr, frd;
  reg [15:0] used;                                  // beats sent and not yet credited back
  reg rx_done;                                      // all of this step's incoming beats have been written back
  wire pop = (phase != 2'd0) && (rb < nbc_r) && (fcount != 0);        // only beats of the CURRENT step are consumed; later ones wait
  assign credit_out = pop;
  assign overflow = rin_valid && (fcount == FD) && !pop;
  always @(posedge clk) begin
    if (!rst_n) begin fcount <= 0; fwr <= 0; frd <= 0; end
    else begin
      if (rin_valid && !overflow) begin fifo[fwr] <= rin_data; fwr <= fwr + 1'b1; end
      if (pop) frd <= frd + 1'b1;
      fcount <= fcount + ((rin_valid && !overflow) ? 1'b1 : 1'b0) - (pop ? 1'b1 : 1'b0);
    end
  end
  wire sending = (phase != 2'd0) && (sb < nbc_r) && tx_ready && (used < credit_limit);
  always @(posedge clk) begin
    if (!rst_n) used <= 16'd0;
    else used <= used + (sending ? 16'd1 : 16'd0) - (credit_in ? 16'd1 : 16'd0);
  end
  wire [NBCL2-1:0] sbi = sb[NBCL2-1:0];
  wire [W*8-1:0] sbuf_beat = cur ? buf1[sbi] : buf0[sbi];
  wire [W*8-1:0] loc_cs = loc[{cs, sbi}];

  // ---- receive pipeline: r0 capture (+ local read), 4 adder stages ----
  reg          v0;  reg [W*8-1:0] d0, l0;  reg [15:0] b0;  reg [CW-1:0] c0;  reg ph0;      // ph0: 1 = reduce-scatter
  wire [W*8-1:0] sumbeat;
  genvar k;
  generate
    for (k = 0; k < L; k = k + 1) begin : g_add
      fp32_add_p add (.clk(clk), .a(l0[k*32 +: 32]), .b(d0[k*32 +: 32]), .y(sumbeat[k*32 +: 32]));
    end
  endgenerate
  reg [W*8-1:0] dd1, dd2, dd3, dd4;                  // raw incoming beat delayed to match the adder latency (all-gather path)
  reg v1, v2, v3, v4;  reg [15:0] b1, b2, b3, b4;  reg [CW-1:0] c1, c2, c3, c4;  reg p1, p2, p3, p4;
  wire [W*8-1:0] wdata = p4 ? sumbeat : dd4;
  wire rx_last = v4 && (b4 == nbc_r - 1);
  wire tx_all = (sb == nbc_r) || (sending && sb == nbc_r - 1);
  wire step_end = (phase != 2'd0) && (rx_done || rx_last) && tx_all;
  wire last_step = (step == C - 2);
  localparam [CW-1:0] CS0 = RANK % C;
  localparam [CW-1:0] CR0 = (RANK + C - 1) % C;
  localparam [CW-1:0] CSAG = (RANK + 1) % C;
  localparam [CW-1:0] CRAG = RANK % C;
  wire [CW-1:0] cs_dec = (cs == 0) ? C - 1 : cs - 1;
  wire [CW-1:0] cr_dec = (cr == 0) ? C - 1 : cr - 1;
  always @(posedge clk) begin
    rout_valid <= 1'b0;
    done <= 1'b0;
    v0 <= 1'b0; v1 <= v0; v2 <= v1; v3 <= v2; v4 <= v3;
    b1 <= b0; b2 <= b1; b3 <= b2; b4 <= b3; c1 <= c0; c2 <= c1; c3 <= c2; c4 <= c3; p1 <= ph0; p2 <= p1; p3 <= p2; p4 <= p3;
    dd1 <= d0; dd2 <= dd1; dd3 <= dd2; dd4 <= dd3;
    if (!rst_n) begin phase <= 2'd0; v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; end
    else if (start && phase == 2'd0) begin phase <= 2'd1; rx_done <= 1'b0; step <= 0; sb <= 0; rb <= 0; cur <= 1'b0; nbc_r <= nbc; cs <= CS0; cr <= CR0; end
    else if (phase != 2'd0) begin
      if (sending) begin
        rout_valid <= 1'b1;
        rout_data <= (phase == 2'd1 && step == 0) ? loc_cs : sbuf_beat;
        if (phase == 2'd2 && step == 0) res[{cs, sbi}] <= sbuf_beat;           // keep our own fully reduced chunk
        sb <= sb + 1;
      end
      if (rx_last) rx_done <= 1'b1;
      if (pop) begin                                                            // r0: capture the next buffered beat and read our local copy of the same chunk position
        v0 <= 1'b1; d0 <= fifo[frd]; l0 <= loc[{cr, rb[NBCL2-1:0]}]; b0 <= rb; c0 <= cr; ph0 <= (phase == 2'd1);
        rb <= rb + 1;
      end
      if (v4) begin                                                             // write-back (reduce-scatter: the sum; all-gather: the raw data, also kept as the result)
        if (cur) buf0[b4[NBCL2-1:0]] <= wdata; else buf1[b4[NBCL2-1:0]] <= wdata;
        if (!p4) res[{c4, b4[NBCL2-1:0]}] <= dd4;
        else if (rs_only && last_step) res[{c4, b4[NBCL2-1:0]}] <= sumbeat;            // the final partial sum IS the result for this chunk
      end
      if (step_end) begin
        cur <= ~cur; sb <= 0; rb <= 0; rx_done <= 1'b0;
        if (last_step) begin
          if (phase == 2'd1 && !rs_only) begin phase <= 2'd2; step <= 0; cs <= CSAG; cr <= CRAG; end
          else begin phase <= 2'd0; done <= 1'b1; end
        end else begin step <= step + 1; cs <= cs_dec; cr <= cr_dec; end
      end
    end
  end
endmodule


// One direction of a link, TESTBENCH MODEL (not meant for synthesis): a serialiser that accepts bn/bd beats per core cycle, then `lat` cycles of delay for the data; credits travel back with the
// same delay. All three are runtime inputs.
module tpu_link_model #(parameter W = 16, parameter MAXLAT = 64) (
  input wire clk, input wire rst_n,
  input wire [15:0] bn, input wire [15:0] bd, input wire [15:0] lat,
  output wire tx_ready, input wire tx_valid, input wire [W*8-1:0] tx_data, input wire send_now,
  output wire rx_valid, output wire [W*8-1:0] rx_data,
  input wire credit_ret, output wire credit_seen);
  // rate accumulator (bn <= bd): +bn per cycle, -bd per beat; the remainder of a beat is carried (so e.g. 3/4 really is three beats in four cycles), idle time is not banked beyond bd-1
  reg [31:0] acc;
  assign tx_ready = (acc + bn >= bd);
  wire [31:0] cap = {16'd0, bd} - 32'd1;
  wire [31:0] acc_n = send_now ? acc + bn - bd : ((acc + bn > cap) ? cap : acc + bn);
  always @(posedge clk) acc <= !rst_n ? cap : acc_n;                 // an idle link starts ready
  reg [MAXLAT-1:0] vp, cp;
  reg [W*8-1:0] dp [0:MAXLAT-1];
  integer i;
  always @(posedge clk) begin
    vp <= !rst_n ? {MAXLAT{1'b0}} : {vp[MAXLAT-2:0], tx_valid};
    cp <= !rst_n ? {MAXLAT{1'b0}} : {cp[MAXLAT-2:0], credit_ret};
    dp[0] <= tx_data;
    for (i = 1; i < MAXLAT; i = i + 1) dp[i] <= dp[i-1];
  end
  assign rx_valid = (lat == 0) ? tx_valid : vp[lat - 1];
  assign rx_data = (lat == 0) ? tx_data : dp[lat - 1];
  // a credit always takes at least one cycle (it is a registered pulse), plus the link delay
  reg cr1;
  always @(posedge clk) cr1 <= rst_n && ((lat == 0) ? credit_ret : cp[lat - 1]);
  assign credit_seen = cr1;
endmodule

module tpu_ring_fc #(parameter C = 4, parameter W = 16, parameter NBCL2 = 6, parameter FL2 = 6) (
  input  wire                       clk,
  input  wire                       rst_n,
  input  wire [C-1:0]               lwe,
  input  wire [$clog2(C)+NBCL2-1:0] laddr,
  input  wire [W*8-1:0]             ldata,
  input  wire [$clog2(C)+NBCL2-1:0] raddr,
  output wire [C*W*8-1:0]           rdata,
  input  wire                       start,
  input  wire [15:0]                nbc,
  input  wire                       rs_only,
  input  wire [C*16-1:0]            link_bn,          // per link k (node k -> node k+1)
  input  wire [C*16-1:0]            link_bd,
  input  wire [C*16-1:0]            link_lat,
  input  wire [15:0]                credit_limit,
  output wire [C-1:0]               done,
  output wire [C-1:0]               overflow
);
  wire [C-1:0] ov, iv, rdy, crd_out, crd_in;
  wire [C*W*8-1:0] od, id;
  genvar k;
  generate
    for (k = 0; k < C; k = k + 1) begin : g_node
      localparam PREV = (k + C - 1) % C;
      localparam NEXT = (k + 1) % C;
      tpu_ring_fc_node #(.C(C), .RANK(k), .W(W), .NBCL2(NBCL2), .FL2(FL2)) node (
        .clk(clk), .rst_n(rst_n), .lwe(lwe[k]), .laddr(laddr), .ldata(ldata), .raddr(raddr), .rdata(rdata[k*W*8 +: W*8]), .start(start), .nbc(nbc), .rs_only(rs_only), .done(done[k]),
        .rin_valid(iv[PREV]), .rin_data(id[PREV*W*8 +: W*8]), .credit_out(crd_out[k]), .credit_in(crd_in[k]), .credit_limit(credit_limit), .tx_ready(rdy[k]), .overflow(overflow[k]),
        .rout_valid(ov[k]), .rout_data(od[k*W*8 +: W*8]));
      tpu_link_model #(.W(W)) link (
        .clk(clk), .rst_n(rst_n), .bn(link_bn[k*16 +: 16]), .bd(link_bd[k*16 +: 16]), .lat(link_lat[k*16 +: 16]), .tx_ready(rdy[k]), .tx_valid(ov[k]), .tx_data(od[k*W*8 +: W*8]),
        .send_now(node.sending), .rx_valid(iv[k]), .rx_data(id[k*W*8 +: W*8]), .credit_ret(crd_out[NEXT]), .credit_seen(crd_in[k]));
    end
  endgenerate
endmodule
