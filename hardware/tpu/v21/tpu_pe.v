// v18 PE: v17 with the weight-select mux taken OUT of the multiplier path. The activation (a_out) and the active weight (w, loaded from the shadow when the swap tag passes) are updated by the
// same clock edge, and the multiplier reads those two registers in the next cycle. No extra flip-flops; array latency +1 against v17. The swap schedule (hence the weight-write hazard rule) is unchanged.
// v17 PE: the 8x8 multiply is split over two stages. Stage 1 registers two partial products, a * w[3:0] (w low nibble, unsigned) and a * w[7:4] (high nibble, signed); stage 2 adds them
// (only the upper 12 bits need an adder). a * w = 16 * (a * w_hi) + a * w_lo exactly. Array latency +1 against v4..v14.
// v4 PE: v3's PE with the product registered (prod_r) so the multiplier and the 32-bit accumulate add sit in separate pipeline stages (array latency +1).
// v2 PE: active weight `w` plus shadow weight `ws`. A shadow write enable `wl` and a swap tag `swap` travel along the row with the activation wavefront,
// so a new tile can be loaded and activated without stopping the array: PE(i,j) swaps at the exact cycle the first activation of the new tile reaches it.
// v7: no reset on the pure data-path flops (a_out, prod_r, p_out): their values only matter when qualified by the control tags (wl, swap, valid), which ARE reset.
//     This removes the rst_n fanout that dominated the post-route slow-corner path of v5 (see results/tpu/v5_array_n8_flow_14ns.json).
// v5: partial sums inside the array are only PW = 16 + clog2(N) bits wide (a sum of N signed 8x8 products cannot exceed that); the core widens to 32 bits for the cross-tile accumulators.
module tpu_pe #(parameter PW = 32) (
  input clk, input rst_n,
  input wl_in, input signed [7:0] wd_in, output reg wl_out,
  input swap_in, output reg swap_out,
  input signed [7:0] a_in, output reg signed [7:0] a_out,
  input signed [PW-1:0] p_in, output reg signed [PW-1:0] p_out);
  reg signed [7:0] w, ws;
  reg signed [12:0] pp_lo;           // a * {0, w[3:0]}   in [-1920, 1905]
  reg signed [11:0] pp_hi;           // a * w[7:4]        in [-1016, 1024]
  reg signed [15:0] prod_r;
  always @(posedge clk) begin
    if (wl_in) ws <= wd_in;
    if (swap_in) w <= ws;
    a_out <= a_in;
    pp_lo <= a_out * $signed({1'b0, w[3:0]}); pp_hi <= a_out * $signed(w[7:4]);
    prod_r <= {pp_hi + $signed({{3{pp_lo[12]}}, pp_lo[12:4]}), pp_lo[3:0]};
    p_out <= p_in + {{(PW-16){prod_r[15]}}, prod_r};
    wl_out <= wl_in && rst_n; swap_out <= swap_in && rst_n;
  end
endmodule
