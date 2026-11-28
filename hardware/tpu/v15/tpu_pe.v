// v15 PE: v7's PE with TWO shadow weight banks (docs/NEXT_C1_MULTIROW.md). A shadow write carries its bank bit (`wb`), and the swap tag carries the bank to activate (`sb`); both travel along
// the row with the activation wavefront. With several rows written per cycle a single shadow register cannot be refilled early enough; two banks double each PE's write window.
module tpu_pe #(parameter PW = 32) (
  input clk, input rst_n,
  input wl_in, input wb_in, input signed [7:0] wd_in, output reg wl_out, output reg wb_out,
  input swap_in, input sb_in, output reg swap_out, output reg sb_out,
  input signed [7:0] a_in, output reg signed [7:0] a_out,
  input signed [PW-1:0] p_in, output reg signed [PW-1:0] p_out);
  reg signed [7:0] w, ws0, ws1;
  reg signed [15:0] prod_r;
  wire signed [7:0] ws_sel = sb_in ? ws1 : ws0;
  wire signed [7:0] w_eff = swap_in ? ws_sel : w;
  always @(posedge clk) begin
    if (wl_in && !wb_in) ws0 <= wd_in;
    if (wl_in &&  wb_in) ws1 <= wd_in;
    if (swap_in) w <= ws_sel;
    a_out <= a_in; prod_r <= a_in * w_eff; p_out <= p_in + {{(PW-16){prod_r[15]}}, prod_r};
    wl_out <= wl_in && rst_n; swap_out <= swap_in && rst_n; wb_out <= wb_in; sb_out <= sb_in;
  end
endmodule
