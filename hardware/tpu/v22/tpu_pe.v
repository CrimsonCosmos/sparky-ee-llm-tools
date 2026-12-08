// v22 PE: the weight is a 2-bit digit, so there is no multiplier: the product is a select of a, +2a or -2a and one add (docs/NEXT_H_TERNARY.md). `u` (carried with the swap tag) says how the digit
// of the tile being activated is read: 0 = signed (-2..1; ternary weights -1,0,1 are 11,00,01), 1 = unsigned (0..3; lower digit planes of an int8 weight). NB shadow banks (v15 had two).
module tpu_pe #(parameter PW = 32, parameter NB = 4, parameter BW = 2) (
  input clk, input rst_n,
  input wl_in, input [BW-1:0] wb_in, input [1:0] wd_in, output reg wl_out, output reg [BW-1:0] wb_out,
  input swap_in, input [BW-1:0] sb_in, input u_in, output reg swap_out, output reg [BW-1:0] sb_out, output reg u_out,
  input signed [7:0] a_in, output reg signed [7:0] a_out,
  input signed [PW-1:0] p_in, output reg signed [PW-1:0] p_out);
  reg [1:0] w;
  reg       u;
  reg [1:0] ws [0:NB-1];
  reg signed [10:0] prod_r;                                   // -384..381
  wire [1:0] d_eff = swap_in ? ws[sb_in] : w;
  wire       u_eff = swap_in ? u_in : u;
  wire signed [10:0] a_x = {{3{a_in[7]}}, a_in};
  wire signed [10:0] t0 = d_eff[0] ? a_x : 11'sd0;
  wire signed [10:0] t1 = d_eff[1] ? (u_eff ? (a_x <<< 1) : -(a_x <<< 1)) : 11'sd0;
  always @(posedge clk) begin
    if (wl_in) ws[wb_in] <= wd_in;
    if (swap_in) begin w <= ws[sb_in]; u <= u_in; end
    a_out <= a_in; prod_r <= t0 + t1; p_out <= p_in + {{(PW-11){prod_r[10]}}, prod_r};
    wl_out <= wl_in && rst_n; swap_out <= swap_in && rst_n; wb_out <= wb_in; sb_out <= sb_in; u_out <= u_in;
  end
endmodule
