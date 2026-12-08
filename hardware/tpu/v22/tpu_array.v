// v22 array: v15's multi-row array with 2-bit weight digits: one N-byte beat carries R = 4 rows, written into NB shadow banks per PE (docs/NEXT_H_TERNARY.md). The CORE guarantees the write rule.
// v2 N x N systolic array, shadow-weight (double-buffered) version. Shadow rows are written in ascending row order, one row per cycle (`wload`, `wl_idx`, `w_row`);
// byte j of the row is delayed j cycles (column skew) and the row-select travels along the row, so the shadow write of PE(i,j) happens at ts+i+j, after that PE's swap
// for the previous tile (t0+i+j, t0 < ts) and before the swap for the next one. `a_first` marks the first activation row of a tile and triggers the swap.
module tpu_array #(parameter N = 16, parameter R = 4, parameter NB = 4, parameter BW = 2) (      // R weight rows per beat (R divides N)
  input  wire               clk,
  input  wire               rst_n,
  input  wire               wload,
  input  wire [15:0]        wl_idx,             // row GROUP: rows wl_idx*R .. wl_idx*R+R-1
  input  wire [BW-1:0]      wl_bank,            // shadow bank this beat is written to
  input  wire [BW-1:0]      a_bank,             // shadow bank the tile starting now (a_first) activates
  input  wire               a_unsigned,         // digit reading of that tile
  input  wire [R*N*2-1:0]   w_row,              // R rows of N 2-bit digits, row 0 of the group in the least significant 2N bits
  input  wire [N*8-1:0]     a_vec,
  input  wire               a_valid,
  input  wire               a_first,
  output wire [N*32-1:0]    y_vec,
  output wire               y_valid
);
  // local registered copy of the reset: the array's control flops use rst_q so the external reset drives a single flop (short reset path)
  reg rst_q;
  always @(posedge clk) rst_q <= rst_n;
  localparam LAT = 2 * N;       // v3's 2N-1 plus the product register
  localparam PW = 10 + $clog2(N);  // exact width of a sum of N products in -384..381
  genvar i, j;
  // input skew for activation + swap tag
  wire signed [7:0] a_skew [0:N-1];
  wire              s_skew [0:N-1];
  wire [BW:0]       b_skew [0:N-1];     // {unsigned, bank}
  generate
    for (i = 0; i < N; i = i + 1) begin : g_skew
      if (i == 0) begin : g0
        assign a_skew[i] = a_vec[7:0];
        assign s_skew[i] = a_first && a_valid;
        assign b_skew[i] = {a_unsigned, a_bank};
      end else begin : gd
        reg [BW:0]       bk [0:i-1];
        integer k2;
        always @(posedge clk) begin bk[0] <= {a_unsigned, a_bank}; for (k2 = 1; k2 < i; k2 = k2 + 1) bk[k2] <= bk[k2-1]; end
        assign b_skew[i] = bk[i-1];
        reg signed [7:0] d [0:i-1];
        reg              s [0:i-1];
        integer k;
        always @(posedge clk) begin
          d[0] <= a_vec[i*8 +: 8]; s[0] <= a_first && a_valid;
          for (k = 1; k < i; k = k + 1) begin d[k] <= d[k-1]; s[k] <= s[k-1]; end
          if (!rst_q) for (k = 0; k < i; k = k + 1) s[k] <= 1'b0;
        end
        assign a_skew[i] = d[i-1];
        assign s_skew[i] = s[i-1];
      end
    end
  endgenerate
  // shadow data column skew: column j delayed j cycles, for each of the R row lanes of a beat; the bank bit is delayed with column 0 and then travels with the write enable
  wire [1:0] wd_col [0:R-1][0:N-1];
  genvar r;
  generate
    for (r = 0; r < R; r = r + 1) begin : g_lane
      for (j = 0; j < N; j = j + 1) begin : g_wskew
        if (j == 0) begin : w0
          assign wd_col[r][j] = w_row[r*N*2 +: 2];
        end else begin : wd
          reg [1:0] d [0:j-1];
          integer k;
          always @(posedge clk) begin
            d[0] <= w_row[r*N*2 + j*2 +: 2];
            for (k = 1; k < j; k = k + 1) d[k] <= d[k-1];
          end
          assign wd_col[r][j] = d[j-1];
        end
      end
    end
  endgenerate
  // PE grid
  wire signed [7:0]  a_w [0:N-1][0:N];
  wire               l_w [0:N-1][0:N];
  wire               s_w [0:N-1][0:N];
  wire [BW-1:0]      wb_w [0:N-1][0:N];
  wire [BW-1:0]      sb_w [0:N-1][0:N];
  wire               u_w [0:N-1][0:N];
  wire signed [PW-1:0] p_w [0:N][0:N-1];
  generate
    for (i = 0; i < N; i = i + 1) begin : g_row
      assign a_w[i][0] = a_skew[i];
      assign s_w[i][0] = s_skew[i];
      assign l_w[i][0] = wload && (wl_idx == i / R);
      assign wb_w[i][0] = wl_bank;
      assign sb_w[i][0] = b_skew[i][BW-1:0];
      assign u_w[i][0] = b_skew[i][BW];
      for (j = 0; j < N; j = j + 1) begin : g_col
        if (i == 0) begin : top
          assign p_w[0][j] = {PW{1'b0}};
        end
        tpu_pe #(.PW(PW), .NB(NB), .BW(BW)) pe (.clk(clk), .rst_n(rst_q), .wl_in(l_w[i][j]), .wb_in(wb_w[i][j]), .wd_in(wd_col[i % R][j]), .wl_out(l_w[i][j+1]), .wb_out(wb_w[i][j+1]),
                   .sb_in(sb_w[i][j]), .sb_out(sb_w[i][j+1]), .u_in(u_w[i][j]), .u_out(u_w[i][j+1]),
                   .swap_in(s_w[i][j]), .swap_out(s_w[i][j+1]), .a_in(a_w[i][j]), .a_out(a_w[i][j+1]), .p_in(p_w[i][j]), .p_out(p_w[i+1][j]));
      end
    end
  endgenerate
  // output de-skew
  generate
    for (j = 0; j < N; j = j + 1) begin : g_out
      if (j == N - 1) begin : e0
        assign y_vec[j*32 +: 32] = {{(32-PW){p_w[N][j][PW-1]}}, p_w[N][j]};
      end else begin : ed
        reg signed [PW-1:0] d [0:N-2-j];
        integer k;
        always @(posedge clk) begin
          d[0] <= p_w[N][j];
          for (k = 1; k <= N - 2 - j; k = k + 1) d[k] <= d[k-1];
        end
        assign y_vec[j*32 +: 32] = {{(32-PW){d[N-2-j][PW-1]}}, d[N-2-j]};
      end
    end
  endgenerate
  reg [LAT-1:0] vp;
  always @(posedge clk) begin
    if (!rst_q) vp <= {LAT{1'b0}};
    else vp <= {vp[LAT-2:0], a_valid};
  end
  assign y_valid = vp[LAT-1];
endmodule
