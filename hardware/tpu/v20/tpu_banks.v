// v19 fan-out split modules (v20: the accumulator clears through the RAM's read register, so no control flip-flop fans out in front of the adder). Each is instantiated several times; keep_hierarchy stops synthesis from merging the identical flip-flops of the copies back into one.

// "a command is running" flag. All copies see the same inputs and are therefore always equal.
(* keep_hierarchy *) module tpu_runbit (
  input  wire clk,
  input  wire rst_n,
  input  wire cmd_valid,
  input  wire fin,
  output reg  run,
  output wire start                   // this cycle accepts a command
);
  assign start = cmd_valid && !run;
  always @(posedge clk) begin
    if (!rst_n) run <= 1'b0;
    else if (start) run <= 1'b1;
    else if (fin) run <= 1'b0;
  end
endmodule

// One byte lane of the activation buffer with its own read pointer. The pointer holds the address of the row the compute engine presents in the NEXT cycle, walking rows 0..m-1 of K tile 0,
// then of K tile 1, ... and wrapping after kt tiles. `adv` is high when the next cycle starts or continues a tile; between tiles the pointer rests on row 0 of the coming K tile.
(* keep_hierarchy *) module tpu_abank #(parameter W = 16, parameter MMAX = 64, parameter D = 512, parameter AW = 9, parameter MAW = 6, parameter KTW = 4) (
  input  wire           clk,
  input  wire           init,          // a command is accepted: rewind
  input  wire           init_m_is_one,
  input  wire           adv,
  input  wire           m_is_one,      // m_is_one, m_m2 (= m - 2) and kt_m1 (= kt - 1) are valid from two cycles after init; adv is never high that early
  input  wire [MAW:0]   m_m2,
  input  wire [KTW-1:0] kt_m1,
  input  wire           we,
  input  wire [AW-1:0]  waddr,
  input  wire [W-1:0]   wdata,
  output wire [W-1:0]   rdata
);
  reg [MAW:0]   p_row;
  reg [KTW-1:0] p_kt;
  reg [AW-1:0]  p_base, p_addr;
  reg           p_last;                // p_row == m - 1
  wire [AW-1:0] next_base = (p_kt == kt_m1) ? {AW{1'b0}} : p_base + MMAX[AW-1:0];
  always @(posedge clk) begin
    if (init) begin p_row <= 0; p_kt <= 0; p_base <= 0; p_addr <= 0; p_last <= init_m_is_one; end
    else if (adv) begin
      if (p_last) begin p_row <= 0; p_kt <= (p_kt == kt_m1) ? {KTW{1'b0}} : p_kt + 1'b1; p_base <= next_base; p_addr <= next_base; p_last <= m_is_one; end
      else begin p_row <= p_row + 1'b1; p_addr <= p_addr + 1'b1; p_last <= (p_row == m_m2); end
    end
  end
  tpu_ram #(.W(W), .D(D), .AW(AW)) ram (.clk(clk), .we(we), .waddr(waddr), .wdata(wdata), .raddr(p_addr), .rclr(1'b0), .rdata(rdata));
endmodule

// C columns of the pipelined accumulator with their own copies of the stage-2 control flip-flops. Stage 1 registers the array output and reads the accumulator row; stage 2 adds and writes it back.
(* keep_hierarchy *) module tpu_accbank #(parameter C = 4, parameter D = 64, parameter AW = 6) (
  input  wire            clk,
  input  wire            f_in,         // first tile of a group: the old row is ignored
  input  wire            we_in,        // not the last tile of a group: write the sum back
  input  wire [AW-1:0]   addr_in,
  input  wire [C*32-1:0] y_in,
  output reg  [C*32-1:0] sum
);
  reg            s1_we;
  reg [AW-1:0]   s1_addr;
  reg [C*32-1:0] s1_y;
  always @(posedge clk) begin s1_we <= we_in; s1_addr <= addr_in; s1_y <= y_in; end
  wire [C*32-1:0] old;
  integer c;
  always @* begin
    sum = {C*32{1'b0}};
    for (c = 0; c < C; c = c + 1) sum[c*32 +: 32] = old[c*32 +: 32] + s1_y[c*32 +: 32];
  end
  tpu_ram #(.W(C * 32), .D(D), .AW(AW)) ram (.clk(clk), .we(s1_we), .waddr(s1_addr), .wdata(sum), .raddr(addr_in), .rclr(f_in), .rdata(old));
endmodule
