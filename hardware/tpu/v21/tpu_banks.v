// Modules instantiated several times (fan-out split, v19/v20); keep_hierarchy stops synthesis from merging the identical flip-flops of the copies back into one.

// One byte lane of the two-bank activation buffer with its own read pointer (v21). The pointer holds the address of the row the compute engine presents in the NEXT cycle. It walks rows 0..m-1
// of K tile 0, then of K tile 1, ... wrapping after kt tiles, nt times over (once per output column block), and then moves to the other command slot / buffer bank. Commands therefore need no
// "start" pulse: slots alternate strictly, and `adv` (the next cycle starts or continues a tile) is only high once the slot's limits have been registered.
(* keep_hierarchy *) module tpu_abank #(parameter W = 16, parameter MMAX = 64, parameter AW = 9, parameter MAW = 6, parameter KTW = 4) (
  input  wire               clk,
  input  wire               rst_n,
  input  wire               adv,
  input  wire [1:0]         m_is_one,     // per command slot
  input  wire [2*MAW+1:0]   m_m2,         // {slot 1, slot 0}: m - 2
  input  wire [2*KTW-1:0]   kt_m1,        // {slot 1, slot 0}: kt - 1
  input  wire [31:0]        nt_m1,        // {slot 1, slot 0}: nt - 1
  input  wire               we,
  input  wire               wbank,
  input  wire [AW-1:0]      waddr,
  input  wire [W-1:0]       wdata,
  output wire [W-1:0]       rdata
);
  reg           p_slot, p_first, p_last_r;
  reg [MAW:0]   p_row;
  reg [KTW-1:0] p_kt;
  reg [15:0]    p_nt;
  reg [AW-1:0]  p_base, p_addr;
  wire          p_last = p_first ? m_is_one[p_slot] : p_last_r;        // p_row == m - 1
  wire          kt_end = (p_kt == (p_slot ? kt_m1[2*KTW-1:KTW] : kt_m1[KTW-1:0]));
  wire          nt_end = (p_nt == (p_slot ? nt_m1[31:16] : nt_m1[15:0]));
  wire [AW-1:0] next_base = kt_end ? {AW{1'b0}} : p_base + MMAX[AW-1:0];
  always @(posedge clk) begin
    if (!rst_n) begin p_slot <= 1'b0; p_first <= 1'b1; p_last_r <= 1'b0; p_row <= 0; p_kt <= 0; p_nt <= 0; p_base <= 0; p_addr <= 0; end
    else if (adv) begin
      if (p_last) begin
        p_row <= 0; p_first <= 1'b1; p_kt <= kt_end ? {KTW{1'b0}} : p_kt + 1'b1; p_base <= next_base; p_addr <= next_base;
        if (kt_end) begin p_nt <= nt_end ? 16'd0 : p_nt + 16'd1; if (nt_end) p_slot <= !p_slot; end
      end else begin
        p_row <= p_row + 1'b1; p_first <= 1'b0; p_addr <= p_addr + 1'b1; p_last_r <= (p_row == (p_slot ? m_m2[2*MAW+1:MAW+1] : m_m2[MAW:0]));
      end
    end
  end
  tpu_ram #(.W(W), .D(2 << AW), .AW(AW + 1)) ram (.clk(clk), .we(we), .waddr({wbank, waddr}), .wdata(wdata), .raddr({p_slot, p_addr}), .rclr(1'b0), .rdata(rdata));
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
