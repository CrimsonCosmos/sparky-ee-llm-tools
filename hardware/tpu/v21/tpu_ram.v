// Synchronous 1-write / 1-read RAM, behavioural model: the address is sampled at the clock edge and the data is available during the following cycle. This is the contract of an SRAM macro with
// one write port and one read port; the physical flow may substitute a macro wrapper with the same module name and ports. Reading the address being written in the same cycle is not used by
// the core and is UNDEFINED in this contract. v20: `rclr`, sampled with the read address, makes that read return zero (the synchronous output-register clear of FPGA block RAMs). A macro
// without it needs a wrapper that registers rclr and masks the output, which puts the mask back in front of the user's logic.
module tpu_ram #(parameter W = 64, parameter D = 256, parameter AW = 8) (
  input  wire          clk,
  input  wire          we,
  input  wire [AW-1:0] waddr,
  input  wire [W-1:0]  wdata,
  input  wire [AW-1:0] raddr,
  input  wire          rclr,
  output reg  [W-1:0]  rdata
);
  reg [W-1:0] mem [0:D-1];
  always @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    rdata <= rclr ? {W{1'b0}} : (we && waddr == raddr) ? {W{1'bx}} : mem[raddr];
  end
endmodule
