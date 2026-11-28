// Synchronous 1-write / 1-read RAM, behavioural model: the address is sampled at the clock edge and the data is available during the following cycle. This is the contract of an SRAM macro with
// one write port and one read port; the physical flow may substitute a macro wrapper with the same module name and ports. Reading the address being written in the same cycle is not used by
// the core and is UNDEFINED in this contract.
module tpu_ram #(parameter W = 64, parameter D = 256, parameter AW = 8) (
  input  wire          clk,
  input  wire          we,
  input  wire [AW-1:0] waddr,
  input  wire [W-1:0]  wdata,
  input  wire [AW-1:0] raddr,
  output reg  [W-1:0]  rdata
);
  reg [W-1:0] mem [0:D-1];
  always @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    rdata <= (we && waddr == raddr) ? {W{1'bx}} : mem[raddr];
  end
endmodule
