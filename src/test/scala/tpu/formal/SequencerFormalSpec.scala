package tpu.formal

import chisel3._
import chisel3.util._
import chiseltest._
import chiseltest.formal._
import org.scalatest.flatspec.AnyFlatSpec

import ifaces._
import tpu.compute.control.Sequencer

/**
  * Formal harness around the Sequencer.
  *
  * The solver drives every input freely: the instruction, both ready signals
  * and tileDone. The assumes below restrict it to environments that behave
  * like the real decoder, data mover and accumulators; the asserts are the
  * Sequencer's specification.
  */
class SequencerProps(c: SAConfig, validDims: Boolean) extends Module {
  val dut = Module(new Sequencer(c))
  val io = IO(chiselTypeOf(dut.io))
  io <> dut.io

  // Busy cycles allowed in a row without any event (tileCmd or accCtrl
  // accepted, or a tileDone). Under the assumptions below a ready is low for
  // at most 1 cycle in a row and so is tileDone while a tile is in flight, so
  // an event comes at least every 2 cycles; 4 leaves some margin.
  val MaxGap = 4

  // The decoder only forwards MATMULs; the dims are kept small so that a whole
  // MATMUL fits in the bound.
  val rowBits = log2Ceil(c.rows)
  val colBits = log2Ceil(c.cols)
  when(io.instr.valid) {
    assume(io.instr.bits.op === Opcode.Matmul)
    assume(io.instr.bits.k <= 4.U && io.instr.bits.n <= 4.U)
    if (validDims) {
      assume(io.instr.bits.k =/= 0.U && io.instr.bits.k(rowBits - 1, 0) === 0.U)
      assume(io.instr.bits.n =/= 0.U && io.instr.bits.n(colBits - 1, 0) === 0.U)
    }
  }

  // Data mover and accumulators may stall, but never for 2 cycles in a row.
  def fairReady(ready: Bool): Unit = {
    val wasLow = RegNext(!ready, false.B)
    assume(ready || !wasLow)
  }
  fairReady(io.tileCmd.ready)
  fairReady(io.accCtrl.ready)

  // tileDone only for a tile whose two commands (tileCmd and accCtrl) were both
  // accepted and that is not done yet: the accumulators cannot finish a tile
  // they never received. At most 2 cycles of silence while a tile is in flight.
  val cmdTotal = RegInit(0.U(8.W))
  val accTotal = RegInit(0.U(8.W))
  val doneTotal = RegInit(0.U(8.W))
  cmdTotal := cmdTotal + io.tileCmd.fire.asUInt
  accTotal := accTotal + io.accCtrl.fire.asUInt
  doneTotal := doneTotal + io.tileDone.valid.asUInt
  val outstanding = Mux(cmdTotal < accTotal, cmdTotal, accTotal) - doneTotal
  assume(!io.tileDone.valid || outstanding =/= 0.U)
  val silent = RegNext(outstanding =/= 0.U && !io.tileDone.valid, false.B)
  assume(io.tileDone.valid || outstanding === 0.U || !silent)

  // a) Decoupled: a command offered and not taken is offered again, unchanged.
  when(past(io.tileCmd.valid && !io.tileCmd.ready)) {
    assert(io.tileCmd.valid, "tileCmd.valid dropped before fire")
    assert(stable(io.tileCmd.bits.asUInt), "tileCmd.bits changed before fire")
  }
  when(past(io.accCtrl.valid && !io.accCtrl.ready)) {
    assert(io.accCtrl.valid, "accCtrl.valid dropped before fire")
    assert(stable(io.accCtrl.bits.asUInt), "accCtrl.bits changed before fire")
  }

  // b) Every tile is issued exactly once: (k/rows)*(n/cols) commands of each kind.
  val kReg = RegInit(0.U(c.dimW.W))
  val nReg = RegInit(0.U(c.dimW.W))
  val cmdCount = RegInit(0.U(8.W))
  val accCount = RegInit(0.U(8.W))
  when(io.instr.fire) {
    kReg := io.instr.bits.k
    nReg := io.instr.bits.n
    cmdCount := 0.U
    accCount := 0.U
  }.otherwise {
    when(io.tileCmd.fire) { cmdCount := cmdCount + 1.U }
    when(io.accCtrl.fire) { accCount := accCount + 1.U }
  }
  // k, n <= 4 (assumed above), so 2-bit tile counts are enough: a 16-bit
  // multiplier would slow the solver down for nothing.
  val tiles = kReg(rowBits + 1, rowBits) * nReg(colBits + 1, colBits)
  when(fell(io.status.busy)) {
    assert(cmdCount === tiles, "wrong number of tileCmd")
    assert(accCount === tiles, "wrong number of accCtrl")
  }

  // c) Termination, split into two properties the solver can check at a small
  // bound (a direct "busy for less than N cycles" needs a bound larger than N,
  // and the solver time grows quickly with the bound):
  // c1) no more commands than tiles, so there are finitely many events;
  // c2) never more than MaxGap busy cycles without an event.
  // Together: every MATMUL finishes within about 3 * tiles * MaxGap cycles.
  when(io.status.busy) {
    assert(cmdCount <= tiles, "more tileCmd than tiles")
    assert(accCount <= tiles, "more accCtrl than tiles")
  }
  val event = io.tileCmd.fire || io.accCtrl.fire || io.tileDone.valid
  val gap = RegInit(0.U(3.W))
  gap := Mux(io.status.busy && !event, gap + 1.U, 0.U)
  assert(gap < MaxGap.U, "busy without progress")
}

class SequencerFormalSpec extends AnyFlatSpec with ChiselScalatestTester with Formal {

  behavior of "Sequencer (formal)"

  private val config = SAConfig(rows = 2, cols = 2, inDepth = 64, outDepth = 64, maxM = 4)
  private val bound = 12

  it should "hang when k or n is not a non-zero multiple of the array size" in {
    // Documents the contract: the Sequencer relies on its input, and the
    // solver finds the instruction that breaks it.
    val e = intercept[FailedBoundedCheckException] {
      verify(new SequencerProps(config, validDims = false), Seq(BoundedCheck(bound), WriteVcdAnnotation))
    }
    info(e.getMessage)
  }

  it should "follow the handshake, issue every tile once and terminate on valid instructions" in {
    verify(new SequencerProps(config, validDims = true), Seq(BoundedCheck(bound)))
  }
}
