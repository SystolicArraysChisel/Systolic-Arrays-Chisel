package tpu.formal

import chisel3._
import chisel3.util._
import chiseltest._
import chiseltest.formal._
import org.scalatest.flatspec.AnyFlatSpec

import ifaces._
import tpu.io.{BoardConfig, CommandDecoder, HostProtocol}

/**
  * The decoder's guarantee: every MATMUL it forwards has sizes the sequencer
  * can tile. This is exactly what SequencerProps assumes with validDims =
  * true, so the two proofs together cover decoder + sequencer for any byte
  * stream on the UART (assume-guarantee reasoning).
  */
class DecoderProps(c: SAConfig, b: BoardConfig) extends Module {
  val dut = Module(new CommandDecoder(c, b))
  val io = IO(chiselTypeOf(dut.io))
  io <> dut.io

  when(io.instr.valid) {
    val k = io.instr.bits.k
    val n = io.instr.bits.n
    val m = io.instr.bits.m
    assert(k =/= 0.U && k(c.bankBits - 1, 0) === 0.U, "forwarded a k the sequencer cannot tile")
    assert(n =/= 0.U && n(c.bankBits - 1, 0) === 0.U, "forwarded an n the sequencer cannot tile")
    assert(m =/= 0.U && m <= c.maxM.U, "forwarded an m outside 1..maxM")
  }
}

class DecoderFormalSpec extends AnyFlatSpec with ChiselScalatestTester with Formal {

  behavior of "CommandDecoder (formal)"

  private val config = SAConfig(rows = 2, cols = 2, inDepth = 64, outDepth = 64, maxM = 4)
  // Small frameTimeout: a narrower timer, and the same behaviour.
  private val board = BoardConfig(clockHz = 400_000, baud = 100_000, frameTimeout = 200)

  // The first instr.valid comes after the opcode, the 22 header bytes, sExec and sInstr.
  private val bound = HostProtocol.Matmul.payloadBytes + 4

  it should "only forward MATMULs with sizes the sequencer can tile" in {
    verify(new DecoderProps(config, board), Seq(BoundedCheck(bound)))
  }
}
