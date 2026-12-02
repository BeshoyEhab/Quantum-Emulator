"""Phase 2 tests: running assembly programs end to end, plus statistical checks."""
import glob
import os
from collections import Counter

import numpy as np

from quantum_emulator.assembler import assemble
from quantum_emulator.emulator import Emulator, ExecutionError, run_source

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


def load(name):
    return open(os.path.join(EX, name), encoding="utf-8").read()


def shots(source, n, seed=123):
    program = assemble(source)
    seeds = np.random.SeedSequence(seed).spawn(n)
    return [Emulator(seed=s).run(program) for s in seeds]


def test_uniform_superposition_state():
    r = run_source("INITIALIZE R 2\nU TENSOR H H\nAPPLY U R")
    assert np.allclose(r.registers["R"].state, [0.5] * 4)
    assert np.allclose(r.registers["R"].probabilities(), 0.25)


def test_uniform_superposition_statistics():
    counts = Counter(r.bitstring("RES") for r in shots(load("01_uniform_superposition.qasm"), 2000))
    assert set(counts) == {"00", "01", "10", "11"}
    assert all(abs(c / 2000 - 0.25) < 0.04 for c in counts.values()), counts


def test_single_qubit_measurement_statistics():
    counts = Counter(r.bitstring("M") for r in shots("INITIALIZE R 1\nAPPLY H R\nMEASURE R M", 3000))
    assert abs(counts["0"] / 3000 - 0.5) < 0.04


def test_biased_measurement_matches_born_rule():
    src = "INITIALIZE R 1\nU1 CONCAT H R(pi/2)\nU2 CONCAT U1 H\nAPPLY U2 R\nMEASURE R M"
    r = run_source("INITIALIZE R 1\nU1 CONCAT H R(pi/3)\nU2 CONCAT U1 H\nAPPLY U2 R")
    p1 = r.registers["R"].probabilities()[1]
    assert np.isclose(p1, (1 - np.cos(np.pi / 3)) / 2)
    counts = Counter(x.bitstring("M") for x in shots(src.replace("pi/2", "pi/3"), 3000))
    assert abs(counts["1"] / 3000 - p1) < 0.04


def test_bell_state_is_entangled_and_correlated():
    r = run_source("INITIALIZE R 2\nU TENSOR H I2\nAPPLY U R\nAPPLY CNOT R")
    assert np.allclose(r.registers["R"].state, np.array([1, 0, 0, 1]) / np.sqrt(2))
    counts = Counter(x.bitstring("RES") for x in shots(load("03_bell_state.qasm"), 1000))
    assert set(counts) == {"00", "11"}
    assert abs(counts["00"] / 1000 - 0.5) < 0.06


def test_subregister_measurement_collapses_only_that_subspace():
    for r in shots(load("02_subregister_measurement.qasm"), 200):
        assert r.bitstring("RES") == r.bitstring("RES1") * 2
    r = run_source("INITIALIZE R 2\nU TENSOR H I2\nAPPLY U R\nSELECT S R 0 1\nMEASURE S M")
    probs = r.registers["R"].probabilities()
    assert np.isclose(probs.sum(), 1) and np.isclose(probs[[0, 2]].sum(), 1)


def test_ghz():
    counts = Counter(x.bitstring("RES") for x in shots(load("04_ghz.qasm"), 500))
    assert set(counts) == {"000", "111"}


def test_grover_finds_marked_state_every_time():
    assert {x.bitstring("RES") for x in shots(load("05_grover_2qubit.qasm"), 100)} == {"11"}


def test_teleportation_always_succeeds():
    results = shots(load("06_teleportation.qasm"), 300)
    assert {x.bitstring("CHECK") for x in results} == {"0"}
    assert {(x.bitstring("M0"), x.bitstring("M1")) for x in results} == {("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")}


def test_inverse_restores_state():
    r = run_source(load("07_inverse_uncompute.qasm"))
    assert np.allclose(r.registers["R"].state, [0, 0, 1, 0])


def test_repeat_until_success_terminates_with_target():
    for x in shots(load("08_repeat_until_success.qasm"), 50):
        assert x.bitstring("RES") == "10"


def test_toffoli_via_controlled_macro():
    r = run_source(load("09_toffoli_controlled.qasm"))
    assert r.bitstring("RES_A") == "111" and r.bitstring("RES_B") == "010"
    for a in range(8):
        bits = f"{a:03b}"
        out = run_source(f"TOF CONTROLLED CNOT\nINITIALIZE R [{bits}]\nAPPLY TOF R\nMEASURE R M").bitstring("M")
        assert out == (bits[:2] + str(int(bits[2]) ^ (bits[0] == "1" and bits[1] == "1")))


def test_concat_order_first_operand_runs_first():
    r = run_source("U CONCAT X H\nINITIALIZE R 1\nAPPLY U R")
    assert np.allclose(r.registers["R"].state, np.array([1, -1]) / np.sqrt(2))


def test_tensor_order_first_operand_acts_on_first_qubit():
    r = run_source("INITIALIZE R 2\nU TENSOR X I2\nAPPLY U R")
    assert np.allclose(r.registers["R"].state, [0, 0, 1, 0])


def test_controlled_gate_and_phase():
    r = run_source("INITIALIZE R [11]\nCZ2 CONTROLLED Z\nAPPLY CZ2 R")
    assert np.allclose(r.registers["R"].state, [0, 0, 0, -1])
    r = run_source("INITIALIZE R 1\nAPPLY X R\nAPPLY R(pi/2) R")
    assert np.allclose(r.registers["R"].state, [0, 1j])


def test_nested_subregisters_and_tiling():
    r = run_source("INITIALIZE R1 8\nSELECT S R1 2 4\nSELECT S2 S 0 2\nAPPLY X S2")
    expected = np.zeros(256); expected[0b00110000] = 1
    assert np.allclose(r.registers["R1"].state, expected)
    r = run_source("INITIALIZE R 3\nAPPLY X R")
    assert np.allclose(r.registers["R"].state[7], 1)


def test_reinitialize_with_pattern():
    r = run_source("INITIALIZE R1\nINITIALIZE R1 [00001111]")
    assert r.registers["R1"].n_qubits == 8 and np.isclose(r.registers["R1"].state[0b00001111], 1)


def test_if_then_else():
    for outcome in ("0", "1"):
        src = f"INITIALIZE R [{outcome}]\nMEASURE R A\nINITIALIZE T 1\nIF (A == [1]) THEN APPLY X T ELSE APPLY Z T\nMEASURE T B"
        assert run_source(src).bitstring("B") == outcome


def test_norm_stays_one_after_long_random_circuit():
    rng = np.random.default_rng(0)
    lines = ["INITIALIZE R 6", "SELECT A R 0 2", "SELECT B R 2 2", "SELECT C R 4 2"]
    for _ in range(60):
        lines.append(f"APPLY {rng.choice(['H','X','Y','Z','S','T','CNOT','CZ','SWAP'])} {rng.choice(['A','B','C','R'])}")
        lines.append(f"APPLY R({rng.uniform(0, 6.28):.3f}) {rng.choice(['A','B','C'])}")
    r = run_source("\n".join(lines))
    assert np.isclose(r.registers["R"].norm, 1.0)


def test_seed_reproducibility():
    prog = load("01_uniform_superposition.qasm")
    assert run_source(prog, seed=5).bitstring("RES") == run_source(prog, seed=5).bitstring("RES")


def test_runtime_guards():
    src = "INITIALIZE R 1\nMEASURE R A\nWHILE (A == [0]) {\n  MEASURE R A\n}"
    try:
        Emulator(max_loop=50).run(assemble(src))
    except ExecutionError as exc:
        assert "iterations" in str(exc)
    else:
        raise AssertionError("infinite loop was not stopped")


def test_larger_register_runs_fast():
    r = run_source("INITIALIZE R 16\nAPPLY H R\nMEASURE R M")
    assert len(r.bitstring("M")) == 16


def test_basic_gates_example():
    assert {x.bitstring("BIT") for x in shots(load("11_basic_gates.qasm"), 20)} == {"0"}


def test_superdense_coding_sends_two_bits():
    assert {x.bitstring("MSG") for x in shots(load("12_superdense_coding.qasm"), 50)} == {"11"}
    base = load("12_superdense_coding.qasm")
    for message, gates in {"00": "", "01": "APPLY X A", "10": "APPLY Z A", "11": "APPLY X A\nAPPLY Z A"}.items():
        src = base.replace("APPLY X A\nAPPLY Z A", gates)
        assert run_source(src, seed=1).bitstring("MSG") == message, message


def test_deutsch_jozsa_distinguishes_constant_from_balanced():
    assert run_source(load("13_deutsch_jozsa.qasm")).bitstring("VERDICT") == "1"
    constant = load("13_deutsch_jozsa.qasm").replace("APPLY CNOT R", "")
    assert run_source(constant).bitstring("VERDICT") == "0"


def test_bernstein_vazirani_finds_secret():
    assert {x.bitstring("SECRET") for x in shots(load("14_bernstein_vazirani.qasm"), 50)} == {"11"}


def test_qft_matches_the_dft_matrix():
    for j in range(4):
        src = load("15_qft_2qubit.qasm").replace("[01]", f"[{j:02b}]")
        state = run_source(src).registers["R"].state
        expected = np.array([1j ** (j * k) for k in range(4)]) / 2
        assert np.allclose(state, expected), j


def test_quantum_dice_is_uniform():
    counts = Counter(x.bitstring("ROLL") for x in shots(load("16_quantum_dice.qasm"), 1600))
    assert len(counts) == 8 and all(abs(c / 1600 - 1 / 8) < 0.04 for c in counts.values())


def test_interference_example():
    for x in shots(load("17_interference.qasm"), 20):
        assert x.bitstring("RES_A") == "0" and x.bitstring("RES_B") == "1"


def test_tiling_equals_explicit_tensor_product():
    from quantum_emulator import gates
    hhh = gates.tensor(gates.tensor(gates.H, gates.H), gates.H)
    assert np.allclose(run_source("INITIALIZE R 3\nAPPLY H R").registers["R"].state, hhh[:, 0])
    init = np.zeros(16, complex); init[0b1010] = 1
    h4 = gates.tensor(gates.tensor(gates.H, gates.H), gates.tensor(gates.H, gates.H))
    expected = gates.tensor(gates.CNOT, gates.CNOT) @ (h4 @ init)
    got = run_source("INITIALIZE R [1010]\nAPPLY H R\nAPPLY CNOT R").registers["R"].state
    assert np.allclose(got, expected)


def test_lowercase_and_short_forms():
    lower = "init r 2\nu tensor h i2\napply u r\napply cnot r\napply r(pi/2) r\nmeas r res\nstate r"
    upper = "INITIALIZE r 2\nU TENSOR H I2\nAPPLY U r\nAPPLY CNOT r\nAPPLY R(pi/2) r\nMEASURE r RES\nDUMP r"
    low, up = run_source(lower, seed=3), run_source(upper, seed=3)
    assert low.bitstring("res") == up.bitstring("RES") and low.bitstring("res") in ("00", "11")
    r = run_source("initialize q 1\nsel s q 0 1\napply x s")
    assert np.allclose(r.registers["q"].state, [0, 1])
