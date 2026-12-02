"""Gates, registers, subregisters, measurement and classical bits (the library, no assembly language)."""
import numpy as np
import pytest

from quantum_emulator.classical import ClassicalRegister
from quantum_emulator.gates import CNOT, CZ, SWAP, H, I, R, S, T, X, Y, Z, controlled
from quantum_emulator.registers import QVector

SQRT_HALF = 1 / np.sqrt(2)


def one_hot(size, index):
    state = np.zeros(size, dtype=np.complex128)
    state[index] = 1
    return state


@pytest.mark.parametrize(
    "gate, start, expected",
    [
        (X, [0, 0, 0], one_hot(8, 0b100)),
        (Y, [0], [0, 1j]),
        (Z, [1], [0, -1]),
        (H, [0], [SQRT_HALF, SQRT_HALF]),
        (S, [1], [0, 1j]),
        (T, [1], [0, np.exp(1j * np.pi / 4)]),
        (R(np.pi / 3), [1], [0, np.exp(1j * np.pi / 3)]),
        (I, [1, 0], one_hot(4, 0b10)),
    ],
)
def test_single_qubit_gate_on_qubit_zero(gate, start, expected):
    reg = QVector(start)
    reg.apply_gate(gate, 0)
    assert np.allclose(reg.state, expected)


def test_new_register_is_the_requested_basis_state():
    reg = QVector([0, 1, 0])
    assert np.isclose(reg.norm, 1.0)
    assert np.allclose(reg.state, one_hot(8, 0b010))


@pytest.mark.parametrize(
    "gate, start, expected_index",
    [
        (CNOT, [1, 0], 0b11),
        (CNOT, [0, 1], 0b01),
        (SWAP, [1, 0], 0b01),
    ],
)
def test_two_qubit_gates_move_basis_states(gate, start, expected_index):
    reg = QVector(start)
    reg.apply_multi_gate(gate, [0, 1])
    assert np.allclose(reg.state, one_hot(4, expected_index))


def test_cz_flips_the_sign_of_11_only():
    reg = QVector([1, 1])
    reg.apply_multi_gate(CZ, [0, 1])
    assert np.allclose(reg.state, [0, 0, 0, -1])


def test_controlled_hadamard():
    reg = QVector([1, 0])
    reg.apply_multi_gate(controlled(H), [0, 1])
    assert np.allclose(reg.state, np.array([0, 0, 1, 1]) * SQRT_HALF)


def test_bell_state():
    reg = QVector([0, 0])
    reg.apply_gate(H, 0)
    reg.apply_multi_gate(CNOT, [0, 1])
    assert np.allclose(reg.state, np.array([1, 0, 0, 1]) * SQRT_HALF)


def test_gate_qubit_order_matters():
    reg = QVector([0, 1])
    reg.apply_multi_gate(CNOT, [1, 0])
    assert np.allclose(reg.state, one_hot(4, 0b11))


def test_non_unitary_gate_is_rejected():
    with pytest.raises(ValueError):
        QVector([0]).apply_gate(np.array([[1, 1], [0, 1]]), 0)


def test_subregister_gate_acts_on_the_right_parent_qubit():
    reg = QVector([0, 0, 0, 0])
    sub = reg.select(1, 2)
    sub.apply_gate(H, 0)
    expected = np.zeros(16, dtype=np.complex128)
    expected[0b0000] = expected[0b0100] = SQRT_HALF
    assert np.allclose(reg.state, expected)


def test_nested_subregister():
    reg = QVector([0] * 5)
    inner = reg.select(1, 3).select(1, 2)
    inner.apply_gate(X, 0)
    assert np.allclose(reg.state, one_hot(32, 0b00100))


def test_subregister_cnot():
    reg = QVector([1, 1, 0, 0])
    reg.select(1, 3).apply_multi_gate(CNOT, [0, 1])
    assert np.allclose(reg.state, one_hot(16, 0b1110))


def test_full_measurement_collapses_to_one_basis_state():
    reg = QVector([0, 0])
    reg.apply_gate(H, 0)
    bits = reg.measure()
    assert len(bits) == 2
    assert np.isclose(reg.norm, 1)
    assert np.count_nonzero(np.abs(reg.state) > 1e-10) == 1


def test_measuring_one_qubit_leaves_the_others_alone():
    reg = QVector([0, 0])
    reg.apply_gate(H, 0)
    assert reg.measure_qubits([0]) in ([0], [1])
    assert np.isclose(reg.norm, 1)
    assert all(f"{i:02b}"[1] == "0" for i in np.flatnonzero(np.abs(reg.state) > 1e-10))


def test_subregister_measurement_order_and_collapse():
    reg = QVector([0, 0, 0])
    reg.apply_gate(H, 1)
    assert reg.select(1, 2).measure() in ([0, 0], [1, 0])
    assert np.isclose(reg.norm, 1)


def test_measure_into_chosen_classical_bit():
    reg = QVector([0, 0])
    reg.apply_gate(H, 0)
    classical = ClassicalRegister(2, name="c")
    outcome = reg.measure_into([0], classical, [1])
    assert classical.read() == [None, outcome[0]]


def test_measure_into_reorders_bits():
    reg = QVector([1, 0, 1])
    classical = ClassicalRegister([0, 0, 0])
    assert reg.measure_into([2, 0], classical, [0, 2]) == [1, 1]
    assert classical.read() == [1, 0, 1]


def test_classical_write_rejects_duplicate_indices():
    with pytest.raises(ValueError):
        ClassicalRegister([0, 0, 0]).write([0, 0], [0, 1])
