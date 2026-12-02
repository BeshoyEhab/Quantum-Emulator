"""Regression tests for the problems found in the code review (see docs/design-notes.md)."""
import time

import numpy as np

from quantum_emulator import gates
from quantum_emulator.assembler import AssemblyError, assemble
from quantum_emulator.classical import ClassicalRegister
from quantum_emulator.emulator import ExecutionError, run_source
from quantum_emulator.registers import MAX_QUBITS, QVector, SubRegister, _check_indices, _measure_indices


def raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    return False


def test_collapse_renormalises_a_drifted_state():
    drifted = np.array([0.6, 0, 0, 0.8], dtype=complex) * 1.001
    for seed in range(10):
        new_state, _ = _measure_indices(drifted, 2, [0], np.random.default_rng(seed))
        assert np.isclose(np.linalg.norm(new_state), 1.0)


def test_collapse_probabilities_unchanged_by_the_fix():
    q_results = []
    for seed in range(2000):
        q = QVector([0], rng=np.random.default_rng(seed))
        q.apply_gate(gates.H, 0)
        q_results.append(q.measure()[0])
    assert abs(np.mean(q_results) - 0.5) < 0.04


def test_register_size_guard():
    assert raises(ValueError, QVector, [0] * (MAX_QUBITS + 1))
    QVector([0] * 3)


def test_unitarity_is_still_checked_by_default():
    q = QVector([1])
    assert raises(ValueError, q.apply_gate, np.array([[1, 1], [0, 1]]), 0)
    assert raises(ValueError, q.apply_gate, np.eye(4), 0)
    q.apply_multi_gate(np.array([[1, 1], [0, 1]]), [0], validate=False)
    assert not np.isclose(q.norm, 1.0)


def test_big_gate_application_is_fast_without_revalidation():
    q = QVector([0] * 12)
    big = gates.identity(1024)
    start = time.time()
    q.apply_multi_gate(big, list(range(10)), validate=False)
    assert time.time() - start < 0.1


def test_check_indices_helper():
    assert _check_indices(range(3), 3) == [0, 1, 2]
    assert raises(ValueError, _check_indices, [], 3)
    assert raises(ValueError, _check_indices, [1, 1], 3)
    assert raises(IndexError, _check_indices, [3], 3)
    assert raises(IndexError, _check_indices, [-1], 3)


def test_subregister_forwards_and_validates():
    q = QVector([0, 0, 0, 0])
    s = q.select(1, 2).select(1, 1)
    s.apply_gate(gates.X, 0)
    assert np.isclose(q.state[0b0010], 1)
    assert raises(IndexError, s.apply_multi_gate, gates.X, [1])
    assert raises(ValueError, q.select(0, 2).apply_multi_gate, gates.CNOT, [0, 0])


def test_str_is_readable():
    q = QVector([0, 0])
    q.apply_multi_gate(gates.H, [0])
    assert str(q) == "0.707|00> + 0.707|10>"


def test_builtin_gates_are_read_only():
    for name, gate in gates.BUILTIN_GATES.items():
        assert raises(ValueError, gate.__setitem__, (0, 0), 5), name
    assert np.isclose(gates.H[0, 0], 1 / np.sqrt(2))


def test_identity_size_checked_before_allocating():
    start = time.time()
    assert raises(ValueError, gates.identity, 3)
    assert raises(ValueError, gates.identity, 1)
    gates.identity(1024)
    assert time.time() - start < 0.5
    assert raises(ValueError, gates.identity, 2**40 + 1)


def test_gate_matrices_are_unitary_and_correct():
    for name, gate in gates.BUILTIN_GATES.items():
        assert gates.is_unitary(gate), name
    assert np.allclose(gates.T @ gates.T, gates.S)
    assert np.allclose(gates.S @ gates.S, gates.Z)
    assert np.allclose(gates.H @ gates.X @ gates.H, gates.Z)
    assert np.allclose(gates.R(np.pi / 2), gates.S) and np.allclose(gates.R(np.pi), gates.Z)
    assert np.allclose(gates.controlled(gates.X), gates.CNOT)
    assert np.allclose(gates.inverse(gates.S) @ gates.S, np.eye(2))
    assert raises(ValueError, gates.controlled, np.array([[1, 1], [0, 1]]))


def test_classical_register_rejects_non_bits():
    assert raises(ValueError, ClassicalRegister, [1.5])
    assert raises(ValueError, ClassicalRegister, [2])
    assert raises(ValueError, ClassicalRegister, [True])
    c = ClassicalRegister(2)
    assert str(c) == "__"
    c.write([0, 1], [1, 0])
    assert c.read() == [1, 0] and str(c) == "10"
    assert raises(ValueError, c.write, [0], [1.0])
    assert raises(IndexError, c.read, [5])
    assert c.read() is not c.bits


def test_assembler_rejects_gigantic_identity_operands():
    try:
        assemble("INITIALIZE R 20\nAPPLY I1048576 R")
    except AssemblyError as exc:
        assert "too large" in exc.errors[0].message
    else:
        raise AssertionError("accepted an absurd identity size")
    assemble("INITIALIZE R 10\nAPPLY I1024 R")


def test_variable_from_a_branch_that_did_not_run_gives_a_clean_error():
    src = "INITIALIZE R 1\nMEASURE R A\nIF (A == [1]) THEN MEASURE R B\nIF (B == [1]) THEN APPLY X R"
    try:
        run_source(src)
    except ExecutionError as exc:
        assert "not defined at this point" in str(exc) and exc.line == 4
    else:
        raise AssertionError("expected an ExecutionError")


def test_runtime_errors_carry_the_line_number():
    try:
        run_source("INITIALIZE A 2\nINITIALIZE BIG 28", max_qubits=30)
    except ExecutionError as exc:
        assert exc.line == 2 and "too large" in str(exc)
    else:
        raise AssertionError("expected an ExecutionError")
