"""Phase 1 tests: parsing and validation (valid programs and every kind of error)."""
import glob
import os

import numpy as np

from quantum_emulator.assembler import AssemblyError, assemble, eval_angle

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples", "*.qasm")


def errors_of(src, **kw):
    try:
        assemble(src, **kw)
    except AssemblyError as exc:
        return exc.errors
    raise AssertionError("program was accepted but should have been rejected:\n" + src)


def expect_error(src, fragment, line=None, **kw):
    errs = errors_of(src, **kw)
    assert any(fragment in e.message and (line is None or e.line == line) for e in errs), \
        f"expected {fragment!r} (line {line}) in {[str(e) for e in errs]}"


def test_all_examples_assemble():
    files = glob.glob(EXAMPLES)
    assert len(files) >= 17
    for f in files:
        assemble(open(f, encoding="utf-8").read())


def test_comments_blank_lines_and_case_insensitive_keywords():
    p = assemble("// c\n\n  initialize R 2   # trailing\nApply H R\n")
    assert len(p.instructions) == 2


def test_default_register_is_8_qubits():
    assert assemble("INITIALIZE R1").instructions[0].size is None


def test_angle_expressions():
    assert np.isclose(eval_angle("pi/4"), np.pi / 4)
    assert np.isclose(eval_angle("3*pi/2"), 1.5 * np.pi)
    assert np.isclose(eval_angle("-π"), -np.pi)
    for bad in ["", "pi/", "__import__('os')", "foo", "1/0"]:
        try:
            eval_angle(bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad!r} should be rejected")


def test_invalid_instruction():
    expect_error("HADAMARD R", "unknown instruction", 1)


def test_missing_and_extra_operands():
    expect_error("INITIALIZE R 2\nMEASURE R", "missing operand", 2)
    expect_error("INITIALIZE R 2\nAPPLY H R extra", "extra operand", 2)
    expect_error("INITIALIZE R 2\nSELECT S R 0", "missing operand", 2)
    expect_error("U TENSOR H", "missing operand", 1)


def test_invalid_qubit_indices():
    expect_error("INITIALIZE R 2\nSELECT S R 1 2", "invalid qubit indices", 2)
    expect_error("INITIALIZE R 2\nSELECT S R 5 1", "invalid qubit indices", 2)
    expect_error("INITIALIZE R 2\nSELECT S R 0 0", "NUMQUBITS", 2)
    expect_error("INITIALIZE R 4\nSELECT S R 1 3\nSELECT T S 2 2", "invalid qubit indices", 3)


def test_unknown_names():
    expect_error("APPLY H R", "unknown register", 1)
    expect_error("INITIALIZE R 1\nAPPLY FOO R", "unknown matrix", 2)
    expect_error("INITIALIZE R 1\nAPPLY I3 R", "not a valid identity size", 2)
    expect_error("IF (X == [1]) THEN INITIALIZE R 1", "unknown result variable", 1)


def test_dimension_mismatch():
    expect_error("INITIALIZE R 1\nAPPLY CNOT R", "dimension mismatch", 2)
    expect_error("INITIALIZE R 3\nAPPLY CNOT R", "dimension mismatch", 2)
    expect_error("INITIALIZE R 2\nA CONCAT H CNOT", "different numbers of qubits", 2)
    assemble("INITIALIZE R 4\nAPPLY CNOT R\nAPPLY H R")


def test_bad_literals():
    expect_error("INITIALIZE R [012]", "invalid bit pattern", 1)
    expect_error("INITIALIZE R []", "invalid bit pattern", 1)
    expect_error("INITIALIZE R abc", "expects a size", 1)
    expect_error("INITIALIZE R 0", "at least 1", 1)
    expect_error("INITIALIZE R 2\nAPPLY R(pi/ R", "malformed", 2)
    expect_error("INITIALIZE R 2\nAPPLY Q(1) R", "unknown parameterised gate", 2)


def test_limits():
    expect_error("INITIALIZE R 40", "exceeds the emulator limit", 1)
    assemble("INITIALIZE R 25", max_qubits=30)
    expect_error("A TENSOR H H\nB TENSOR A A\nC TENSOR B B\nD TENSOR C C\nE TENSOR D D", "too large", 4)


def test_reserved_and_builtin_names():
    expect_error("H TENSOR X X", "built-in", 1)
    expect_error("INITIALIZE APPLY 2", "reserved word", 1)


def test_registers_and_gates_have_separate_namespaces():
    assemble("INITIALIZE R1 8\nSELECT S R1 2 4\nAPPLY S S\nAPPLY R(pi) S")


def test_subregister_rules():
    expect_error("INITIALIZE R 2\nSELECT R R 0 1", "cannot be overwritten", 2)
    expect_error("INITIALIZE R 2\nSELECT S R 0 1\nINITIALIZE S 2", "subregister", 3)
    expect_error("INITIALIZE R 2\nSELECT S R 0 1\nINITIALIZE R 3\nAPPLY X S", "unknown register", 4)


def test_conditions():
    expect_error("INITIALIZE R 2\nMEASURE R A\nIF (A == [1]) THEN APPLY X R", "cannot compare", 3)
    expect_error("INITIALIZE R 2\nMEASURE R A\nIF (A = [10]) THEN APPLY X R", "", 3)
    expect_error("INITIALIZE R 2\nMEASURE R A\nIF (A == [10]) APPLY X R", "THEN", 3)


def test_blocks():
    expect_error("INITIALIZE R 1\nMEASURE R A\nWHILE (A != [1]) {\n APPLY X R", "missing closing", None)
    expect_error("INITIALIZE R 1\n}", "unmatched", 2)
    expect_error("INITIALIZE R 1\nMEASURE R A\nWHILE (A != [1]) APPLY X R", "body", 3)
    p = assemble("INITIALIZE R 1\nMEASURE R A\nIF (A == [0]) THEN {\n APPLY X R\n APPLY H R\n} ELSE {\n APPLY Z R\n}")
    node = p.instructions[-1]
    assert len(node.then_body) == 2 and len(node.else_body) == 1


def test_all_errors_reported_in_one_pass():
    errs = errors_of("FOO\nINITIALIZE R 2\nAPPLY H Q\nSELECT S R 9 9\nMEASURE R")
    assert [e.line for e in errs] == [1, 3, 4, 5]


def test_lowercase_names_are_checked_like_uppercase():
    expect_error("init r 1\napply cnot r", "dimension mismatch", 2)
    expect_error("init r 1\napply foo r", "unknown matrix", 2)
    expect_error("h tensor x x", "built-in", 1)
    assemble("init r 2\nu1 tensor h i2\napply u1 r")
