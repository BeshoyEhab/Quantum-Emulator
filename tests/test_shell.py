"""Tests for the interactive shell and the state display."""
import contextlib
import io
from pathlib import Path

import numpy as np

from quantum_emulator.display import entangled_qubits, format_register, qubit_one_probabilities
from quantum_emulator.emulator import run_source
from quantum_emulator.cli import main
from quantum_emulator.shell import Shell, brace_depth

EXAMPLES = Path(__file__).parent.parent / "examples"


def feed(shell, *texts):
    """Give the shell some input; return everything it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        for text in texts:
            if text.startswith(":"):
                shell.command(text)
            else:
                shell.run_text(text)
    return out.getvalue()


def test_state_is_printed_after_every_step():
    shell = Shell(seed=1)
    out = feed(shell, "INITIALIZE R 2", "APPLY H R")
    assert out.count("P(qubit=1)") == 2
    assert "|00>" in out and "> APPLY H R" in out


def test_state_persists_between_lines():
    shell = Shell(seed=1)
    feed(shell, "INITIALIZE R 2", "U TENSOR H I2", "APPLY U R", "APPLY CNOT R")
    assert np.allclose(shell.emu.quantum_vars["R"].state, np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_bad_line_changes_nothing():
    shell = Shell(seed=1)
    feed(shell, "INITIALIZE R 2")
    before = shell.emu.quantum_vars["R"].state.copy()
    out = feed(shell, "APPLY H NOPE", "APPLY FOO R", "SELECT S R 1 5")
    assert out.count("error:") == 3
    assert np.allclose(shell.emu.quantum_vars["R"].state, before)
    assert "S" not in shell.checker.registers
    assert shell.history == ["INITIALIZE R 2"]


def test_multiline_block_and_brace_depth():
    assert brace_depth("WHILE (A == [0]) {") == 1
    assert brace_depth("WHILE (A == [0]) {\n X \n}") == 0
    assert brace_depth("{ // } in a comment") == 1
    shell = Shell(seed=3)
    feed(shell, "INITIALIZE R 1", "APPLY H R", "MEASURE R RES")
    feed(shell, "WHILE (RES != [1]) {\n  APPLY X R\n  MEASURE R RES\n}")
    assert shell.emu.classical_vars["RES"].read() == [1]


def test_commands():
    shell = Shell(seed=1)
    feed(shell, "INITIALIZE R 1", "APPLY H R", "MEASURE R RES")
    assert "RES =" in feed(shell, ":results")
    assert "|" in feed(shell, ":state")
    assert "unknown command" in feed(shell, ":bogus")
    assert "OFF" in feed(shell, ":steps off")
    assert feed(shell, "APPLY H R") == ""
    assert "DUMP R" in feed(shell, "DUMP R")
    feed(shell, ":reset")
    assert shell.emu.quantum_vars == {} and shell.history == []


def test_every_example_runs_in_the_shell():
    shell = Shell(seed=1, steps=False)
    out = feed(shell, ":examples")
    assert "bell_state" in out
    for number in range(1, 18):
        assert "error" not in feed(shell, f":example {number}"), number


def test_seed_makes_shell_reproducible():
    outcomes = []
    for _ in range(2):
        shell = Shell(steps=False)
        feed(shell, ":seed 9", "INITIALIZE R 4", "APPLY H R", "MEASURE R M")
        outcomes.append(shell.emu.classical_vars["M"].read())
    assert outcomes[0] == outcomes[1]


def test_entanglement_and_per_qubit_probabilities():
    bell = run_source("INITIALIZE R 2\nU TENSOR H I2\nAPPLY U R\nAPPLY CNOT R").registers["R"]
    assert entangled_qubits(bell) == [0, 1]
    assert np.allclose(qubit_one_probabilities(bell), [0.5, 0.5])
    product = run_source("INITIALIZE R 2\nAPPLY H R").registers["R"]
    assert entangled_qubits(product) == []
    before_measuring = "\n".join(l for l in (EXAMPLES / "04_ghz.qasm").read_text().splitlines() if "MEASURE" not in l)
    ghz = run_source(before_measuring).registers["R"]
    assert entangled_qubits(ghz) == [0, 1, 2]
    text = format_register(bell)
    assert "entangled:   q0, q1" in text


def test_file_mode_runs_and_reports_errors(capsys=None):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main([str(EXAMPLES / "03_bell_state.qasm"), "--seed", "1", "--steps"])
    assert code == 0 and "> MEASURE R" in out.getvalue()
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert main([str(EXAMPLES / "errors" / "bad_program.qasm")]) == 1
    assert "error(s)" in err.getvalue()


def test_state_command_any_time():
    shell = Shell(seed=1, steps=False)
    feed(shell, "INITIALIZE A 1", "INITIALIZE B 2", "SELECT S B 1 1", "APPLY H S")
    assert "A (1 qubit)" in feed(shell, ":state A") and "B (2" not in feed(shell, ":state A")
    everything = feed(shell, ":state")
    assert "A (1 qubit)" in everything and "B (2 qubits)" in everything
    sub = feed(shell, ":state S")
    assert "B (2 qubits)" in sub and "q1*=0.50" in sub
    assert "no register named 'NOPE'" in feed(shell, ":state NOPE")


def test_bare_state_typed_at_the_prompt():
    import builtins
    lines = iter(["INITIALIZE R 2", "state R", "STATE", "STATE ZZ", ":quit"])
    original = builtins.input
    builtins.input = lambda prompt="": next(lines)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            Shell(seed=1, steps=False).loop()
    finally:
        builtins.input = original
    text = out.getvalue()
    assert text.count("R (2 qubits)") == 2 and "no register named 'ZZ'" in text


def test_state_instruction_inside_programs():
    r = run_source("INITIALIZE R 1\nAPPLY H R\nSTATE R")
    assert "R (1 qubit)" in r.output[0]
