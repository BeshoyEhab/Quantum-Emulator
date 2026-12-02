# Quantum assembler and emulator

A small quantum assembly language, and an emulator that runs it. It is written in plain Python with NumPy and follows chapter 7 of *Quantum Computing for Computer Scientists*. A classical program drives a quantum register, measures it, and uses the results to decide what to do next (`IF`, `WHILE`).

No quantum library is used. The gates, the state vector, the measurement and the assembler are all in this repository.

## What you need

Python 3 and NumPy.

```
pip install -r requirements.txt
```

## Running it

Run everything from the project folder.

**1. The interactive shell.** Type instructions and watch the qubits change after each one.

```
python -m quantum_emulator
```

```
qasm> INITIALIZE R 2
qasm> SELECT A R 0 1
qasm> APPLY H A
qasm> APPLY CNOT R
qasm> MEASURE R RES
qasm> :results
qasm> :quit
```

Type `:help` for the commands and `:examples` for a list of ready-made programs. `:example 6` runs teleportation step by step.

**2. Run a program file.**

```
python -m quantum_emulator examples/03_bell_state.qasm
```

It prints the measurement results and the final state.

**3. See every step.** Adds the state after each instruction.

```
python -m quantum_emulator examples/03_bell_state.qasm --steps
```

**4. Run it many times.** Prints a histogram of the results.

```
python -m quantum_emulator examples/03_bell_state.qasm --shots 1000
```

**5. Run a file and keep playing.** Loads the program, then drops you into the shell with its registers still there.

```
python -m quantum_emulator examples/06_teleportation.qasm -i
```

Add `--seed 1` to any run to get the same random measurements every time. `--max-qubits 24` raises the size limit (the default is 20).

**6. Tests.**

```
python -m pytest -q
```

## What you can do with it

- Write quantum programs in assembly: make registers, apply gates, build your own gates, measure, and branch on the results.
- Watch the state change. For every register you see the amplitudes, the probability of each outcome, the chance of each qubit being 1, and which qubits are entangled.
- Measure part of a register. Measuring one qubit of an entangled pair collapses the other, and you can see it happen.
- Try well-known algorithms. The `examples` folder has 17 programs: uniform superposition, Bell and GHZ states, Grover search, teleportation, superdense coding, Deutsch-Jozsa, Bernstein-Vazirani, the quantum Fourier transform, a quantum dice, interference, and more.
- Use it from Python.

```python
from quantum_emulator import run_source

result = run_source("""
INITIALIZE R 2
U1 TENSOR H I2
APPLY U1 R
APPLY CNOT R
MEASURE R RES
""", seed=1)

print(result.bitstring("RES"))
```

## The language in one minute

```
INITIALIZE R 2              a register of 2 qubits, all 0 (no number means 8 qubits)
INITIALIZE R [0101]         a register that starts as |0101>
SELECT S R 0 1              S is the first qubit of R
APPLY H S                   apply a gate
U TENSOR H H                build a new matrix (also CONCAT, INVERSE, CONTROLLED)
MEASURE R RES               measure and store the bits
IF (RES == [11]) THEN APPLY X R ELSE APPLY H R
WHILE (RES != [10]) {       repeat until the result is 10
    APPLY U R
    MEASURE R RES
}
STATE R                     print the register
```

Comments start with `//` or `#`. The full reference is in [docs/language.md](docs/language.md).

## How it matches the project description

| The project asks for | Where it is |
|---|---|
| An assembler that parses and validates, and reports bad instructions, operands and qubit indices | `quantum_emulator/assembler.py` |
| Register initialization, gates on one or many qubits, controlled operations, selecting qubits, measurement | `INITIALIZE`, `APPLY`, `CONTROLLED` and `CNOT`, `SELECT`, `MEASURE` |
| State vectors, any number of qubits, gates as matrices | `registers.py`, `gates.py` |
| Measurement probabilities from the amplitudes, and measurement sampled from them | `registers.py` (`probabilities`, `_measure_indices`) |
| The emulator runs the assembler's programs | `emulator.py` |
| Show the final state and the results | `display.py`, `cli.py` |
| Proof that it works | `tests/` (102 test cases) and `docs/example-output.md` |
| Documentation of the syntax | `docs/language.md` |
| Example programs with their results | `examples/` and `docs/example-output.md` |

## Layout

```
quantum_emulator/
    gates.py        gate matrices and the operations that build new ones
    classical.py    ClassicalRegister, where measurement results are kept
    registers.py    QVector (the state vector) and SubRegister (a window onto some qubits)
    assembler.py    text -> tokens -> instructions -> checked Program
    emulator.py     runs a Program
    display.py      prints states
    shell.py        the interactive prompt
    cli.py          the command line options
examples/           17 programs, plus one full of deliberate errors
tests/              pytest tests
docs/               language.md, code-walkthrough.md, design-notes.md, example-output.md
scripts/            make_results.py rebuilds docs/example-output.md
```

The files are listed in the order they depend on each other. The code has no comments, only docstrings.

## Docs

- [docs/language.md](docs/language.md): every instruction, the built-in gates, the shell commands.
- [docs/code-walkthrough.md](docs/code-walkthrough.md): the code, file by file, with worked examples. Start here to understand how it works.
- [docs/design-notes.md](docs/design-notes.md): choices, limits and ideas for later.
- [docs/example-output.md](docs/example-output.md): every example with its real output.
