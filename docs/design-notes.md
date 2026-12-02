# Design notes

Why the code looks the way it does, what its limits are, and what I would and wouldn't add.

## Decisions that shape the code

**The state is one NumPy vector.** A register of n qubits is 2^n complex numbers, stored in a single array. That is the simplest thing that works and it is exactly what the theory describes. The price is memory: every extra qubit doubles it. 20 qubits is about 16 MB, 26 qubits is 1 GiB.

**Gates are not expanded to full matrices.** Applying `H` to qubit 3 of a 10-qubit register would need a 1024x1024 matrix if you build `I (x) I (x) I (x) H (x) I ...`. `QVector.apply_multi_gate` reshapes the vector instead and multiplies a tiny matrix. Same result, a fraction of the memory.

**A SubRegister is a view, not a copy.** It stores which qubits of its parent it points at, and forwards everything. A copy would lose entanglement with the rest of the register, which is the whole point of measuring one qubit of a Bell pair and watching the other one collapse.

**Measurement results are kept apart from the quantum state.** `MEASURE` writes into a `ClassicalRegister`, and `IF` and `WHILE` only ever read from those. This is the classical-master, quantum-slave split of the QRAM model.

**The assembler has three stages.** The tokenizer splits text into words, the parser checks the grammar and builds instruction objects, and the checker checks that names and sizes make sense. Each stage collects its errors instead of stopping at the first, so one run shows everything that is wrong.

**The checker is a dry run.** It never touches amplitudes. It only tracks names and sizes, so it catches `APPLY H Q9` before the emulator starts.

## Limits

- `SELECT` only takes neighbouring qubits, as in the lecture. Example 14 shows the workaround with `SWAP`.
- Programs are limited to 20 qubits by default (`--max-qubits` raises it). The library refuses anything above 26 no matter what.
- Operators built with `TENSOR` or `CONTROLLED` are limited to 10 qubits (1024x1024), because those are real matrices that have to be held in memory.
- The checker can't know which branch of an `IF` will run, so it treats names created inside a branch as defined afterwards. If you then use one that was never created, you get a clear run-time error instead of an assembly error.

## Small warts I know about

- A malformed gate call such as `APPLY R(pi/ R` gives two errors for one line (the broken parentheses, then a missing operand). The second one is just fallout from the first.
- In the shell, if a line passes the checker but then fails at run time, the checker has already learned its names while the emulator has not. Rare, and `:reset` fixes it.
- A `QVector` created without an `rng` uses NumPy's global random generator. Use `--seed` or pass an `rng` when you need repeatable results.

## What changed in the cleanup

The earlier version had everything in one flat folder, with `Phase 1`, `Phase 2` labels in the docs. Now:

- The code is a package, `quantum_emulator/`. Imports are relative, so nothing depends on the folder you run from.
- `main.py` was two things in one file. It is now `shell.py` (the prompt) and `cli.py` (command line options).
- `QVector` and `SubRegister` had three identical methods (`apply_gate`, `apply_controlled_gate`, `measure_into`). They live once in a small shared base class now.
- The two qubit limits had the same name in two files. The assembler's is now `DEFAULT_MAX_QUBITS`, and `registers.MAX_QUBITS` stays as the hard memory guard.
- `describe_example` was written twice. It now lives in `shell.py`, and the results script imports it.
- The tests are plain pytest. The two old print-style files became `test_gates_registers.py`, and `run_tests.py` and `conftest.py` are gone. The regression tests for the earlier code review are in `test_regressions.py`.
- `make_results.py` moved to `scripts/` and writes `docs/example-output.md`.
- The Python code has no comments. What a comment would have said is now in a docstring, and the longer explanations are in `code-walkthrough.md`. The example `.qasm` programs keep their `//` comments, because those are part of the language and the first one is shown as each example's description.

Behaviour didn't change. Every example prints what it printed before.

## From the earlier code review

These were found by measuring, fixed, and each one has a regression test.

| Problem | Fix |
|---|---|
| Measurement looped in Python over all 2^n basis states (16 qubits took about 460 ms) | Vectorized with `np.arange` and `np.bincount`, around 100x faster |
| After a collapse the state was divided by the wrong number, so a slightly off-norm state stayed off-norm | Divide by the square root of the raw probability, so the new norm is exactly 1 |
| The unitarity check (cubic in the matrix size) ran on every gate application | The emulator checks each matrix once when it is built, then applies with `validate=False`. Direct library users still get the check by default |
| The "not empty, unique, in range" check was copied in five places | One helper, `_check_indices` |
| `QVector([0] * 40)` tried to allocate 16 TB | A size limit with a clear error |
| Gate matrices were ordinary arrays, so `gates.H *= 2` would corrupt every later run | The arrays are read-only |
| `identity(2**40)` tried to build the matrix before checking the size | Check first |
| `True`, `1.0` and `0.0` were accepted as classical bits | Only the integers 0 and 1 are |
| `APPLY I1048576 R` was accepted (a matrix of about 16 TB) | Built-in identities are limited to 1024x1024 as well |
| Using a name created inside an `IF` branch that didn't run crashed with a raw `KeyError` | It becomes an `ExecutionError` with the line number |

Things I looked at and left alone: there is no re-normalisation after every gate (about 2,600 random gates drift the norm by 5e-14, and measurement re-normalises anyway), and `QVector.state` is a public attribute because the tests and the display read it directly.

## Ideas for later

I'd do these, in this order, if there is time:

1. **Address one qubit directly**, like `APPLY H R[1]`. Right now you need a `SELECT` for every single-qubit gate, which makes programs longer than they need to be. It touches the parser, the checker and the emulator, and it is the change a user of the language would feel most.
2. **A text circuit drawing** (`--draw`): one line per qubit, gates in columns. It helps a lot when you are explaining a program to someone and doesn't touch the emulator at all.
3. **`SELECT` with non-adjacent qubits.** It removes the `SWAP` workaround in example 14. Smaller than it sounds, but it changes the language, so check it still matches your course.
4. **A GitHub Actions file that runs `pytest`.** Five lines, and every push gets tested.

I wouldn't add these:

- A noise model, GPU or sparse simulation, or OpenQASM import and export. Each is a project of its own and none is needed to show how a state-vector emulator works.
- A Bloch sphere or any GUI. The text display already shows amplitudes, probabilities and entanglement, which is the information the sphere would have.
- Type hints everywhere. The code is short and the docstrings say what goes in and out.
