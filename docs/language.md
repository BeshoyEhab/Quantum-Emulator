# The language

This is the reference for the assembly language and the shell. It follows chapter 7 of *Quantum Computing for Computer Scientists*, plus a few small extras (`STATE`, `R(theta)`, lowercase keywords).

## Basics

- One instruction per line. `//` or `#` starts a comment.
- Keywords and built-in gate names are not case sensitive, so `apply h r` works. Your own names (registers, matrices, results) are case sensitive: `R` and `r` are different things.
- Short forms: `INIT` for `INITIALIZE`, `SEL` for `SELECT`, `MEAS` for `MEASURE`, `STATE` for `DUMP`.
- Qubit 0 is the leftmost bit. In `|10>`, qubit 0 is 1 and qubit 1 is 0.
- Bit patterns are written in brackets: `[0110]`. Angles are expressions in `pi`: `R(pi/4)`, `R(3*pi/2)`.
- Quantum registers, matrices and measurement results live in three separate namespaces. That is why `S` can be a subregister and also the phase gate `S` without any clash.

## Instructions

| Instruction | What it does |
|---|---|
| `INITIALIZE R` | New register `R` with 8 qubits, all 0 |
| `INITIALIZE R n` | New register with `n` qubits, all 0 |
| `INITIALIZE R [0101]` | New register starting in that basis state (the size is the pattern length). Initializing an existing name resets it |
| `SELECT S R off n` | `S` becomes a name for `n` neighbouring qubits of `R`, starting at index `off`. Works on subregisters too |
| `APPLY U R` | Apply matrix `U` to register `R` (see the note below) |
| `U CONCAT A B` | New matrix `U = B * A`. `A` runs first, then `B`. Both must act on the same number of qubits |
| `U TENSOR A B` | New matrix `U = A (x) B`. `A` acts on the first qubits, `B` on the ones after |
| `U INVERSE A` | New matrix `U` = the conjugate transpose of `A` (it undoes `A`) |
| `U CONTROLLED A` | New matrix with one extra qubit in front that controls `A`. `CONTROLLED CNOT` is a Toffoli gate |
| `MEASURE R RES` | Measure `R`, collapse it, store the bits in `RES`. Measuring a subregister collapses only those qubits |
| `IF (RES == [10]) THEN stmt ELSE stmt` | Branch on a stored result. `!=` works too. `THEN` and `ELSE` take one statement or a `{ ... }` block. `ELSE` is optional |
| `WHILE (RES != [10]) { ... }` | Repeat the block while the condition holds |
| `STATE R` (also `DUMP R`) | Print the amplitudes, probabilities and entanglement of `R`. Does not change anything |

### A note on APPLY

The matrix has to act on as many qubits as the register has, or on a number that divides it evenly. In the second case the gate is repeated side by side: `APPLY H R` on a 3-qubit register is `H (x) H (x) H`.

To act on one qubit only, select it first (`SELECT Q R 0 1`, then `APPLY H Q`) or build `H TENSOR I2`.

There is no copy instruction. That is on purpose: the no-cloning theorem says you can't copy an unknown quantum state.

## Built-in matrices

- One qubit: `H X Y Z S T I`
- Two qubits: `CNOT` (same as `CX`), `CZ`, `SWAP`
- Identities of any power-of-two size: `I2 I4 I8 ...`
- `R(theta)`: the phase gate `diag(1, e^(i*theta))`. `S` is `R(pi/2)`, `T` is `R(pi/4)`, `Z` is `R(pi)`

Built-in names can't be redefined. Everything else you build with `CONCAT`, `TENSOR`, `INVERSE` and `CONTROLLED`.

## What gets checked before anything runs

The assembler reports all of these with line numbers, and keeps going so you see every error in one go:

- unknown instruction, missing or extra operands, reserved words used as names
- bad bit patterns (`[012]`) and bad angles (`R(pi/)`)
- unknown register, matrix or result name
- `SELECT` outside the register
- `APPLY` where the matrix size does not fit the register
- `CONCAT` of matrices with different sizes
- comparing a result with a bit pattern of a different length
- registers over the qubit limit (20 by default), unmatched braces

At run time two limits protect against runaway programs: a maximum number of instructions in total and a maximum number of passes for one `WHILE`.

## Running programs

```
python -m quantum_emulator                                  interactive shell
python -m quantum_emulator FILE.qasm                        run, then print results and final state
python -m quantum_emulator FILE.qasm --steps                print the state after every instruction
python -m quantum_emulator FILE.qasm --shots 1000 --seed 1  histogram over many runs
python -m quantum_emulator FILE.qasm -i                     run, then stay in the shell
python -m quantum_emulator FILE.qasm --max-qubits 24        raise the qubit limit
```

## The shell

Type instructions and the state is printed after each one. Every non-zero amplitude is shown with its probability, then `P(qubit=1)` for each qubit, then which qubits are entangled. A `*` marks the qubits the last instruction touched. A line with an error changes nothing.

Blocks with `{ ... }` can span several lines; the prompt changes to `...` until the block is closed.

| Command | What it does |
|---|---|
| `STATE` or `STATE R` | Show every register, or just `R` (no colon needed) |
| `:results` | Show measurement results |
| `:matrix U`, `:matrices` | Show one matrix, or list the defined ones |
| `:examples`, `:example N` | List the examples, or run one step by step |
| `:load FILE`, `:save FILE` | Run a file here, or save what you typed |
| `:history` | Show what you typed |
| `:steps on` / `:steps off` | Turn the state printing on or off |
| `:seed N` | Make measurements repeatable |
| `:reset` | Start over |
| `:help`, `:quit` | What they say (Ctrl-D also quits) |

## Examples

| # | File | What it shows |
|---|---|---|
| 01 | uniform_superposition | `H (x) H` gives four equal amplitudes |
| 02 | subregister_measurement | measuring only part of a register |
| 03 | bell_state | entanglement, perfectly correlated outcomes |
| 04 | ghz | entanglement across 3 qubits |
| 05 | grover_2qubit | search over 4 items, built from `CONCAT` and `TENSOR` |
| 06 | teleportation | measurement plus `IF` corrections |
| 07 | inverse_uncompute | `INVERSE` undoes a circuit |
| 08 | repeat_until_success | a `WHILE` loop |
| 09 | toffoli_controlled | the `CONTROLLED` macro |
| 10 | phase_and_if_else | `R(theta)` and `IF/THEN/ELSE` |
| 11 | basic_gates | X, H, Z, S, T, Y one at a time |
| 12 | superdense_coding | two classical bits sent with one qubit |
| 13 | deutsch_jozsa | constant or balanced, with one oracle call |
| 14 | bernstein_vazirani | finds a hidden bit string with one call |
| 15 | qft_2qubit | quantum Fourier transform (the tests compare it to the DFT matrix) |
| 16 | quantum_dice | randomness from measurement |
| 17 | interference | `H H` cancels out, `H Z H` flips |
| errors/bad_program | one example of every kind of assembler error |
