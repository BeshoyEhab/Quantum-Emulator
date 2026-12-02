# Code walkthrough

This document goes through the whole project, file by file, with the code. It assumes you know the theory (qubits, superposition, gates as unitary matrices, measurement) and want to see how each of those ideas turns into Python.

The code blocks are copied from the source files. If a block ever disagrees with the file, the file is right.

The source files have no comments, only docstrings, so the explanations that would normally sit next to the code are in the text here instead.

The order below is the order of dependencies, so each file only uses things you have already seen:

1. The big picture and one program traced from start to finish
2. How a quantum state is stored
3. `gates.py`
4. `classical.py`
5. `registers.py`
6. `assembler.py`
7. `emulator.py`
8. `display.py`
9. `shell.py` and `cli.py`
10. The tests
11. Things to try

## 1. The big picture

Running a program goes through these steps:

```
source text
    |  tokenize()        assembler.py   cut the text into words (tokens)
    v
tokens
    |  Parser            assembler.py   check the grammar, build one object per instruction
    v
instruction tree
    |  Checker           assembler.py   check names and sizes, without running anything
    v
Program
    |  Emulator          emulator.py    run it, using:
    v                                      gates.py       the gate matrices
quantum state + results                    registers.py   the state vector (QVector, SubRegister)
                                           classical.py   the measurement results
```

`display.py` turns states into text. `shell.py` (the prompt) and `cli.py` (command line options) are the two ways of reaching the emulator.

The split between "check" and "run" is the main design idea. Everything that can be wrong with a program without running it (a typo, a name that doesn't exist, a register that is too small) is caught before the first qubit is touched. The emulator can then assume the program makes sense.

### One program, start to finish

This is the program we will keep coming back to. It makes a Bell pair and measures it:

```
INITIALIZE R 2
SELECT A R 0 1
APPLY H A
APPLY CNOT R
MEASURE R RES
```

**Tokenizer.** The text becomes 17 tokens. The first line gives `NAME INITIALIZE`, `NAME R`, `INT 2`. Each token also remembers its line and column.

**Parser.** The tokens become five objects, one per line:

```
Initialize(line=1, name='R', size=2, bits=None)
Select(line=2, dest='A', src='R', offset=0, count=1)
Apply(line=3, matrix=MatRef(name='H', ...), target='A')
Apply(line=4, matrix=MatRef(name='CNOT', ...), target='R')
Measure(line=5, target='R', result='RES')
```

**Checker.** It walks the five objects and keeps two small tables. After line 1 it knows `R` is a register of 2 qubits. After line 2 it also knows `A` is a subregister of size 1 that lives in `R`. Line 3 passes because `H` acts on 1 qubit and `A` has 1. Line 4 passes because `CNOT` acts on 2 and `R` has 2. After line 5 it knows `RES` is a 2-bit result.

**Emulator.** Now the amplitudes move. With `--seed 4` the run prints this (the `--steps` option shows the state after each instruction):

```
> INITIALIZE R: 2 qubit(s) in |00>
    |00>  amp +1.0000          P=1.0000
> SELECT A = qubits [0] of R
    |00>  amp +1.0000          P=1.0000
> APPLY H A
    |00>  amp +0.7071          P=0.5000
    |10>  amp +0.7071          P=0.5000
> APPLY CNOT R
    |00>  amp +0.7071          P=0.5000
    |11>  amp +0.7071          P=0.5000
    entangled:   q0, q1
> MEASURE R -> RES = [11]
    |11>  amp +1.0000          P=1.0000
```

(I trimmed the bars and the `P(qubit=1)` lines to keep it short.) Notice what `SELECT` did: nothing to the state. It only created a name. `APPLY H A` then changed only qubit 0 of `R`, which is why `|00>` turned into a mix of `|00>` and `|10>`. Everything else in this document is about how each of those steps is implemented.

## 2. How a quantum state is stored

A register of n qubits is one NumPy array of 2^n complex numbers, called the state vector. Entry number `i` is the amplitude of the basis state whose bits are the binary digits of `i`.

For 3 qubits:

| index | basis state | | index | basis state |
|---|---|---|---|---|
| 0 | `\|000>` | | 4 | `\|100>` |
| 1 | `\|001>` | | 5 | `\|101>` |
| 2 | `\|010>` | | 6 | `\|110>` |
| 3 | `\|011>` | | 7 | `\|111>` |

Qubit 0 is the leftmost bit, so it is the most significant one. `|100>` has qubit 0 equal to 1 and sits at index 4. This choice matches the lecture notes, and the whole project follows it. If you ever get a result that looks mirrored, this is the first thing to check.

The probability of reading a basis state is the squared magnitude of its amplitude (the Born rule), and the squared magnitudes always add up to 1. The code calls the square root of that sum the norm, and it should always be 1.

Starting a register in `|010>` means creating an array of 8 zeros and putting a 1 at index `int("010", 2)`, which is 2. You will see exactly that line in `QVector.__init__`.

## 3. gates.py

A gate on k qubits is a 2^k x 2^k complex matrix, and applying it means multiplying the state vector by it. This file holds the standard gates as NumPy arrays, plus the functions the assembler macros use to build new ones.

### The named gates

```python
I = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)
```

What each one does to the basis states:

- `I` leaves everything alone.
- `X` swaps `|0>` and `|1>` (the quantum NOT).
- `Z` leaves `|0>` alone and flips the sign of `|1>`.
- `Y` is X and Z together, with an `i` thrown in.
- `H` (Hadamard) turns `|0>` into `(|0> + |1>)/sqrt(2)` and `|1>` into `(|0> - |1>)/sqrt(2)`. The `1/sqrt(2)` is what keeps the norm at 1.
- `S` and `T` multiply `|1>` by `i` and by `e^(i*pi/4)`. They only change phases, so they don't change any probability on their own.

`dtype=np.complex128` matters. Even `X`, which only has real entries, is stored as complex, so that every gate and every state have the same type and can be multiplied without conversions.

```python
def R(theta):
    """Phase gate. It leaves |0> alone and multiplies |1> by e^(i*theta)."""
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=np.complex128)
```

`R(theta)` is the general phase gate. `S` is `R(pi/2)`, `T` is `R(pi/4)` and `Z` is `R(pi)`. Unlike the others it's a function, because theta is a number the program supplies.

### The two-qubit gates

```python
CX = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128
)

CNOT = CX

CZ = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], dtype=np.complex128
)

SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex128
)
```

A 4x4 matrix acts on the basis in the order `|00>, |01>, |10>, |11>`. Look at the rows of `CNOT`: the first two rows are the identity, so when the first qubit is 0 nothing happens. The last two rows swap the `|10>` and `|11>` entries, so when the first qubit is 1 the second is flipped. `CNOT = CX` is just a second name for the same array. `CZ` is the identity except for a minus sign on `|11>`. `SWAP` exchanges `|01>` and `|10>`.

### The operator algebra

These five functions are what the `CONCAT`, `TENSOR`, `INVERSE` and `CONTROLLED` instructions use.

```python
def num_qubits(matrix):
    """Return how many qubits a matrix acts on.

    A 4x4 matrix gives 2 and an 8x8 matrix gives 3. Raises ValueError if the matrix
    is not square or its size is not a power of two.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Operator must be a square matrix.")
    dim = matrix.shape[0]
    k = dim.bit_length() - 1
    if dim < 2 or 2**k != dim:
        raise ValueError("Operator dimension must be a power of two (2, 4, 8, ...).")
    return k
```

`num_qubits` answers "how many qubits does this matrix act on?". A matrix of size `dim` acts on k qubits where `dim = 2^k`. The trick is `dim.bit_length() - 1`: `8` is `1000` in binary, so it has 4 bits, and 4 - 1 = 3 qubits. For a size that is not a power of two the arithmetic doesn't close. `6` has 3 bits, so k would be 2, but `2**2` is 4, not 6, and the function raises an error. The same check catches sizes 0 and 1.

```python
def is_unitary(matrix, atol=1e-10):
    """Return True if the matrix is unitary: its conjugate transpose times itself is the identity."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    return np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol)
```

A gate must be unitary, meaning `U† U = I` (the conjugate transpose times the matrix gives the identity). That is what guarantees the norm stays 1. `matrix.conj().T` is `U†`, and `np.allclose` compares with a small tolerance because floating point never gives exactly 0 and 1.

```python
def identity(n):
    """Return the n x n identity matrix. n must be a power of two.

    The size is checked first, so a huge n fails right away instead of trying to
    use all the memory.
    """
    if n < 2 or n & (n - 1):
        raise ValueError("Operator dimension must be a power of two (2, 4, 8, ...).")
    return np.eye(n, dtype=np.complex128)
```

`I2`, `I4`, `I8` in programs end up here. The size is checked before `np.eye` is called, so `I1048576` fails right away instead of trying to build a matrix of about 16 TB. The check `n & (n - 1)` is a classic power-of-two test: a power of two has a single 1 bit, and subtracting 1 turns that bit into 0 and all the lower bits into 1, so the AND is 0.

```python
def controlled(gate):
    """Return the controlled version of a gate.

    The new matrix has one extra qubit in front. When that qubit is 0 nothing
    happens, and when it is 1 the gate is applied.
    """
    gate = np.asarray(gate, dtype=np.complex128)
    num_qubits(gate)

    if not is_unitary(gate):
        raise ValueError("The target gate must be unitary.")

    d = gate.shape[0]
    result = np.eye(2 * d, dtype=np.complex128)
    result[d:, d:] = gate
    return result
```

This builds the block matrix

```
[ I  0 ]
[ 0  G ]
```

where `G` is the gate. The first half of the basis states are those where the new first qubit is 0, and they get the identity. The second half are those where it is 1, and they get `G`. It is built by starting from a bigger identity and overwriting the bottom-right corner: `result[d:, d:] = gate`. You can check it: `controlled(X)` is exactly `CNOT`, and `controlled(CNOT)` is the 8x8 Toffoli gate (this is example 09).

```python
def tensor(a, b):
    """Return the tensor product of a and b. The matrix a acts on the first qubits and b on the ones after."""
    return np.kron(np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128))
```

`np.kron` is the Kronecker product, which is the tensor product for matrices. `tensor(H, I)` gives a 4x4 matrix that applies `H` to the first qubit and nothing to the second:

```
[ 0.707   0      0.707   0    ]
[ 0       0.707  0       0.707]
[ 0.707   0     -0.707   0    ]
[ 0       0.707  0      -0.707]
```

```python
def concat(first, second):
    """Return the matrix that runs first and then second. As matrices that is second @ first."""
    first = np.asarray(first, dtype=np.complex128)
    second = np.asarray(second, dtype=np.complex128)
    if first.shape != second.shape:
        raise ValueError("CONCAT operands must act on the same number of qubits.")
    return second @ first
```

`CONCAT A B` means "do A, then B". As matrices that is `B @ A`, because the matrix closest to the state vector acts first. This is the easiest place to get things backwards. `concat(H, Z)` returns `Z @ H`:

```
[ 0.707  0.707]
[-0.707  0.707]
```

The shape check is there because you can't multiply a 2x2 by a 4x4.

```python
def inverse(gate):
    """Return the inverse of a unitary matrix, which is its conjugate transpose. A gate followed by its inverse changes nothing."""
    return np.asarray(gate, dtype=np.complex128).conj().T
```

For a unitary matrix the inverse is the conjugate transpose, so no real inversion is needed.

### The registry

```python
BUILTIN_GATES = {
    "I": I, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "T": T,
    "CNOT": CNOT, "CX": CX, "CZ": CZ, "SWAP": SWAP,
}

for _gate in BUILTIN_GATES.values():
    _gate.setflags(write=False)
```

`BUILTIN_GATES` maps a name to a matrix, so the emulator can look up `"H"` or `"CNOT"`. The last two lines mark every gate array read-only. These arrays are shared by the whole program, so if anything wrote into one, for instance with `gates.H *= 2`, every later run would silently use a broken Hadamard. With the flag set, that line raises `ValueError: assignment destination is read-only` instead. (Names like `I4` and `R(theta)` are not in this dictionary. They are made on demand.)

## 4. classical.py

After a measurement the result is ordinary data, not a quantum state. A `ClassicalRegister` holds it. A bit is `0`, `1` or `None`, where `None` means "not measured yet".

```python
def _is_bit(value):
    """Return True only for the integers 0 and 1. True, 1.0 and 2 are not bits."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value in (0, 1)
```

Why so many checks for something this simple? In Python `True == 1` and `1.0 == 1`, so a plain `value in (0, 1)` would accept `True` and `1.0` as bits. This function accepts only real integers 0 and 1.

```python
class ClassicalRegister:
    """A list of classical bits, kept apart from any quantum state.

    Each bit is 0, 1 or None, where None means it has not been measured yet.
    MEASURE writes into one of these, and IF and WHILE read from it.
    """

    def __init__(self, bits, name=None):
        """Create a register from a size (every bit starts as None) or from a list of 0, 1 and None."""
        if isinstance(bits, int) and not isinstance(bits, bool):
            if bits <= 0:
                raise ValueError("ClassicalRegister size must be positive.")
            bits = [None] * bits
        else:
            bits = list(bits)
            if not bits:
                raise ValueError("ClassicalRegister must contain at least one bit.")
            if any(b is not None and not _is_bit(b) for b in bits):
                raise ValueError("Classical bits must be 0, 1, or None.")
        self.bits = bits
        self.name = name or "Unnamed Classical Register"

    def __len__(self):
        """Return the number of bits."""
        return len(self.bits)

    def __repr__(self):
        """Return a short description."""
        return f"ClassicalRegister(name={self.name!r}, bits={self.bits})"

    def __str__(self):
        """Return the bits as text, with _ for bits not measured yet, like 10_."""
        return "".join("_" if b is None else str(b) for b in self.bits)

    def read(self, indices=None):
        """Return a copy of the bits, or only the ones at the given indices."""
        if indices is None:
            return self.bits.copy()
        indices = list(indices)
        self._validate_indices(indices)
        return [self.bits[i] for i in indices]

    def write(self, indices, values):
        """Store the values at the given bit positions. Every value must be 0 or 1."""
        indices, values = list(indices), list(values)
        if len(indices) != len(values):
            raise ValueError("Number of classical indices must match result bits.")
        self._validate_indices(indices)
        if any(not _is_bit(v) for v in values):
            raise ValueError("Classical values must be 0 or 1.")
        for i, value in zip(indices, values):
            self.bits[i] = int(value)

    def _validate_indices(self, indices):
        """Raise an error unless the indices are unique and inside the register."""
        if len(set(indices)) != len(indices):
            raise ValueError("Classical indices must be unique.")
        if any(i < 0 or i >= len(self) for i in indices):
            raise IndexError("Invalid classical bit index.")
```

Three things to notice:

- The constructor takes either a size (all bits start as `None`) or a ready list like `[1, 0, 1]`.
- `read()` returns a copy of the list. If it returned the real list, any caller could change the stored result by accident.
- `__str__` prints unmeasured bits as `_`, so a register of 3 bits where only the middle one is measured prints as `_1_`.

`write(indices, values)` is how `MEASURE` stores results. It checks the lengths match, the indices are valid and unique, and the values are real bits. The indices don't have to be in order. `measure_into([2, 0], c, [0, 2])` measures qubits 2 and 0 and puts the outcomes in bits 0 and 2 of `c`.

## 5. registers.py

This is the core of the emulator. It has two classes: `QVector`, which owns the amplitudes, and `SubRegister`, which is a window onto some of its qubits.

### Guards and the index check

```python
MAX_QUBITS = 26
```

26 qubits means 2^26 complex numbers at 16 bytes each, which is 1 GiB. Past that the library refuses with a clear message. (Programs have a lower limit of 20 qubits, set in the assembler. This one only protects people who use the classes directly.)

```python
def _check_indices(indices, size, what="qubit"):
    """Check a list of qubit numbers and return it as a list.

    It must not be empty, must not repeat a number, and every number must exist in
    a register of the given size.
    """
    indices = list(indices)
    if not indices:
        raise ValueError(f"At least one {what} is required.")
    if len(set(indices)) != len(indices):
        raise ValueError(f"{what.capitalize()} indices must be unique.")
    if any(i < 0 or i >= size for i in indices):
        raise IndexError(f"Invalid {what} index (valid indices are 0..{size - 1}).")
    return indices
```

Every operation that takes a list of qubits goes through this function: the list must not be empty, must not contain duplicates, and every number must exist. Without it, `apply_multi_gate(CNOT, [0, 0])` would fail somewhere deep inside NumPy with a confusing message. The `what` argument only changes the wording, so a `SubRegister` can say "subregister qubit".

### Creating a register

```python
def __init__(self, bits, name=None, rng=None):
    """Start in the basis state given by bits, so [0, 1] gives |01>. Pass an rng to make measurements repeatable."""
    bits = list(bits)

    if len(bits) == 0:
        raise ValueError("QVector requires at least one qubit.")

    if len(bits) > MAX_QUBITS:
        raise ValueError(f"A register of {len(bits)} qubits is too large (limit {MAX_QUBITS}).")

    if any(b not in (0, 1) for b in bits):
        raise ValueError("Bits must be either 0 or 1.")

    self.name = name or "Unnamed Register"
    self.n_qubits = len(bits)
    self.rng = rng

    idx = int("".join(map(str, bits)), 2)
    self.state = np.zeros(2**self.n_qubits, dtype=np.complex128)
    self.state[idx] = 1.0
```

The line to understand is `idx = int("".join(map(str, bits)), 2)`. For `bits = [0, 1, 0]` it joins to `"010"` and reads that as binary, giving 2. Then `self.state[idx] = 1.0` puts all the probability on that basis state. This is the table from section 2 in code.

`rng` is an optional NumPy random generator. If you pass one, measurements are reproducible. If you don't, NumPy's global generator is used.

A few small properties follow:

```python
@property
def norm(self):
    """Return the length of the state vector. It should always be 1."""
    return float(np.linalg.norm(self.state))
```

```python
def probabilities(self):
    """Return the probability of every basis state, which is the squared size of each amplitude."""
    return np.abs(self.state) ** 2
```

`norm` is the length of the vector, and `probabilities()` is the Born rule: the squared magnitude of every entry.

### Applying a gate without building a huge matrix

This is the method people find hardest, so it gets the most space. First the code:

```python
@staticmethod
def _validate_gate(gate, num_qubits, check_unitary=True):
    """Return the gate as a complex array after checking its size.

    The unitary check is optional because it is slow for big matrices.
    """
    gate = np.asarray(gate, dtype=np.complex128)

    expected_size = 2**num_qubits

    if gate.shape != (expected_size, expected_size):
        raise ValueError(
            f"Gate must be a {expected_size}x{expected_size} matrix "
            f"for {num_qubits} qubits."
        )

    if check_unitary and not np.allclose(gate.conj().T @ gate, np.eye(expected_size), atol=1e-10):
        raise ValueError("Gate must be unitary.")

    return gate
```

```python
def apply_multi_gate(self, gate, qubit_indices, validate=True):
    """Apply a gate to some qubits, in the order given.

    Building the full matrix for the whole register would waste memory, so this
    reshapes the state instead. The vector is viewed as an array with one axis per
    qubit, the chosen qubits are moved to the front, the gate multiplies them as one
    block, and the axes are moved back. The result is the same with much less work.
    """
    qubit_indices = _check_indices(qubit_indices, self.n_qubits)
    gate = self._validate_gate(gate, len(qubit_indices), check_unitary=validate)

    tensor = self.state.reshape((2,) * self.n_qubits)
    tensor = np.moveaxis(tensor, qubit_indices, range(len(qubit_indices)))
    target_size = 2 ** len(qubit_indices)
    tensor = tensor.reshape(target_size, -1)
    tensor = gate @ tensor
    tensor = tensor.reshape((2,) * self.n_qubits)
    tensor = np.moveaxis(tensor, range(len(qubit_indices)), qubit_indices)

    self.state = tensor.reshape(-1)
```

`_validate_gate` only checks that the matrix has the right size (2^k x 2^k for k qubits). The unitarity check is optional because it is slow, and the emulator has already checked each matrix once.

#### What a gate really does to the vector

Say you apply `X` to qubit 1 of a 3-qubit register. `X` flips a bit, so every amplitude moves to the position that differs only in qubit 1:

```
index  0   1   2   3   4   5   6   7
state |000 001 010 011 100 101 110 111>
```

Index 0 (`000`) and index 2 (`010`) differ only in qubit 1, so they swap. So do 1 and 3, 4 and 6, and 5 and 7. With the labels 1 to 8 as amplitudes, `[1,2,3,4,5,6,7,8]` should become `[3,4,1,2,7,8,5,6]`.

In general, a gate on some qubits mixes entries that **differ only in those qubits' bits and agree everywhere else**. Each such group of entries is one little vector that the gate matrix multiplies. For one qubit the group has 2 entries, for two qubits it has 4. There are many groups, and all of them get the same treatment.

#### The naive way, and why it is bad

You could build the full matrix `I (x) X (x) I` and multiply. For 3 qubits that is 8 x 8 and fine. For 20 qubits it is a million by a million, which can't be stored. The full matrix is also almost all zeros, so building it is a waste. The reshape trick below does the same job with just the small `X`.

#### The trick: line the groups up as columns

A matrix multiplication `gate @ M` multiplies the gate by every column of `M` separately. So if we arrange the state vector as a 2D table where **each column is one group**, one multiplication handles every group at once. The rows of the table are the values of the chosen qubits, and the columns are everything else.

Here are the five steps, with the real values for `X` on qubit 1 (`qubit_indices = [1]`):

**Step 1: `reshape((2, 2, 2))`.** Give each qubit its own axis. The vector becomes a cube you index as `[q0][q1][q2]`:

```
[[[1, 2], [3, 4]],
 [[5, 6], [7, 8]]]
```

Check one entry: label 4 is at `[0][1][1]`, which is qubit 0 = 0, qubit 1 = 1, qubit 2 = 1, so `|011>`, index 3. Correct.

**Step 2: `np.moveaxis(tensor, [1], [0])`.** Move the chosen qubit's axis to the front. Now the first axis is qubit 1, and the other two are qubit 0 and qubit 2:

```
[[[1, 2], [5, 6]],      <- qubit 1 = 0
 [[3, 4], [7, 8]]]      <- qubit 1 = 1
```

**Step 3: `reshape(2, -1)`.** Flatten everything except the first axis. The `-1` means "work out this size yourself" (here 4):

```
[[1, 2, 5, 6],          <- row for qubit 1 = 0
 [3, 4, 7, 8]]          <- row for qubit 1 = 1
```

Look at the columns. The first column is `[1, 3]`, which is index 0 and index 2, the pair that differs only in qubit 1. The second column is `[2, 4]`, which is index 1 and index 3, and so on. Each column is one group.

**Step 4: `gate @ tensor`.** Multiply by `X`. It swaps the two rows:

```
[[3, 4, 7, 8],
 [1, 2, 5, 6]]
```

**Step 5: undo.** Reshape back to `(2, 2, 2)`, move the axis back with the second `moveaxis`, and flatten with `reshape(-1)`:

```
[3, 4, 1, 2, 7, 8, 5, 6]
```

That is exactly the answer we predicted. Using the full `I (x) X (x) I` matrix on the same vector gives the same list, which you can check yourself with `np.kron`.

#### Which qubit is which

`qubit_indices` is a list, and the order you give is the order the gate sees the qubits. For `CNOT` the first qubit is the control. Take `|100>` (qubit 0 is 1):

- `apply_multi_gate(CNOT, [0, 2])`: control is qubit 0, which is 1, so qubit 2 flips. The result is `|101>`.
- `apply_multi_gate(CNOT, [2, 0])`: control is qubit 2, which is 0, so nothing happens. The result is `|100>`.

Internally, `np.moveaxis(tensor, qubit_indices, range(len(qubit_indices)))` puts the first listed qubit on the first axis, the second on the second, and so on. The gate's rows are ordered the same way, so `[2, 0]` means "qubit 2 is the control". The second `moveaxis` swaps the two lists to move the axes back.

#### Why it is cheaper

The gate matrix is 2^k x 2^k, where k is the number of qubits it acts on. The reshape and `moveaxis` calls only change how NumPy looks at the data, so they are nearly free. The multiplication costs about 2^k x 2^n operations, not 2^n x 2^n. For one qubit on a 16-qubit register the table is 2 x 32,768 and the gate is 2 x 2, instead of a 65,536 x 65,536 matrix.

### Shortcuts shared by both classes

```python
class _GateAndMeasureShortcuts:
    """Methods that QVector and SubRegister share.

    The class using this must have apply_multi_gate and measure_qubits. Everything
    here is a small wrapper around those two.
    """

    def apply_gate(self, gate, qubit_index):
        """Apply a one-qubit gate to one qubit."""
        self.apply_multi_gate(gate, [qubit_index])

    def apply_controlled_gate(self, gate, control_index, target_index):
        """Apply a gate to the target qubit only when the control qubit is 1."""
        if control_index == target_index:
            raise ValueError("Control and target must be different qubits.")
        self.apply_multi_gate(controlled(gate), [control_index, target_index])

    def measure_into(self, qubit_indices, classical_register, classical_indices=None):
        """Measure some qubits and store the bits in a ClassicalRegister."""
        bits = self.measure_qubits(qubit_indices)
        if classical_indices is None:
            classical_indices = range(len(bits))
        classical_register.write(classical_indices, bits)
        return bits
```

`QVector` and `SubRegister` both need `apply_gate`, `apply_controlled_gate` and `measure_into`, and they would be word for word identical in each. So they are written once here, and both classes inherit them. They only work because each class provides `apply_multi_gate` and `measure_qubits`. A single-qubit gate is just a multi-qubit gate with a list of one index, and a controlled gate is `apply_multi_gate` with `controlled(gate)` on `[control, target]`.

### Subregisters

```python
def select(self, offset, num_qubits, name=None):
    """Return a SubRegister of adjacent qubits, starting at offset."""
    if num_qubits <= 0:
        raise ValueError("Selection must contain at least one qubit.")

    if offset < 0 or offset + num_qubits > self.n_qubits:
        raise IndexError("Selection is out of range.")

    indices = range(offset, offset + num_qubits)

    return SubRegister(self, indices, name=name)
```

`select(offset, num_qubits)` returns a `SubRegister` for the qubits `offset, offset+1, ...`. Note that it creates no new amplitudes.

```python
class SubRegister(_GateAndMeasureShortcuts):
    """A window onto some qubits of a QVector.

    Local qubit i is qubit indices[i] of the parent. Every operation changes the
    numbers to the parent's numbering and lets the parent do the work.
    """

    def __init__(self, parent, indices, name=None):
        """Point at the given qubits of a QVector."""
        self.parent = parent
        self.indices = list(indices)
        self.name = name or "Unnamed SubRegister"

        if len(self.indices) == 0:
            raise ValueError("SubRegister cannot be empty.")

        if len(set(self.indices)) != len(self.indices):
            raise ValueError("Qubit indices must be unique.")

        if any(i < 0 or i >= len(parent) for i in self.indices):
            raise IndexError("Invalid subregister indices.")

    def __len__(self):
        """Return the number of qubits in the window."""
        return len(self.indices)

    def __repr__(self):
        """Return a short description."""
        return (
            f"SubRegister(name={self.name!r}, "
            f"parent={self.parent.name!r}, "
            f"indices={self.indices})"
        )

    def apply_multi_gate(self, gate, qubit_indices, validate=True):
        """Apply a gate to some qubits of this window, in the order given."""
        qubit_indices = _check_indices(qubit_indices, len(self), "subregister qubit")

        original_indices = [self.indices[q] for q in qubit_indices]

        self.parent.apply_multi_gate(gate, original_indices, validate=validate)

    def measure(self):
        """Measure every qubit in this window and return the bits."""
        return self.parent.measure_qubits(self.indices)

    def measure_qubits(self, qubit_indices):
        """Measure only some qubits of this window and return their bits."""
        qubit_indices = _check_indices(qubit_indices, len(self), "subregister qubit")
        return self.parent.measure_qubits([self.indices[q] for q in qubit_indices])

    def select(self, offset, num_qubits, name=None):
        """Return a smaller window inside this one."""
        if num_qubits <= 0:
            raise ValueError("Selection must contain at least one qubit.")

        if offset < 0 or offset + num_qubits > len(self):
            raise IndexError("Selection is out of range.")

        selected_indices = self.indices[offset : offset + num_qubits]

        return SubRegister(self.parent, selected_indices, name=name)
```

A subregister stores only a list called `indices`, the numbers of the parent's qubits it points at. Local qubit `i` is parent qubit `indices[i]`. Every method translates and passes the work to the parent:

```python
original_indices = [self.indices[q] for q in qubit_indices]
self.parent.apply_multi_gate(gate, original_indices, validate=validate)
```

Try it. With a 4-qubit register `R`, `S = R.select(1, 2)` has `indices == [1, 2]`. Applying `X` to local qubit 1 of `S` flips parent qubit 2, and the state vector ends up with its single non-zero entry at index 2, which is `|0010>`. Nested selects work the same way: `select` on a subregister slices its own `indices` list, and the new `SubRegister` points at the same root `QVector`, so there is never a chain of parents to follow.

Why a view and not a copy? Because quantum states can't be split. If `R` holds a Bell pair and you copy qubit 0 into its own register, you've lost the entanglement and the correlation with qubit 1. A view keeps every qubit inside the one state vector, so measuring one qubit through its subregister collapses the other, as it should.

### Measurement

Measurement is the hardest function in the file, so here it is with a worked example. First the code:

```python
def _measure_indices(state, n_qubits, indices, rng=None):
    """Measure some qubits of a state and collapse it.

    The outcome bits come back in the order the indices were given. The steps are:
    1. For every basis state, work out the number made by the measured qubits.
    2. Add up |amplitude|**2 for all basis states that give the same number. That
       is the probability of each outcome.
    3. Pick one outcome at random with those probabilities.
    4. Set every amplitude that disagrees with the outcome to zero and rescale the
       rest so the norm is 1.

    Returns the new state and the outcome bits. The state passed in is not changed.
    """
    indices = _check_indices(indices, n_qubits)

    basis = np.arange(2**n_qubits)
    outcome_of = np.zeros_like(basis)
    for q in indices:
        outcome_of = (outcome_of << 1) | ((basis >> (n_qubits - 1 - q)) & 1)

    raw = np.bincount(outcome_of, weights=np.abs(state) ** 2, minlength=2 ** len(indices))
    total = raw.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("State has invalid measurement probabilities.")

    rng = rng if rng is not None else np.random
    outcome_index = int(rng.choice(len(raw), p=raw / total))
    outcome_bits = [int(b) for b in f"{outcome_index:0{len(indices)}b}"]

    collapsed = np.where(outcome_of == outcome_index, state, 0) / np.sqrt(raw[outcome_index])
    return collapsed.astype(np.complex128), outcome_bits
```

The steps, using the Bell state `(|00> + |11>)/sqrt(2)` and measuring qubit 0 only:

**1. Which outcome does each basis state belong to?** `basis = np.arange(4)` is `[0, 1, 2, 3]`. For each measured qubit `q` the code pulls out that bit of every index with `(basis >> (n_qubits - 1 - q)) & 1`. The shift is `n - 1 - q` because qubit 0 is the leftmost bit. Then `outcome_of << 1 | bit` appends it, building the measured bits into one number. Measuring just qubit 0 gives `outcome_of = [0, 0, 1, 1]`: indices 0 and 1 have qubit 0 equal to 0, indices 2 and 3 have it equal to 1.

If you measure several qubits the order matters. Measuring `[1, 0]` of a 2-qubit register gives `outcome_of = [0, 2, 1, 3]`, because the bits are collected in the order you listed them: qubit 1 becomes the high bit of the outcome.

**2. Probability of each outcome.** `np.bincount(outcome_of, weights=|state|^2)` adds up the probabilities of all basis states that share an outcome. In the Bell state the amplitudes are `[0.707, 0, 0, 0.707]`, so `raw = [0.5, 0.5]`. A single line replaces a loop over all 2^n states. (The earlier version used a Python loop, and measuring 16 qubits took about 460 ms.)

**3. Pick one.** `rng.choice(len(raw), p=raw / total)` draws an outcome with those probabilities. The division by `total` is only there so tiny rounding errors can't make the probabilities add up to 0.9999999.

**4. Collapse.** `np.where(outcome_of == outcome_index, state, 0)` keeps the amplitudes that agree with the outcome and zeroes the rest. Then dividing by `sqrt(raw[outcome_index])` rescales so the norm is 1 again. Say the outcome was 1: the kept vector is `[0, 0, 0, 0.707]`, and dividing by `sqrt(0.5) = 0.707` gives `[0, 0, 0, 1]`. The state is now `|11>`. Qubit 1 collapsed too, even though only qubit 0 was measured, and that is entanglement showing up in the code.

The function returns the new vector and the bits, and doesn't change anything itself. The two methods that use it store the result:

```python
def measure(self):
    """Measure every qubit, collapse the state and return the bits."""
    self.state, bits = _measure_indices(
        self.state, self.n_qubits, range(self.n_qubits), self.rng
    )
    return bits
```

```python
def measure_qubits(self, qubit_indices):
    """Measure only the given qubits and return their bits. The other qubits stay quantum."""
    self.state, bits = _measure_indices(
        self.state, self.n_qubits, qubit_indices, self.rng
    )
    return bits
```

`measure()` is `measure_qubits` on all of them. `SubRegister.measure_qubits` translates its local numbers to the parent's and calls the same method, so measuring a subregister collapses only what it points at, plus whatever those qubits are entangled with.

## 6. assembler.py

This is the biggest file, and the one that looks most like a small compiler. It turns text into a list of checked instruction objects. There are three stages, and each one only has to worry about its own kind of mistake:

| Stage | Question it answers | Example of what it catches |
|---|---|---|
| Tokenizer | Is every character part of a word I know? | `APPLY H @` |
| Parser | Do the words form a valid instruction? | `APPLY H` (no target) |
| Checker | Do the names and sizes make sense? | `APPLY H Q9` (no such register) |

### Limits and keywords

```python
DEFAULT_QUBITS = 8
DEFAULT_MAX_QUBITS = 20
MAX_MATRIX_QUBITS = 10

KEYWORDS = {
    "INITIALIZE", "SELECT", "APPLY", "MEASURE", "DUMP", "STATE",
    "INIT", "SEL", "MEAS",
    "CONCAT", "TENSOR", "INVERSE", "CONTROLLED",
    "IF", "THEN", "ELSE", "WHILE",
}
MACRO_ARITY = {"CONCAT": 2, "TENSOR": 2, "INVERSE": 1, "CONTROLLED": 1}
```

`KEYWORDS` is the set of reserved words (including the short forms `INIT`, `SEL`, `MEAS`). `MACRO_ARITY` says how many matrix operands each macro takes: `CONCAT` and `TENSOR` take two, `INVERSE` and `CONTROLLED` take one. The parser uses it, and so there's no separate code for each macro.

### Errors

```python
class AsmError(Exception):
    """One problem in a program, with the line it came from."""

    def __init__(self, message, line=None):
        """Store the message and the line number."""
        super().__init__(message)
        self.message = message
        self.line = line

    def __str__(self):
        """Return the message with its line number in front."""
        return f"line {self.line}: {self.message}" if self.line else self.message
```

```python
class AssemblyError(Exception):
    """Raised by assemble(). The list of every AsmError found is in .errors."""

    def __init__(self, errors):
        """Keep the list of errors and join their messages."""
        self.errors = list(errors)
        super().__init__("\n".join(str(e) for e in self.errors))
```

`AsmError` is one problem, with its message and the line it came from. `AssemblyError` is what `assemble()` raises at the end, and it carries the whole list in `.errors`. That's how one run can show you every mistake instead of only the first. (The emulator reuses `AsmError` for run-time failures: `ExecutionError` is a subclass.)

### The instruction objects

Each line of source ends up as one small object. They are `dataclass`es, which means Python writes the constructor and the printing for you.

```python
@dataclass
class MatRef:
    """A matrix operand. It is either a name or an inline rotation.

    For a name like H, CNOT, I4 or U1, name is that text and angle is None.
    For R(theta), name is "R" and angle is theta in radians. text keeps the original
    spelling for error messages.
    """
    name: Optional[str] = None
    angle: Optional[float] = None
    text: str = ""


@dataclass
class Initialize:
    """INITIALIZE name [size | [bits]]. Creates a register, or resets one that exists."""
    line: int
    name: str
    size: Optional[int] = None
    bits: Optional[List[int]] = None


@dataclass
class Select:
    """SELECT dest src offset count. Names a group of adjacent qubits."""
    line: int
    dest: str
    src: str
    offset: int
    count: int


@dataclass
class Apply:
    """APPLY matrix target. Multiplies the target's state by the matrix."""
    line: int
    matrix: MatRef
    target: str


@dataclass
class MatrixOp:
    """dest CONCAT|TENSOR|INVERSE|CONTROLLED operands. Builds a new matrix from existing ones."""
    line: int
    dest: str
    op: str
    args: List[MatRef]


@dataclass
class Measure:
    """MEASURE target result. Measures the target and stores the bits in result."""
    line: int
    target: str
    result: str


@dataclass
class Dump:
    """STATE target (or DUMP target). Shows the state of a register without changing it."""
    line: int
    target: str


@dataclass
class If:
    """IF (result ==|!= bits) THEN then_body [ELSE else_body]. The op field is "==" or "!="."""
    line: int
    result: str
    op: str
    bits: List[int]
    then_body: list
    else_body: list = field(default_factory=list)


@dataclass
class While:
    """WHILE (result ==|!= bits) { body }. Repeats the body while the condition holds."""
    line: int
    result: str
    op: str
    bits: List[int]
    body: list


@dataclass
class Program:
    """What the assembler returns: the checked instructions, ready for the emulator."""
    instructions: list
    source: str = ""
```

Read them against the grammar:

- `INITIALIZE R 2` becomes `Initialize(name="R", size=2)`. With a bit pattern the same object has `bits=[0, 1]` instead.
- `SELECT A R 0 1` becomes `Select(dest="A", src="R", offset=0, count=1)`.
- `APPLY H A` becomes `Apply(matrix=MatRef(name="H"), target="A")`. `MatRef` exists because a matrix operand is either a name or an inline `R(theta)`, and `angle` is set only in the second case.
- `U TENSOR H H` becomes `MatrixOp(dest="U", op="TENSOR", args=[...])`. All four macros share this one class, and `op` says which.
- `IF` and `WHILE` hold lists of more instruction objects (`then_body`, `else_body`, `body`). That's what makes the result a tree and not a flat list.

Every object has a `line` so that later stages can say where a problem is.

### Stage 1: the tokenizer

A token is a small piece of text with a kind:

```python
@dataclass
class Token:
    """One word of the source, with the line and column it was found at.

    The kind is one of NAME (APPLY, R, Q0), INT (2), BITS ([0110]), CALL (R(pi/4)),
    OP (== or !=) or PUNCT (a parenthesis or brace).
    """
    kind: str
    text: str
    line: int
    col: int
```

The kinds are:

| Kind | Looks like | Example |
|---|---|---|
| `NAME` | letters, digits, underscore | `APPLY`, `R`, `Q0` |
| `INT` | digits | `2` |
| `BITS` | square brackets | `[0110]` |
| `CALL` | a name followed by parentheses | `R(pi/4)` |
| `OP` | `==` or `!=` | `==` |
| `PUNCT` | `(` `)` `{` `}` | `{` |

The patterns that recognize them:

```python
_NAME = re.compile(r"[A-Za-z_]\w*")
_CALL = re.compile(r"([A-Za-z_]\w*)[ \t]*\(([^()]*)\)")
_CALL_START = re.compile(r"([A-Za-z_]\w*)[ \t]*\(")
_BITS = re.compile(r"\[[^\]\n]*\]")
_INT = re.compile(r"\d+")
_OP = re.compile(r"==|!=")
_SIMPLE_TOKENS = (("BITS", _BITS), ("OP", _OP), ("NAME", _NAME), ("INT", _INT))
```

These are regular expressions. `_NAME` means "a letter or underscore, then any number of letters, digits or underscores". `_BITS` means "`[`, then anything that isn't `]` or a newline, then `]`". Note that `[012]` is accepted as a `BITS` token. The tokenizer doesn't check the contents, and the parser does, so the error can say "invalid bit pattern [012]" and not just "unexpected character".

```python
def _strip_comment(raw_line):
    """Remove a // or # comment from the end of a source line."""
    return re.split(r"//|#", raw_line, maxsplit=1)[0]
```

This splits the line at the first `//` or `#` and keeps what comes before it.

```python
def _scan_token(text, pos, line_no):
    """Read one token starting at text[pos]. Returns the token and the position after it."""
    word_call = _CALL.match(text, pos)
    if word_call and word_call.group(1).upper() not in KEYWORDS:
        return Token("CALL", word_call.group(0), line_no, pos + 1), word_call.end()

    unclosed = _CALL_START.match(text, pos)
    if unclosed and unclosed.group(1).upper() not in KEYWORDS:
        raise _SkipRestOfLine(f"malformed gate call {text[pos:].strip()!r}: check the parentheses", line_no)

    for kind, pattern in _SIMPLE_TOKENS:
        match = pattern.match(text, pos)
        if match:
            return Token(kind, match.group(0), line_no, pos + 1), match.end()

    if text[pos] in "(){}":
        return Token("PUNCT", text[pos], line_no, pos + 1), pos + 1
    raise AsmError(f"unexpected character {text[pos]!r}", line_no)
```

Reads one token starting at position `pos`. The order of the attempts matters:

1. **`CALL` first.** The regex `name ( ... )` would also match `IF (RES == [1])` and `WHILE (RES != [1])`, which are not gate calls. That's why the code checks `word_call.group(1).upper() not in KEYWORDS`: if the word is a keyword, it isn't a call.
2. **Unclosed call.** `R(pi/4` has an opening parenthesis and no closing one. That's reported as a malformed call, and `_SkipRestOfLine` tells the caller to drop the rest of the line, since everything after a broken parenthesis is going to be nonsense.
3. **The simple kinds.** `BITS`, `OP`, `NAME`, `INT`, in that order. `OP` comes before the single characters so that `==` isn't read as two separate things.
4. **Single punctuation characters.**
5. **Anything else** is an error: `unexpected character '@'`.

Each token records `col = pos + 1`, so the column is 1-based.

```python
def tokenize(source):
    """Cut source text into tokens. Returns the tokens and any errors found on the way."""
    tokens, errors = [], []
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        text = _strip_comment(raw_line)
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            try:
                token, pos = _scan_token(text, pos, line_no)
                tokens.append(token)
            except _SkipRestOfLine as exc:
                errors.append(exc)
                break
            except AsmError as exc:
                errors.append(exc)
                pos += 1
    return tokens, errors
```

The loop skips whitespace, scans a token, and appends it. If `_scan_token` raises an ordinary `AsmError`, the error is recorded and the loop moves one character forward and keeps going. If it raises `_SkipRestOfLine`, the error is recorded and the loop leaves that line. Either way the function returns both the tokens and the errors.

For the line `APPLY R(pi/4) Q0   // rotate`, the tokenizer produces three tokens:

```
NAME  'APPLY'     line 1  col 1
CALL  'R(pi/4)'   line 1  col 7
NAME  'Q0'        line 1  col 15
```

The comment is gone before any scanning happens.

### Angles

`R(pi/4)` has an expression inside the parentheses, and it has to be evaluated safely. The obvious way would be Python's `eval()`, but `eval` runs arbitrary code, so a program containing `R(__import__('os').system('...'))` would run commands on your computer. This avoids it.

```python
_BINARY_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.Pow: operator.pow}
```

```python
def eval_angle(expression):
    """Evaluate an angle like pi/4, 3*pi/2 or -pi and return it in radians.

    Only numbers, pi, + - * / ** and parentheses are allowed. It never calls eval(),
    so a program cannot run code through an angle.
    """
    expression = expression.strip().replace("π", "pi")
    if not expression:
        raise ValueError("empty angle")

    def walk(node):
        """Work out one node of the parsed expression."""
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id.lower() == "pi":
            return math.pi
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            return _BINARY_OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        raise ValueError(f"unsupported expression {expression!r}")

    try:
        return walk(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"bad angle {expression!r}") from exc
```

`ast.parse(expression, mode="eval")` turns the text into a syntax tree without running anything. For `3*pi/2` the tree is:

```
BinOp(
    left=BinOp(left=Constant(3), op=Mult, right=Name('pi')),
    op=Div,
    right=Constant(2))
```

The inner function `walk` goes through the tree and only accepts a short list of node types: numbers, the name `pi`, the operators `+ - * / **`, and unary minus or plus. Anything else (a function call, an attribute, a different name) hits the final `raise ValueError`. So `walk` computes `(3 * pi) / 2` by evaluating the leaves and applying the operator table `_BINARY_OPS`. This is a tiny interpreter that can't do anything except arithmetic. (The test file checks that `__import__('os')`, `foo` and `1/0` are all rejected.)

### Stage 2: the parser

The parser walks the token list with a position counter `pos`. Its job is to decide which instruction each group of tokens is, and to build the objects.

```python
def __init__(self, tokens):
    """Start at the first token with no errors."""
    self.tokens = tokens
    self.pos = 0
    self.errors = []

def peek(self):
    """Return the next token without using it, or None at the end."""
    return self.tokens[self.pos] if self.pos < len(self.tokens) else None

def advance(self):
    """Take the next token."""
    token = self.tokens[self.pos]
    self.pos += 1
    return token

def skip_rest_of_line(self, line):
    """Throw away the rest of a broken line so parsing can continue."""
    while self.peek() is not None and self.peek().line == line and self.peek().text not in ("{", "}"):
        self.pos += 1

def next_operand(self, line, what, kinds=None):
    """Take the next token. It must be on the same line and, if kinds is given, of one of those kinds."""
    token = self.peek()
    if token is None or token.line != line:
        raise AsmError(f"missing operand: expected {what}", line)
    if kinds and token.kind not in kinds:
        raise AsmError(f"expected {what}, found {token.text!r}", line)
    return self.advance()

def next_name(self, line, what):
    """Take a name that is not a reserved word and return its text."""
    token = self.next_operand(line, what, {"NAME"})
    if token.text.upper() in KEYWORDS:
        raise AsmError(f"{token.text!r} is a reserved word and cannot be used as {what}", line)
    return token.text

def next_integer(self, line, what):
    """Take an integer and return it."""
    return int(self.next_operand(line, what, {"INT"}).text)

def next_bits(self, line, what="a bit pattern like [10]"):
    """Take a bit pattern like [10] and return it as a list like [1, 0]."""
    token = self.next_operand(line, what, {"BITS"})
    return self.bits_from(token, line)

@staticmethod
def bits_from(token, line):
    """Turn a token like [0110] into [0, 1, 1, 0]. Anything other than 0 and 1 is an error."""
    digits = token.text[1:-1]
    if not digits or set(digits) - {"0", "1"}:
        raise AsmError(f"invalid bit pattern {token.text}: use only 0 and 1, e.g. [0110]", line)
    return [int(c) for c in digits]
```

First, the helpers for walking the tokens:

- `peek()` looks at the next token without using it. `advance()` takes it.
- `next_operand(line, what, kinds)` is the workhorse. It takes the next token, and requires that it's on the same line as the instruction (otherwise `missing operand: expected ...`) and that its kind is one of the allowed ones (otherwise `expected ..., found ...`). The `what` text becomes part of the error message.
- `next_name`, `next_integer` and `next_bits` are `next_operand` for one kind each. `next_name` also rejects keywords, so you can't call a register `APPLY`.
- `bits_from` converts a token like `[0110]` to the list `[0, 1, 1, 0]` and rejects anything but 0 and 1. Here the contents of the brackets are finally checked.

```python
def next_matrix(self, line, what="a matrix"):
    """Take a matrix operand: a name like H or U1, or a rotation like R(pi/4)."""
    token = self.next_operand(line, what, {"NAME", "CALL"})
    if token.kind == "CALL":
        call = _CALL.match(token.text)
        if call.group(1).upper() != "R":
            raise AsmError(f"unknown parameterised gate {call.group(1)!r} (only R(theta) exists)", line)
        try:
            return MatRef(name="R", angle=eval_angle(call.group(2)), text=token.text)
        except ValueError as exc:
            raise AsmError(str(exc), line)
    if token.text.upper() in KEYWORDS:
        raise AsmError(f"{token.text!r} is a reserved word, expected {what}", line)
    return MatRef(name=token.text, text=token.text)
```

A matrix operand is either a name or a `CALL`. For a call it checks the name is `R` (the only parameterized gate that exists), evaluates the angle with `eval_angle`, and returns a `MatRef` with `angle` set. Errors from `eval_angle` are converted into `AsmError` so they get a line number.

```python
def expect(self, punct, line):
    """Take the punctuation mark punct, or raise an error if it is not next."""
    token = self.peek()
    if token is None or token.line != line or token.text != punct:
        raise AsmError(f"expected '{punct}'", line)
    self.pos += 1
```

```python
def finish_statement(self, line):
    """Check nothing is left on the line, except ELSE or a closing brace."""
    token = self.peek()
    if token is not None and token.line == line and token.text.upper() != "ELSE" and token.text != "}":
        raise AsmError(f"unexpected extra operand {token.text!r}", line)
```

`expect` consumes a specific punctuation mark or fails. `finish_statement` checks that nothing is left over on the line: `APPLY H R extra` fails with `unexpected extra operand 'extra'`. It lets `ELSE` and `}` through, because those can legally follow a one-line statement.

Now the main loop:

```python
def block(self, top_level=False):
    """Parse statements until a closing brace, or until the end of the program at top level."""
    body = []
    while True:
        token = self.peek()
        if token is None:
            if not top_level:
                last_line = self.tokens[-1].line if self.tokens else None
                self.errors.append(AsmError("missing closing '}'", last_line))
            return body
        if token.text == "}":
            if not top_level:
                return body
            self.errors.append(AsmError("unmatched '}'", token.line))
            self.pos += 1
            continue
        start = self.pos
        try:
            body.append(self.statement())
        except AsmError as exc:
            self.errors.append(exc)
            self.skip_rest_of_line(token.line)
            if self.pos == start:
                self.pos += 1
```

`block()` parses statements until it reaches the closing `}` (or the end of the file at top level). The important part is the `try/except`: if a statement raises an `AsmError`, the error is saved, `skip_rest_of_line` throws away the remaining tokens of that line, and the loop continues with the next line. That's the error recovery that lets one run report many errors. The `if self.pos == start` check makes sure the loop always moves forward, so a bad token can never cause an infinite loop.

```python
def statement(self):
    """Parse one instruction and return its object."""
    first = self.advance()
    line, word = first.line, first.text.upper()
    if first.kind != "NAME":
        raise AsmError(f"unexpected {first.text!r}; an instruction must start with a name", line)

    handlers = {
        "INITIALIZE": self.parse_initialize, "INIT": self.parse_initialize,
        "SELECT": self.parse_select, "SEL": self.parse_select,
        "APPLY": self.parse_apply,
        "MEASURE": self.parse_measure, "MEAS": self.parse_measure,
        "DUMP": self.parse_dump,
        "STATE": self.parse_dump,
        "IF": self.parse_if,
        "WHILE": self.parse_while,
    }
    if word in handlers:
        return handlers[word](line)
    if word in KEYWORDS:
        raise AsmError(f"{first.text!r} is not valid here", line)
    return self.parse_matrix_definition(first)
```

`statement()` reads the first token of the instruction and picks what to do with a dictionary of handlers: `INITIALIZE` and its short form `INIT` both go to `parse_initialize`, `STATE` and `DUMP` both go to `parse_dump`, and so on. If the word isn't in the dictionary and isn't a keyword, it's assumed to be the name of a new matrix, as in `U TENSOR H H`, and goes to `parse_matrix_definition`.

The handlers are all short and look alike:

```python
def parse_initialize(self, line):
    """Parse INITIALIZE name [size | [bits]]."""
    node = Initialize(line, self.next_name(line, "a register name"))
    following = self.peek()
    if following is not None and following.line == line:
        if following.kind == "INT":
            node.size = int(self.advance().text)
        elif following.kind == "BITS":
            node.bits = self.bits_from(self.advance(), line)
        else:
            raise AsmError(f"INITIALIZE expects a size or a bit pattern like [0101], found {following.text!r}", line)
    self.finish_statement(line)
    return node
```

```python
def parse_select(self, line):
    """Parse SELECT dest src offset count."""
    dest = self.next_name(line, "a subregister name")
    src = self.next_name(line, "a source register")
    offset = self.next_integer(line, "an OFFSET (integer)")
    count = self.next_integer(line, "NUMQUBITS (integer)")
    self.finish_statement(line)
    return Select(line, dest, src, offset, count)
```

```python
def parse_apply(self, line):
    """Parse APPLY matrix target."""
    matrix = self.next_matrix(line, "a matrix to apply")
    target = self.next_name(line, "a target register")
    self.finish_statement(line)
    return Apply(line, matrix, target)
```

```python
def parse_measure(self, line):
    """Parse MEASURE target result."""
    target = self.next_name(line, "a register to measure")
    result = self.next_name(line, "a result variable")
    self.finish_statement(line)
    return Measure(line, target, result)
```

```python
def parse_dump(self, line):
    """Parse STATE target or DUMP target."""
    target = self.next_name(line, "a register to display")
    self.finish_statement(line)
    return Dump(line, target)
```

`parse_initialize` is the only one with a choice: after the name there may be nothing, an `INT` (the size) or a `BITS` token (the starting state). The others read their operands in order and build the object.

```python
def parse_matrix_definition(self, name_token):
    """Parse a line like U TENSOR H H, where the new matrix name comes first."""
    line = name_token.line
    op_token = self.peek()
    if op_token is None or op_token.line != line or op_token.text.upper() not in MACRO_ARITY:
        raise AsmError(f"unknown instruction {name_token.text!r}", line)
    self.advance()
    op = op_token.text.upper()
    args = [self.next_matrix(line) for _ in range(MACRO_ARITY[op])]
    self.finish_statement(line)
    return MatrixOp(line, name_token.text, op, args)
```

Here `name_token` is the new matrix name, like `U`. The next word must be one of the four macros. Then it reads exactly `MACRO_ARITY[op]` matrices, using a list comprehension, which is why a single method covers all four macros.

Now the control flow:

```python
def parse_condition(self, line):
    """Parse ( RES == [10] ) and return the name, the operator and the bits."""
    self.expect("(", line)
    result = self.next_name(line, "a result variable")
    op = self.next_operand(line, "'==' or '!='", {"OP"}).text
    bits = self.next_bits(line)
    self.expect(")", line)
    return result, op, bits
```

```python
def parse_branch(self, line):
    """Parse what follows THEN or ELSE: a { block } or a single statement."""
    token = self.peek()
    if token is None:
        raise AsmError("missing statement after THEN/ELSE", line)
    if token.text == "{":
        self.pos += 1
        body = self.block()
        if self.peek() is not None and self.peek().text == "}":
            self.pos += 1
        return body
    return [self.statement()]
```

```python
def parse_if(self, line):
    """Parse IF (condition) THEN branch [ELSE branch]."""
    result, op, bits = self.parse_condition(line)
    then_word = self.next_operand(line, "THEN", {"NAME"})
    if then_word.text.upper() != "THEN":
        raise AsmError(f"expected THEN, found {then_word.text!r}", line)
    then_body = self.parse_branch(line)

    else_body = []
    following = self.peek()
    if following is not None and following.kind == "NAME" and following.text.upper() == "ELSE":
        self.pos += 1
        else_body = self.parse_branch(following.line)
    return If(line, result, op, bits, then_body, else_body)
```

```python
def parse_while(self, line):
    """Parse WHILE (condition) { block }."""
    result, op, bits = self.parse_condition(line)
    token = self.peek()
    if token is None or token.text != "{":
        raise AsmError("WHILE needs a '{ ... }' body", line)
    self.pos += 1
    body = self.block()
    if self.peek() is not None and self.peek().text == "}":
        self.pos += 1
    return While(line, result, op, bits, body)
```

`parse_condition` reads `( RESULT == [bits] )`. `parse_branch` reads what follows `THEN` or `ELSE`: either a `{` and a whole block (it calls `block()` again, which is why nesting works at any depth), or a single statement turned into a one-item list. `parse_if` puts the pieces together and treats `ELSE` as optional. `parse_while` requires the `{ ... }` body.

The result for `IF (M1 == [1]) THEN APPLY X Q2 ELSE APPLY H Q2` is:

```
If(result='M1', op='==', bits=[1],
   then_body=[Apply(matrix=X, target='Q2')],
   else_body=[Apply(matrix=H, target='Q2')])
```

### Stage 3: the checker

The parser knows the grammar but not what any name means. `APPLY H Q9` is perfectly valid grammar. The checker catches it, by doing a dry run that tracks only names and sizes, never amplitudes.

```python
@dataclass
class RegisterInfo:
    """What the checker remembers about a quantum name: register or subregister, its size, and the register it lives in."""
    kind: str
    size: int
    root: str
```

```python
def builtin_qubits(name):
    """Return how many qubits a built-in matrix acts on, or None if the name is not built in.

    The built-ins are H X Y Z S T I CNOT CX CZ SWAP and the identities I2, I4, I8 and so on.
    """
    name = name.upper()
    if name in BUILTIN_GATES:
        return num_qubits(BUILTIN_GATES[name])
    match = re.fullmatch(r"I(\d+)", name)
    if match:
        n = int(match.group(1))
        if n >= 2 and n & (n - 1) == 0:
            return n.bit_length() - 1
    return None
```

`RegisterInfo` is what the checker remembers about each quantum name: whether it's a register or a subregister, how many qubits, and which top-level register it lives in (`root`). `builtin_qubits` is "how many qubits does this built-in matrix act on?": for `H` it asks `num_qubits`, and for names like `I4` it parses the number and checks it's a power of two. It returns `None` for anything that is not built in.

```python
def __init__(self, max_qubits=DEFAULT_MAX_QUBITS):
    """Start with no registers, matrices or results."""
    self.max_qubits = max_qubits
    self.registers = {}
    self.matrices = {}
    self.results = {}
    self.errors = []
```

The checker has three tables, one per namespace: quantum names, matrix names and result names. Keeping them apart is what lets `S` be a subregister and the phase gate at the same time.

```python
def run(self, body):
    """Check a list of instructions in order."""
    for node in body:
        getattr(self, "check_" + type(node).__name__)(node)
```

This is a dispatch trick used twice in the project. `type(node).__name__` is the class name, such as `"Apply"`, so `"check_" + "Apply"` is `"check_Apply"`, and `getattr(self, ...)` fetches that method. Adding a new instruction means adding its class and a `check_<Name>` method, with no `if/elif` chain to edit. (The emulator does the same with `_do_<Name>`.)

```python
def matrix_qubits(self, ref, line):
    """Return how many qubits a matrix operand acts on, or None after reporting an error."""
    if ref.angle is not None:
        return 1
    if ref.name in self.matrices:
        return self.matrices[ref.name]
    qubits = builtin_qubits(ref.name)
    if qubits is None:
        if re.fullmatch(r"I\d+", ref.name, re.IGNORECASE):
            self.report(f"{ref.name} is not a valid identity size (must be 2, 4, 8, ...)", line)
        else:
            self.report(f"unknown matrix {ref.name!r}", line)
    elif qubits > MAX_MATRIX_QUBITS:
        limit = 2 ** MAX_MATRIX_QUBITS
        self.report(f"{ref.name} is too large (operators are limited to {limit}x{limit})", line)
        return None
    return qubits
```

```python
def lookup_register(self, name, line):
    """Return what is known about a register name, or report an error if it does not exist."""
    if name not in self.registers:
        self.report(f"unknown register or subregister {name!r}", line)
    return self.registers.get(name)
```

Two lookups used by everything else. `matrix_qubits` handles all the ways a matrix can be named: an inline rotation (always 1 qubit), a user-defined matrix from the table, or a built-in. Both return `None` after reporting an error, and callers stop quietly when they get `None`, so one unknown name doesn't produce a cascade of follow-up errors.

Now one check per instruction type:

```python
def check_Initialize(self, node):
    """The size must be between 1 and the limit. A subregister cannot be initialized, and initializing a register removes the subregisters that pointed into it."""
    existing = self.registers.get(node.name)
    if existing is not None and existing.kind == "subregister":
        self.report(f"{node.name!r} is a subregister; it cannot be re-initialized", node.line)
        return
    if node.bits is not None:
        size = len(node.bits)
    else:
        size = node.size if node.size is not None else DEFAULT_QUBITS
    if size < 1:
        self.report("a register needs at least 1 qubit", node.line)
        return
    if size > self.max_qubits:
        self.report(f"register of {size} qubits exceeds the emulator limit of {self.max_qubits}", node.line)
        return
    stale = [n for n, info in self.registers.items() if info.kind == "subregister" and info.root == node.name]
    for name in stale:
        del self.registers[name]
    self.registers[node.name] = RegisterInfo("register", size, root=node.name)
```

Checks the size is between 1 and the limit. It also handles two details: a subregister can't be re-initialized (it's just a name for part of something else), and re-initializing a register throws away every subregister that pointed into it, which is the `stale` list.

```python
def check_Select(self, node):
    """The source must exist, the new name must not be a register, and offset + count must fit inside the source."""
    source = self.lookup_register(node.src, node.line)
    existing = self.registers.get(node.dest)
    if existing is not None and existing.kind == "register":
        self.report(f"{node.dest!r} is already a register and cannot be overwritten", node.line)
        return
    if source is None:
        return
    if node.count < 1:
        self.report("NUMQUBITS must be at least 1", node.line)
    elif node.offset + node.count > source.size:
        last = node.offset + node.count - 1
        self.report(
            f"invalid qubit indices: {node.src}[{node.offset}..{last}] is out of range "
            f"({node.src} has {source.size} qubit(s), valid indices 0..{source.size - 1})", node.line)
    else:
        self.registers[node.dest] = RegisterInfo("subregister", node.count, source.root)
```

The source must exist, the destination must not be an existing register, and `offset + count` must fit inside the source. The error message spells out the range: `R[1..2] is out of range (R has 2 qubit(s), valid indices 0..1)`. On success, the new subregister gets the same `root` as its source, so a subregister of a subregister still points at the original register.

```python
def check_Apply(self, node):
    """The matrix and the target must exist. The matrix must fit the target exactly, or fit a whole number of times."""
    gate_qubits = self.matrix_qubits(node.matrix, node.line)
    target = self.lookup_register(node.target, node.line)
    if gate_qubits is None or target is None:
        return
    if gate_qubits > target.size or target.size % gate_qubits:
        self.report(
            f"dimension mismatch: {node.matrix.text} acts on {gate_qubits} qubit(s) "
            f"but {node.target} has {target.size}", node.line)
```

The matrix and the target must exist. Then the size rule: the gate may not be bigger than the register, and the register size must be a multiple of the gate size. That's the "tiling" rule from the language doc. `H` on 3 qubits is fine (3 % 1 is 0), `CNOT` on 3 qubits is not (3 % 2 is 1), and `CNOT` on 4 qubits is (the gate is applied twice).

```python
def check_MatrixOp(self, node):
    """Built-in names cannot be redefined, the operands must exist, CONCAT needs equal sizes, and the result must not be too big."""
    if builtin_qubits(node.dest) is not None:
        self.report(f"{node.dest!r} is a built-in operator and cannot be redefined", node.line)
        return
    sizes = [self.matrix_qubits(arg, node.line) for arg in node.args]
    if any(s is None for s in sizes):
        return
    if node.op == "CONCAT":
        if sizes[0] != sizes[1]:
            self.report(f"CONCAT operands act on different numbers of qubits ({sizes[0]} vs {sizes[1]})", node.line)
            return
        result_qubits = sizes[0]
    elif node.op == "TENSOR":
        result_qubits = sizes[0] + sizes[1]
    elif node.op == "INVERSE":
        result_qubits = sizes[0]
    else:
        result_qubits = sizes[0] + 1
    if result_qubits > MAX_MATRIX_QUBITS:
        self.report(f"operator on {result_qubits} qubits is too large (limit {MAX_MATRIX_QUBITS})", node.line)
        return
    self.matrices[node.dest] = result_qubits
```

Built-in names can't be redefined. `CONCAT` needs both operands to act on the same number of qubits, `TENSOR` adds the sizes, `INVERSE` keeps the size and `CONTROLLED` adds one qubit. The result is limited to 10 qubits, which is a 1024 x 1024 matrix, because these are real matrices that have to be stored.

```python
def check_Measure(self, node):
    """The target must exist. The result gets one bit per qubit."""
    target = self.lookup_register(node.target, node.line)
    if target is not None:
        self.results[node.result] = target.size
```

```python
def check_Dump(self, node):
    """The target must exist."""
    self.lookup_register(node.target, node.line)
```

```python
def check_condition(self, node):
    """The result must exist and the bit pattern must have the same length."""
    if node.result not in self.results:
        self.report(f"unknown result variable {node.result!r} (MEASURE into it first)", node.line)
    elif len(node.bits) != self.results[node.result]:
        self.report(
            f"cannot compare {node.result} ({self.results[node.result]} bit(s)) "
            f"with a {len(node.bits)}-bit pattern", node.line)
```

```python
def check_If(self, node):
    """Check the condition, then both branches."""
    self.check_condition(node)
    self.run(node.then_body)
    self.run(node.else_body)
```

```python
def check_While(self, node):
    """Check the condition, then the body."""
    self.check_condition(node)
    self.run(node.body)
```

`MEASURE` records that the result variable exists and how many bits it has. `check_condition` then uses that: you can only compare a result against a bit pattern of the same width. `If` checks both branches and `While` checks its body, by calling `run` recursively.

### Putting it together

```python
def assemble(source, max_qubits=DEFAULT_MAX_QUBITS, checker=None):
    """Check a program and return it as a Program, or raise AssemblyError with every error found.

    Pass an existing checker to carry on a session. The shell does this so names
    from earlier lines are still known.
    """
    tokens, errors = tokenize(source)
    parser = Parser(tokens)
    instructions = parser.parse()
    errors += parser.errors

    checker = checker or Checker(max_qubits)
    checker.run(instructions)
    errors += checker.errors

    if errors:
        errors.sort(key=lambda e: e.line or 0)
        raise AssemblyError(errors)
    return Program(instructions, source)
```

The three stages in order, collecting errors from each. If there are any, they're sorted by line and raised together. The `checker` argument is for the shell: it passes in the checker from the previous line so names defined earlier are still known.

An example of what you get back for a program with several mistakes:

```
INITIALIZE R 2
APPLY H Q9
SELECT S R 1 2
APPLY R(pi/ R
```

```
line 2: unknown register or subregister 'Q9'
line 3: invalid qubit indices: R[1..2] is out of range (R has 2 qubit(s), valid indices 0..1)
line 4: malformed gate call 'R(pi/ R': check the parentheses
line 4: missing operand: expected a matrix to apply
```

Four errors from one run, each with its line. (The last line has two messages because the broken parenthesis also leaves `APPLY` without an operand. The second message is fallout from the first. It's a known wart, listed in the design notes.)

## 7. emulator.py

The emulator takes a checked `Program` and runs it. It owns three dictionaries, one per namespace, and executes instructions one at a time by calling a method named after each instruction.

```python
@dataclass
class ExecutionResult:
    """Everything a run leaves behind: registers, results, a trace, DUMP output and the step count."""
    registers: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)
    output: list = field(default_factory=list)
    steps: int = 0

    def bits(self, name):
        """Return a measurement result as a list, like [1, 0]."""
        return self.results[name].read()

    def bitstring(self, name):
        """Return a measurement result as text, like '10'."""
        return "".join(str(b) for b in self.results[name].read())
```

`ExecutionResult` is what you get back from a run: the final registers, the measurement results, a one-line trace per instruction, the text produced by `DUMP`, and the number of steps. `bits("RES")` and `bitstring("RES")` are shortcuts for reading a result as `[1, 0]` or `"10"`.

```python
def __init__(self, seed=None, max_qubits=DEFAULT_MAX_QUBITS, max_steps=1_000_000, max_loop=10_000, on_step=None):
    """Set up the random generator, the limits and an empty state."""
    self.rng = np.random.default_rng(seed)
    self.max_qubits = max_qubits
    self.max_steps = max_steps
    self.max_loop = max_loop
    self.on_step = on_step
    self.start()
```

```python
def start(self):
    """Forget everything and start fresh."""
    self.quantum_vars = {}
    self.matrix_vars = {}
    self.classical_vars = {}
    self.result = ExecutionResult()
```

The constructor takes four settings. `seed` makes the random generator reproducible (`np.random.default_rng(seed)`, shared by every register this emulator creates). `max_steps` and `max_loop` are safety limits so a bad program can't run forever. `on_step` is a callback called after every instruction, and it's how `--steps` and the shell print the state without the emulator knowing anything about printing.

`start()` creates the three dictionaries:

- `quantum_vars`: name to `QVector` or `SubRegister`
- `matrix_vars`: name to NumPy matrix (only the ones you built with macros)
- `classical_vars`: name to `ClassicalRegister` (the measurement results)

```python
def run(self, program):
    """Run a Program or source text from a clean start."""
    self.start()
    return self.execute(program)
```

```python
def execute(self, program):
    """Run more instructions on top of the current state."""
    if isinstance(program, str):
        program = assemble(program, self.max_qubits)
    self._run_block(program.instructions)
    self.result.results = dict(self.classical_vars)
    return self.result
```

`run()` wipes everything and executes. `execute()` runs on top of what's already there, which is how the shell keeps the state between lines. Both accept either a `Program` or raw source text. The last line of `execute` copies the results into the `ExecutionResult`.

```python
def _run_block(self, instructions):
    """Run instructions in order. Problems are turned into an ExecutionError with the line number."""
    for node in instructions:
        self.result.steps += 1
        if self.result.steps > self.max_steps:
            raise ExecutionError(f"step limit of {self.max_steps} exceeded (infinite loop?)", node.line)
        handler = getattr(self, "_do_" + type(node).__name__)
        try:
            handler(node)
        except ExecutionError:
            raise
        except KeyError as exc:
            raise ExecutionError(
                f"{exc.args[0]!r} is not defined at this point "
                "(it may only be created inside an IF branch that did not run)", node.line) from None
        except (ValueError, IndexError) as exc:
            raise ExecutionError(str(exc), node.line) from exc
```

This is the main loop. For every instruction it counts a step, then finds the handler with `getattr(self, "_do_" + type(node).__name__)`, the same trick as the checker. The `try/except` turns Python errors into `ExecutionError` with the line number, so the user sees `line 7: ...` and not a NumPy traceback. The `KeyError` case is a special one. The checker treats names created inside an `IF` branch as defined afterwards, because it can't know which branch will run. If a branch doesn't run, and later code uses a name created in it, the lookup fails here, and the message says so.

```python
def _step(self, node, label):
    """Record what just happened and tell the on_step function, if there is one."""
    self.result.trace.append(label)
    if self.on_step:
        self.on_step(node, label)
```

Called by every handler after it finishes. It records the label in the trace and calls `on_step` if there is one.

```python
def _matrix(self, ref):
    """Turn a matrix operand like H, U1, I4 or R(pi/4) into a NumPy matrix."""
    if ref.angle is not None:
        return gates.R(ref.angle)
    if ref.name in self.matrix_vars:
        return self.matrix_vars[ref.name]
    name = ref.name.upper()
    if name in gates.BUILTIN_GATES:
        return gates.BUILTIN_GATES[name]
    size = int(re.fullmatch(r"I(\d+)", name).group(1))
    return gates.identity(size)
```

Turns a `MatRef` into a real matrix. The order of the lookups matters: an inline `R(theta)` first, then matrices you defined, then built-in names (upper-cased, so `h` works), and finally an identity like `I4`. Matrices you defined are looked up before built-ins. The checker already stops you from redefining a built-in, so there is no conflict either way.

### One method per instruction

```python
def _do_Initialize(self, node):
    """Create the register. If the name was already used, its old subregisters are dropped."""
    size = len(node.bits) if node.bits is not None else (node.size or DEFAULT_QUBITS)
    bits = node.bits if node.bits is not None else [0] * size

    old = self.quantum_vars.get(node.name)
    if old is not None:
        stale = [n for n, v in self.quantum_vars.items() if isinstance(v, SubRegister) and v.parent is old]
        for name in stale:
            del self.quantum_vars[name]

    register = QVector(bits, name=node.name, rng=self.rng)
    self.quantum_vars[node.name] = register
    self.result.registers[node.name] = register
    self._step(node, f"INITIALIZE {node.name}: {size} qubit(s) in |{_bits_text(bits)}>")
```

Creates the `QVector`. Starting bits are all zeros unless a pattern was given. If the name already exists, the register is replaced, so any subregisters of the old one are deleted (their parent no longer exists). The new register is also stored in `self.result.registers` so it's still available after the run.

```python
def _do_Select(self, node):
    """Make the subregister name point at part of the source register."""
    sub = self.quantum_vars[node.src].select(node.offset, node.count, name=node.dest)
    self.quantum_vars[node.dest] = sub
    self._step(node, f"SELECT {node.dest} = qubits {sub.indices} of {sub.parent.name}")
```

Creates the `SubRegister` by calling `select` on the source and stores it under the new name. It doesn't touch the state at all. It only creates a name.

```python
def _do_MatrixOp(self, node):
    """Build the new matrix and check once that it is unitary."""
    operands = [self._matrix(ref) for ref in node.args]
    if node.op == "CONCAT":
        matrix = gates.concat(operands[0], operands[1])
    elif node.op == "TENSOR":
        matrix = gates.tensor(operands[0], operands[1])
    elif node.op == "INVERSE":
        matrix = gates.inverse(operands[0])
    else:
        matrix = gates.controlled(operands[0])
    if not gates.is_unitary(matrix):
        raise ExecutionError(f"{node.dest} is not unitary", node.line)
    self.matrix_vars[node.dest] = matrix
    names = " ".join(ref.text for ref in node.args)
    self._step(node, f"{node.dest} = {node.op} {names}   ({matrix.shape[0]}x{matrix.shape[0]} matrix)")
```

Gets the operand matrices, calls the matching function from `gates.py`, and stores the result. After building, it checks that the matrix is unitary. That check happens here, once, and not on every `APPLY`. Built-in gates are trusted, so this is the only unitarity check a matrix you define ever gets.

```python
def _do_Apply(self, node):
    """Apply the matrix to the target. A matrix smaller than the target is repeated side by side across it."""
    matrix = self._matrix(node.matrix)
    target = self.quantum_vars[node.target]
    gate_qubits = gates.num_qubits(matrix)

    for first in range(0, len(target), gate_qubits):
        target.apply_multi_gate(matrix, list(range(first, first + gate_qubits)), validate=False)
    self._step(node, f"APPLY {node.matrix.text} {node.target}")
```

The one that surprises people. If the gate is as wide as the register, the loop runs once. If it's narrower, the loop repeats the gate side by side:

```
APPLY H R      with R of 4 qubits, H of 1 qubit

first = 0  -> H on qubit [0]
first = 1  -> H on qubit [1]
first = 2  -> H on qubit [2]
first = 3  -> H on qubit [3]
```

and with a 2-qubit gate on 4 qubits the loop runs twice, on `[0, 1]` and `[2, 3]`. That's the same as the tensor product `G (x) G`, but done piece by piece with the cheap method from section 5. `validate=False` skips the unitarity check, because the matrix was already known to be fine.

```python
def _do_Measure(self, node):
    """Measure the whole target, collapse it and store the bits."""
    target = self.quantum_vars[node.target]
    bits_register = ClassicalRegister(len(target), name=node.result)
    target.measure_into(list(range(len(target))), bits_register)
    self.classical_vars[node.result] = bits_register
    self._step(node, f"MEASURE {node.target} -> {node.result} = [{_bits_text(bits_register.read())}]")
```

Measures the whole target. It creates a `ClassicalRegister` with one bit for each qubit, calls `measure_into`, which samples, collapses the state and writes the bits, and stores it under the result name. Measuring again with the same result name replaces the old result.

```python
def _do_Dump(self, node):
    """Add a printout of the register to the run's output."""
    target = self.quantum_vars[node.target]
    register = target.parent if isinstance(target, SubRegister) else target
    self.result.output.append(f"DUMP {node.target}\n{format_register(register)}")
    self._step(node, f"DUMP {node.target}")
```

Adds the formatted state to the output list. When the target is a subregister it prints the parent, because a subregister has no state of its own.

### Classical control flow

```python
def _condition_holds(self, node):
    """Return True if the stored result matches the condition of an IF or WHILE."""
    equal = self.classical_vars[node.result].read() == node.bits
    return equal if node.op == "==" else not equal
```

```python
def _do_If(self, node):
    """Run the THEN branch or the ELSE branch, depending on the stored result."""
    holds = self._condition_holds(node)
    condition = f"{node.result} {node.op} [{_bits_text(node.bits)}]"
    self._step(node, f"IF {condition} is {'true -> THEN' if holds else 'false -> ELSE'} branch")
    self._run_block(node.then_body if holds else node.else_body)
```

```python
def _do_While(self, node):
    """Repeat the body while the condition holds, up to max_loop times."""
    iterations = 0
    condition = f"{node.result} {node.op} [{_bits_text(node.bits)}]"
    while self._condition_holds(node):
        iterations += 1
        if iterations > self.max_loop:
            raise ExecutionError(f"WHILE exceeded {self.max_loop} iterations", node.line)
        self._step(node, f"WHILE {condition} is true -> loop pass {iterations}")
        self._run_block(node.body)
```

`_condition_holds` reads the stored bits and compares them to the pattern with `==`, flipping the answer for `!=`. `_do_If` picks a branch and runs it with `_run_block`, so nested instructions are executed by the same loop. `_do_While` repeats the body while the condition holds, with a counter that raises an error after `max_loop` passes. That's what stops `WHILE (R == [0]) { }` from hanging the computer.

The quantum part and the classical part never mix: `MEASURE` is the only place where something quantum becomes classical, and `IF` and `WHILE` only look at classical data.

```python
def run_source(source, seed=None, **options):
    """Assemble and run source text once. Returns an ExecutionResult."""
    return Emulator(seed=seed, **options).run(source)
```

A shortcut for scripts and tests: assemble and run text in one call.

## 8. display.py

This file turns a state into readable text. It doesn't change anything.

```python
def qubit_one_probabilities(qvec):
    """Return, for each qubit, the chance of reading 1 if only that qubit were measured."""
    n = qvec.n_qubits
    probs = qvec.probabilities().reshape((2,) * n)
    result = []
    for q in range(n):
        other_axes = tuple(a for a in range(n) if a != q)
        result.append(float(probs.sum(axis=other_axes)[1]))
    return result
```

For each qubit it answers "if I measured only this qubit, what is the chance of reading 1?". The probabilities of the 2^n basis states are reshaped into an n-dimensional `(2, 2, ..., 2)` array, the same trick as in `apply_multi_gate`. Summing over every axis except `q` leaves 2 numbers: the chance that qubit `q` is 0 and the chance that it's 1. `[1]` takes the second.

```python
def entangled_qubits(qvec, tol=1e-9):
    """Return the qubits that are entangled with the rest of the register.

    A qubit is not entangled exactly when its reduced density matrix is pure, which
    means trace(rho**2) is 1. Anything lower means it is entangled.
    """
    n = qvec.n_qubits
    if n == 1:
        return []
    psi = qvec.state.reshape((2,) * n)
    entangled = []
    for q in range(n):
        columns = np.moveaxis(psi, q, 0).reshape(2, -1)
        rho = columns @ columns.conj().T
        if np.real(np.trace(rho @ rho)) < 1 - tol:
            entangled.append(q)
    return entangled
```

This is the least obvious function in the file. The question is whether a qubit is entangled with the rest of the register.

For a pure state, a qubit is not entangled exactly when its reduced density matrix is also pure. The reduced density matrix `rho` is the 2x2 matrix that describes the qubit alone, after ignoring everything else. A pure `rho` has `trace(rho^2) = 1`. A mixed one has less.

In the code, `np.moveaxis(psi, q, 0).reshape(2, -1)` puts qubit `q` first and flattens everything else into columns, giving a matrix `M` with 2 rows. Then `rho = M @ M†` is the reduced density matrix, and `np.trace(rho @ rho)` is the purity.

For the Bell state, `M = [[0.707, 0], [0, 0.707]]`, so `rho = [[0.5, 0], [0, 0.5]]` and the purity is 0.5. Both qubits are reported as entangled. For the product state `(|0> + |1>)/sqrt(2) (x) |0>`, the purity is exactly 1, and nothing is reported. The `tol` of `1e-9` absorbs rounding errors.

```python
def _number(z, eps=1e-10):
    """Write an amplitude briefly, like 0, +0.7071, +0.5000j or (+0.500+0.500j)."""
    if abs(z) < eps:
        return "0"
    if abs(z.imag) < eps:
        return f"{z.real:+.4f}"
    if abs(z.real) < eps:
        return f"{z.imag:+.4f}j"
    return f"({z.real:+.3f}{z.imag:+.3f}j)"
```

```python
def format_register(qvec, touched=None, max_terms=16, eps=1e-10):
    """Return a register as text: amplitudes, probabilities and a summary per qubit.

    touched is an optional list of qubits to mark with a star, such as the ones an
    instruction just changed.
    """
    n = qvec.n_qubits
    probabilities = qvec.probabilities()
    nonzero = [i for i in range(len(probabilities)) if probabilities[i] > eps]

    lines = [f"  {qvec.name} ({n} qubit{'s' if n != 1 else ''})"]
    for i in nonzero[:max_terms]:
        bar = "█" * max(1, round(probabilities[i] * BAR_WIDTH))
        lines.append(f"    |{i:0{n}b}>  amp {_number(qvec.state[i]):<16} P={probabilities[i]:.4f} {bar}")
    if len(nonzero) > max_terms:
        lines.append(f"    ... {len(nonzero) - max_terms} more non-zero amplitudes")

    marks = set(touched or [])
    one_prob = qubit_one_probabilities(qvec)
    shown = [f"q{q}{'*' if q in marks else ''}={p:.2f}" for q, p in enumerate(one_prob[:12])]
    if n > 12:
        shown.append("...")
    lines.append("    P(qubit=1):  " + "  ".join(shown))

    entangled = entangled_qubits(qvec)
    if entangled:
        lines.append("    entangled:   " + ", ".join(f"q{q}" for q in entangled))
    elif n > 1:
        lines.append("    entangled:   none (product state)")
    return "\n".join(lines)
```

`_number` writes an amplitude compactly: `+0.7071`, `+0.5000j`, or `(+0.500+0.500j)` when both parts are non-zero. `format_register` builds the block you see in the shell. It lists non-zero amplitudes (at most 16, then "... N more"), each with its probability and a bar made of `█` characters scaled to `BAR_WIDTH`, then the `P(qubit=1)` line, then the entanglement line. The `touched` argument adds a `*` after the qubits an instruction just changed, which is how `APPLY H A` shows `q0*=0.50`.

```python
def format_matrix(matrix, max_dim=8):
    """Return the rows of a matrix as text. Matrices bigger than max_dim are not shown."""
    dim = matrix.shape[0]
    if dim > max_dim:
        return f"    ({dim}x{dim} matrix not shown)"
    rows = ["    [" + "  ".join(f"{_number(complex(v)):>9}" for v in row) + " ]" for row in matrix]
    return "\n".join(rows)
```

```python
def step_report(emulator, node):
    """Return the text to show after an instruction, or None for IF and WHILE."""
    if isinstance(node, (If, While)):
        return None
    if isinstance(node, MatrixOp):
        return format_matrix(emulator.matrix_vars[node.dest])
    if isinstance(node, Initialize):
        target = emulator.quantum_vars[node.name]
    elif isinstance(node, Select):
        target = emulator.quantum_vars[node.dest]
    elif isinstance(node, (Apply, Measure, Dump)):
        target = emulator.quantum_vars[node.target]
    else:
        return None

    if isinstance(target, SubRegister):
        return format_register(target.parent, touched=target.indices)
    return format_register(target)
```

`format_matrix` prints a matrix as rows (and refuses above 8x8). `step_report` decides what to show after each instruction: nothing for `IF` and `WHILE`, the matrix for a macro, and for everything else the register involved. If the target was a subregister, it prints the parent with the subregister's qubits starred.

## 9. shell.py and cli.py

### The shell

The shell is a loop that reads a line, runs it and prints the state. The state lives in an `Emulator` and a `Checker` that stay alive for the whole session.

```python
def __init__(self, seed=None, steps=True):
    """Start a session. seed makes measurements repeatable."""
    self.seed = seed
    self.show_steps = steps
    self.reset()
```

```python
def reset(self):
    """Throw away all registers, matrices, results and history."""
    self.emu = Emulator(seed=self.seed, on_step=self.on_step)
    self.checker = Checker()
    self.history = []
```

```python
def on_step(self, node, label):
    """Called by the emulator after each instruction. Prints the label and the new state."""
    if not self.show_steps:
        return
    print(f"  > {label}")
    report = step_report(self.emu, node)
    if report:
        print(report)
```

`reset()` creates a fresh emulator and checker. The emulator is given `self.on_step` as its callback, so after every instruction the emulator calls back into the shell, which prints the label and the state.

```python
def run_text(self, text):
    """Check and run the typed text. If it has an error nothing changes."""
    trial_checker = copy.deepcopy(self.checker)
    try:
        program = assemble(text, checker=trial_checker)
    except AssemblyError as exc:
        print_errors(exc, one_line_input="\n" not in text.strip())
        return False
    self.checker = trial_checker
    self.history.extend(text.splitlines())
    dumps_before = len(self.emu.result.output)
    try:
        self.emu.execute(program)
    except ExecutionError as exc:
        print(f"  runtime error: {exc.message}")
        return False
    if not self.show_steps:
        for block in self.emu.result.output[dumps_before:]:
            print(block)
    return True
```

This is the shell's most important method. It copies the checker with `copy.deepcopy`, and runs the assembler against the copy. If the text has errors, the copy is thrown away and nothing has changed, which is why a typo in the shell never ruins the session. Only a clean assembly replaces `self.checker`, then the emulator executes the program. Runtime errors are printed, not raised, so the prompt keeps going.

```python
def brace_depth(text):
    """Return how many { are still open. The shell uses it to know when a block is finished."""
    code = "\n".join(re.split(r"//|#", line, maxsplit=1)[0] for line in text.splitlines())
    return code.count("{") - code.count("}")
```

How the shell knows a block is unfinished: it counts `{` minus `}` in the text so far, ignoring comments. While the count is above zero, the loop keeps reading lines with the `...` prompt.

```python
def loop(self):
    """Read lines, run them, and keep asking for more lines while a { block is open."""
    print("Quantum assembler shell  -  :help for help, :examples for demos, :quit to leave")
    pending = []
    while True:
        try:
            line = input(self.MORE if pending else self.PROMPT)
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print("\n  (input cancelled; use :quit to leave)")
            pending = []
            continue

        stripped = line.strip()
        words = stripped.split()
        if not pending and words and words[0].upper() == "STATE":
            self.cmd_state(" ".join(words[1:]))
            continue
        if not pending and (stripped.startswith(":") or stripped.lower() in ("help", "exit", "quit")):
            if stripped.lower() == "help":
                stripped = ":help"
            if stripped.lower() in ("exit", "quit") or not self.command(stripped):
                return
            continue

        pending.append(line)
        if brace_depth("\n".join(pending)) > 0:
            continue
        text, pending = "\n".join(pending), []
        if text.strip():
            self.run_text(text)
```

Reading it from the top: `input()` reads a line (the prompt is `...` if a block is open). `Ctrl-D` leaves, `Ctrl-C` cancels the current input. `STATE` and `STATE R` are handled here directly, because they work without a colon. Lines starting with `:` go to `command`. Everything else is added to `pending`, and the code only runs once the braces balance.

```python
def command(self, line):
    """Run a colon command. Returns False when the shell should quit."""
    word, _, arg = line.lstrip(":").partition(" ")
    word, arg = word.lower(), arg.strip()
    handler = {
        "help": self.cmd_help, "h": self.cmd_help, "?": self.cmd_help,
        "state": self.cmd_state, "results": self.cmd_results,
        "matrix": self.cmd_matrix, "matrices": self.cmd_matrices,
        "examples": self.cmd_examples, "example": self.cmd_example,
        "load": self.cmd_load, "save": self.cmd_save,
        "history": self.cmd_history, "reset": self.cmd_reset,
        "steps": self.cmd_steps, "seed": self.cmd_seed,
    }.get(word)
    if word in ("quit", "exit", "q"):
        return False
    if handler is None:
        print(f"  unknown command ':{word}' - type :help")
    else:
        handler(arg)
    return True
```

A dispatch table again: the command word (like `help` or `matrix`) maps to a method (`cmd_help`, `cmd_matrix`) that takes the rest of the line. Most of those methods are only a few lines each and just print things from the emulator's dictionaries. The two worth reading are `cmd_seed`, which has to give the new generator to every register that already exists, and `cmd_example`, which resets, prints the program and runs it.

```python
def adopt(self, emulator, program, source):
    """Carry on in the shell from a program that has already run."""
    self.emu = emulator
    self.emu.on_step = self.on_step
    self.checker = Checker()
    self.checker.run(program.instructions)
    self.history = source.splitlines()
```

Used by `-i`. After a file has been run, `adopt` takes over its emulator and runs the checker over the same program, so the shell knows all the names the program created.

### The command line

```python
def main(argv=None):
    """Read the command line. With no file it starts the shell, otherwise it runs the file."""
    parser = argparse.ArgumentParser(description="Quantum assembler + emulator (no file = interactive shell)")
    parser.add_argument("file", nargs="?", help="assembly program (.qasm); omit for the interactive shell")
    parser.add_argument("--steps", action="store_true", help="print the qubit state after every instruction")
    parser.add_argument("--shots", type=int, default=1, help="run N times and print a histogram of the results")
    parser.add_argument("--seed", type=int, default=None, help="seed for reproducible measurements")
    parser.add_argument("--max-qubits", type=int, default=DEFAULT_MAX_QUBITS, help=f"largest register allowed (default {DEFAULT_MAX_QUBITS})")
    parser.add_argument("-i", "--interactive", action="store_true", help="after running FILE, stay in the shell")
    args = parser.parse_args(argv)

    if args.file is None:
        Shell(seed=args.seed).loop()
        return 0
    return run_file(args)
```

`main` defines the options and picks between the two modes: no file means the shell, a file means `run_file`.

```python
def run_file(args):
    """Run a .qasm file the way the options ask for and print what happens."""
    try:
        source = Path(args.file).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        program = assemble(source, args.max_qubits)
    except AssemblyError as exc:
        print(f"{args.file}: {len(exc.errors)} error(s)", file=sys.stderr)
        for e in exc.errors:
            print(f"  {e}", file=sys.stderr)
        return 1

    seeds = np.random.SeedSequence(args.seed)
    try:
        if args.shots > 1:
            return print_histogram(args, program, seeds)
        emu = Emulator(seed=seeds, max_qubits=args.max_qubits)
        if args.steps:
            emu.on_step = lambda node, label: print_step(emu, node, label)
        result = emu.run(program)
    except ExecutionError as exc:
        print(f"runtime error: {exc}", file=sys.stderr)
        return 1

    if not args.steps:
        for block in result.output:
            print(block)
    print("== Measurement results ==")
    for name, bits in result.results.items():
        print(f"  {name} = [{', '.join(map(str, bits.read()))}]")
    if not result.results:
        print("  (none)")
    print("== Final quantum state ==")
    for reg in result.registers.values():
        print(format_register(reg))

    if args.interactive:
        shell = Shell(seed=args.seed)
        shell.adopt(emu, program, source)
        shell.loop()
    return 0
```

It reads the file (exit code 2 if it can't), assembles it (exit code 1 and all the errors printed if it fails), and then there are three paths:

- `--shots N` with N above 1 goes to `print_histogram`.
- Otherwise it runs once. With `--steps` it sets `on_step` to print after each instruction.
- After a normal run it prints the measurement results and the final state, and with `-i` it hands over to the shell.

```python
def print_histogram(args, program, seeds):
    """Run the program many times and print how often each result came up."""
    histogram = Counter()
    for child in seeds.spawn(args.shots):
        res = Emulator(seed=child, max_qubits=args.max_qubits).run(program)
        histogram[tuple((k, res.bitstring(k)) for k in sorted(res.results))] += 1
    print(f"{args.shots} shots of {args.file}")
    for key, count in sorted(histogram.items(), key=lambda kv: -kv[1]):
        label = "  ".join(f"{k}={v}" for k, v in key) or "(no measurements)"
        print(f"  {label:<30} {count:>6}  ({count / args.shots:6.1%})")
    return 0
```

For `--shots` the program is run N times and the results are counted in a `Counter`. Each shot gets its own random generator, made with `SeedSequence.spawn`. That gives N independent streams that are still all derived from the one `--seed`, so a histogram is repeatable but the shots aren't copies of each other. The key for the counter is the tuple of `(name, bits)` pairs, so a program with two `MEASURE`s gets one line per combination.

## 10. The tests

Run them with `python -m pytest -q`. There are 93 test functions, which pytest expands into 102 cases.

| File | What it covers |
|---|---|
| `test_gates_registers.py` | every gate on basis states, two-qubit gates, subregisters (also nested), measurement collapse, classical registers |
| `test_assembler.py` | tokens, angle evaluation (including rejected expressions), parser errors, checker errors, error recovery |
| `test_emulator.py` | the example programs, each checked against the result you'd expect (Bell outcomes always equal, Grover finds the marked state, teleportation recovers the state, QFT matches the DFT matrix, Deutsch-Jozsa and Bernstein-Vazirani give the right answer), plus measurement statistics, the norm after a long random circuit, seeds, tiling and runtime guards |
| `test_shell.py` | state printed after each step, state kept between lines, a bad line changing nothing, multi-line blocks, `:` commands, every example running inside the shell, file mode and its exit codes |
| `test_regressions.py` | the bugs found in the earlier review (see design-notes.md), so they can't come back |

A good way to learn the code is to break something and see which test notices. Change `second @ first` to `first @ second` in `concat` and watch what fails.

## 11. Things to try

These are small, and each one makes you use a part of the code.

1. Run `python -m quantum_emulator examples/03_bell_state.qasm --steps`, then change `H` to `X` in the line `U1 TENSOR H I2` and predict the output before running it.
2. In the shell, run `INITIALIZE R 3`, `APPLY H R`, then `STATE R`. Why are there 8 equal amplitudes, and what does `H` on a 3-qubit register do in `_do_Apply`?
3. Measure only one qubit of a Bell pair: `SELECT A R 0 1` then `MEASURE A M`. Use `STATE R` before and after. Which qubits collapse, and why does `_measure_indices` collapse both?
4. Write `R(pi/2)` and `S` as two different programs on the same register and check that they give the same state.
5. Use a deliberate mistake from each stage (a stray `@`, a missing operand, an unknown register) and see which stage reports it.
6. Add a new gate. A good first one is the square root of X. You need the matrix in `gates.py`, an entry in `BUILTIN_GATES`, and nothing else. Why is nothing else needed?
