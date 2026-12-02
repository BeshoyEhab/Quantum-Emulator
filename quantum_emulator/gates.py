"""Gate matrices and the small operations used to build new ones.

A gate on k qubits is a 2**k by 2**k matrix. Basis states go in the order
|00>, |01>, |10>, |11>, so qubit 0 is the leftmost bit.

One-qubit gates:
    I   does nothing
    X   NOT, swaps |0> and |1>
    Y   X and Z together, with an i
    Z   flips the sign of |1>
    H   Hadamard, turns |0> into an equal mix of |0> and |1>
    S   multiplies |1> by i (the same as R(pi/2))
    T   multiplies |1> by e^(i*pi/4) (the same as R(pi/4))

Two-qubit gates, where the first qubit is the control:
    CNOT   flips the second qubit when the first is 1 (CX is the same matrix)
    CZ     flips the sign of |11>
    SWAP   swaps the two qubits

The named gates are read-only, so nothing can change them by accident.
"""

import numpy as np

I = np.array([[1, 0], [0, 1]], dtype=np.complex128)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=np.complex128)
S = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128)


def R(theta):
    """Phase gate. It leaves |0> alone and multiplies |1> by e^(i*theta)."""
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=np.complex128)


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


def is_unitary(matrix, atol=1e-10):
    """Return True if the matrix is unitary: its conjugate transpose times itself is the identity."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    return np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol)


def identity(n):
    """Return the n x n identity matrix. n must be a power of two.

    The size is checked first, so a huge n fails right away instead of trying to
    use all the memory.
    """
    if n < 2 or n & (n - 1):
        raise ValueError("Operator dimension must be a power of two (2, 4, 8, ...).")
    return np.eye(n, dtype=np.complex128)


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


def tensor(a, b):
    """Return the tensor product of a and b. The matrix a acts on the first qubits and b on the ones after."""
    return np.kron(np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128))


def concat(first, second):
    """Return the matrix that runs first and then second. As matrices that is second @ first."""
    first = np.asarray(first, dtype=np.complex128)
    second = np.asarray(second, dtype=np.complex128)
    if first.shape != second.shape:
        raise ValueError("CONCAT operands must act on the same number of qubits.")
    return second @ first


def inverse(gate):
    """Return the inverse of a unitary matrix, which is its conjugate transpose. A gate followed by its inverse changes nothing."""
    return np.asarray(gate, dtype=np.complex128).conj().T


BUILTIN_GATES = {
    "I": I, "X": X, "Y": Y, "Z": Z, "H": H, "S": S, "T": T,
    "CNOT": CNOT, "CX": CX, "CZ": CZ, "SWAP": SWAP,
}

for _gate in BUILTIN_GATES.values():
    _gate.setflags(write=False)
