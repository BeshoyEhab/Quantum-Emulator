"""Text output for quantum states: amplitudes, probabilities and entanglement."""

import numpy as np

from .assembler import Apply, Dump, If, Initialize, MatrixOp, Measure, Select, While
from .registers import SubRegister

BAR_WIDTH = 16


def qubit_one_probabilities(qvec):
    """Return, for each qubit, the chance of reading 1 if only that qubit were measured."""
    n = qvec.n_qubits
    probs = qvec.probabilities().reshape((2,) * n)
    result = []
    for q in range(n):
        other_axes = tuple(a for a in range(n) if a != q)
        result.append(float(probs.sum(axis=other_axes)[1]))
    return result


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


def _number(z, eps=1e-10):
    """Write an amplitude briefly, like 0, +0.7071, +0.5000j or (+0.500+0.500j)."""
    if abs(z) < eps:
        return "0"
    if abs(z.imag) < eps:
        return f"{z.real:+.4f}"
    if abs(z.real) < eps:
        return f"{z.imag:+.4f}j"
    return f"({z.real:+.3f}{z.imag:+.3f}j)"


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


def format_matrix(matrix, max_dim=8):
    """Return the rows of a matrix as text. Matrices bigger than max_dim are not shown."""
    dim = matrix.shape[0]
    if dim > max_dim:
        return f"    ({dim}x{dim} matrix not shown)"
    rows = ["    [" + "  ".join(f"{_number(complex(v)):>9}" for v in row) + " ]" for row in matrix]
    return "\n".join(rows)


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
