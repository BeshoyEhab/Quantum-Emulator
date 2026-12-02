"""Quantum registers.

QVector holds the state of n qubits as one array of 2**n complex amplitudes, in
the order |00..0>, |00..1> up to |11..1>. Qubit 0 is the leftmost bit.

SubRegister is a window onto some qubits of a QVector. It stores no amplitudes
of its own. Gates and measurements on it are passed to the QVector, so measuring
one qubit of an entangled pair still collapses the other one.

MAX_QUBITS is a safety limit. A register of 26 qubits needs 2**26 complex numbers,
which is 1 GiB, so anything bigger is refused with a clear error. The assembler
has a lower default limit of 20 qubits for programs. This one only protects code
that uses the classes directly.
"""

import numpy as np

from .gates import controlled

MAX_QUBITS = 26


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


def _format_amplitude(a):
    """Write a complex number in its shortest readable form, like 0.707, 0.500j or (0.500+0.500j)."""
    if abs(a.imag) < 1e-10:
        return f"{a.real:.3f}"
    if abs(a.real) < 1e-10:
        return f"{a.imag:.3f}j"
    return f"({a.real:.3f}{a.imag:+.3f}j)"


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


class QVector(_GateAndMeasureShortcuts):
    """A register of n qubits, stored as 2**n complex amplitudes."""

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

    @property
    def norm(self):
        """Return the length of the state vector. It should always be 1."""
        return float(np.linalg.norm(self.state))

    def probabilities(self):
        """Return the probability of every basis state, which is the squared size of each amplitude."""
        return np.abs(self.state) ** 2

    def __len__(self):
        """Return the number of qubits."""
        return self.n_qubits

    def __repr__(self):
        """Return a short description."""
        return f"QVector(name={self.name!r}, n={self.n_qubits})"

    def __str__(self):
        """Return the state as text, like 0.707|00> + 0.707|11>. Tiny amplitudes are left out."""
        terms = []
        for i, amplitude in enumerate(self.state):
            if abs(amplitude) > 1e-10:
                terms.append(f"{_format_amplitude(amplitude)}|{i:0{self.n_qubits}b}>")
        return " + ".join(terms)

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

    def select(self, offset, num_qubits, name=None):
        """Return a SubRegister of adjacent qubits, starting at offset."""
        if num_qubits <= 0:
            raise ValueError("Selection must contain at least one qubit.")

        if offset < 0 or offset + num_qubits > self.n_qubits:
            raise IndexError("Selection is out of range.")

        indices = range(offset, offset + num_qubits)

        return SubRegister(self, indices, name=name)

    def measure(self):
        """Measure every qubit, collapse the state and return the bits."""
        self.state, bits = _measure_indices(
            self.state, self.n_qubits, range(self.n_qubits), self.rng
        )
        return bits

    def measure_qubits(self, qubit_indices):
        """Measure only the given qubits and return their bits. The other qubits stay quantum."""
        self.state, bits = _measure_indices(
            self.state, self.n_qubits, qubit_indices, self.rng
        )
        return bits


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
