"""Classical bits, where measurement results are stored."""

import numbers


def _is_bit(value):
    """Return True only for the integers 0 and 1. True, 1.0 and 2 are not bits."""
    return isinstance(value, numbers.Integral) and not isinstance(value, bool) and value in (0, 1)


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
