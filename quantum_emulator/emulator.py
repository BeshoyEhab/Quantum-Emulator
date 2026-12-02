"""The emulator. It runs a Program produced by assembler.assemble().

The quantum state lives in a QVector (registers.py) and gates change it by
matrix multiplication. MEASURE picks an outcome at random using the Born rule
and collapses the state. The results go into separate classical registers
(classical.py), which IF and WHILE read. This is the classical master and quantum
slave split of the QRAM model.

The emulator goes through the instructions and calls one _do_<Name> method for
each. It keeps its variables between calls to execute(), which is what lets the
shell build a program one line at a time.
"""

import re
from dataclasses import dataclass, field

import numpy as np

from . import gates
from .assembler import AsmError, DEFAULT_MAX_QUBITS, DEFAULT_QUBITS, assemble
from .classical import ClassicalRegister
from .display import format_register
from .registers import QVector, SubRegister


class ExecutionError(AsmError):
    """A problem found while running, like a WHILE loop that never ends."""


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


def _bits_text(bits):
    """Turn [1, 0] into '10'."""
    return "".join(str(b) for b in bits)


class Emulator:
    """Runs programs.

    seed        makes measurements repeatable
    max_qubits  largest register a program may create
    max_steps   stops a program after this many instructions in total
    max_loop    stops a single WHILE after this many passes
    on_step     optional function(node, label) called after every instruction
    """

    def __init__(self, seed=None, max_qubits=DEFAULT_MAX_QUBITS, max_steps=1_000_000, max_loop=10_000, on_step=None):
        """Set up the random generator, the limits and an empty state."""
        self.rng = np.random.default_rng(seed)
        self.max_qubits = max_qubits
        self.max_steps = max_steps
        self.max_loop = max_loop
        self.on_step = on_step
        self.start()

    def start(self):
        """Forget everything and start fresh."""
        self.quantum_vars = {}
        self.matrix_vars = {}
        self.classical_vars = {}
        self.result = ExecutionResult()

    def run(self, program):
        """Run a Program or source text from a clean start."""
        self.start()
        return self.execute(program)

    def execute(self, program):
        """Run more instructions on top of the current state."""
        if isinstance(program, str):
            program = assemble(program, self.max_qubits)
        self._run_block(program.instructions)
        self.result.results = dict(self.classical_vars)
        return self.result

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

    def _step(self, node, label):
        """Record what just happened and tell the on_step function, if there is one."""
        self.result.trace.append(label)
        if self.on_step:
            self.on_step(node, label)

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

    def _do_Select(self, node):
        """Make the subregister name point at part of the source register."""
        sub = self.quantum_vars[node.src].select(node.offset, node.count, name=node.dest)
        self.quantum_vars[node.dest] = sub
        self._step(node, f"SELECT {node.dest} = qubits {sub.indices} of {sub.parent.name}")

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

    def _do_Apply(self, node):
        """Apply the matrix to the target. A matrix smaller than the target is repeated side by side across it."""
        matrix = self._matrix(node.matrix)
        target = self.quantum_vars[node.target]
        gate_qubits = gates.num_qubits(matrix)

        for first in range(0, len(target), gate_qubits):
            target.apply_multi_gate(matrix, list(range(first, first + gate_qubits)), validate=False)
        self._step(node, f"APPLY {node.matrix.text} {node.target}")

    def _do_Measure(self, node):
        """Measure the whole target, collapse it and store the bits."""
        target = self.quantum_vars[node.target]
        bits_register = ClassicalRegister(len(target), name=node.result)
        target.measure_into(list(range(len(target))), bits_register)
        self.classical_vars[node.result] = bits_register
        self._step(node, f"MEASURE {node.target} -> {node.result} = [{_bits_text(bits_register.read())}]")

    def _do_Dump(self, node):
        """Add a printout of the register to the run's output."""
        target = self.quantum_vars[node.target]
        register = target.parent if isinstance(target, SubRegister) else target
        self.result.output.append(f"DUMP {node.target}\n{format_register(register)}")
        self._step(node, f"DUMP {node.target}")

    def _condition_holds(self, node):
        """Return True if the stored result matches the condition of an IF or WHILE."""
        equal = self.classical_vars[node.result].read() == node.bits
        return equal if node.op == "==" else not equal

    def _do_If(self, node):
        """Run the THEN branch or the ELSE branch, depending on the stored result."""
        holds = self._condition_holds(node)
        condition = f"{node.result} {node.op} [{_bits_text(node.bits)}]"
        self._step(node, f"IF {condition} is {'true -> THEN' if holds else 'false -> ELSE'} branch")
        self._run_block(node.then_body if holds else node.else_body)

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


def run_source(source, seed=None, **options):
    """Assemble and run source text once. Returns an ExecutionResult."""
    return Emulator(seed=seed, **options).run(source)
