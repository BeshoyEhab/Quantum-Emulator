"""The interactive shell. Type instructions one at a time and watch the qubits change.

One Emulator and one Checker stay alive for the whole session, so a register
made on one line can be used on the next. Lines starting with a colon are shell
commands such as :help, :examples and :load. Everything else is assembly.
"""

import copy
import re
from pathlib import Path

import numpy as np

from .assembler import AssemblyError, Checker, assemble
from .display import format_matrix, format_register, step_report
from .emulator import Emulator, ExecutionError
from .registers import QVector

try:
    import readline
except ImportError:
    pass

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

HELP = """\
Type quantum assembly instructions; the state of the qubits is printed after each one.

  INITIALIZE R 2          new 2-qubit register           SELECT S R 0 1     take 1 qubit of R, starting at 0
  APPLY H S               apply a gate (H X Y Z S T CNOT CZ SWAP R(pi/4) I2 ...)
  U TENSOR H H            build matrices: TENSOR  CONCAT  INVERSE  CONTROLLED
  MEASURE R RES           measure and store the bits      STATE R            show a register now
  IF (RES == [1]) THEN APPLY X R ELSE APPLY H R           (one line)
  WHILE (RES != [10]) {   multi-line blocks: the prompt changes to '...' until '}'
  ...   APPLY U R
  ...   MEASURE R RES
  ... }

Commands (start with ':'):
  STATE  /  STATE R   show all registers / one register, any time (also :state)
  :results          show measurement results
  :matrix U         show a matrix                :matrices       list defined matrices
  :examples         list the example programs    :example 6      run example 6 step by step
  :load FILE        run a .qasm file here        :save FILE      save what you typed
  :history          show what you typed          :reset          start over
  :steps on|off     print state after each step  :seed N         reproducible measurements
  :help             this text                    :quit           leave (also Ctrl-D)
"""


def brace_depth(text):
    """Return how many { are still open. The shell uses it to know when a block is finished."""
    code = "\n".join(re.split(r"//|#", line, maxsplit=1)[0] for line in text.splitlines())
    return code.count("{") - code.count("}")


def list_examples():
    """Return the example programs, sorted by file name."""
    return sorted(EXAMPLES_DIR.glob("*.qasm"))


def describe_example(path):
    """Return the first comment line of an example file, which describes it."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("//"):
            return line[2:].strip()
    return ""


def print_errors(error, one_line_input):
    """Print assembler errors. Line numbers are left out when only one line was typed."""
    for e in error.errors:
        print(f"  error: {e.message}" if one_line_input else f"  error: {e}")


class Shell:
    """The interactive prompt. It prints the state after every step."""
    PROMPT, MORE = "qasm> ", "...   "

    def __init__(self, seed=None, steps=True):
        """Start a session. seed makes measurements repeatable."""
        self.seed = seed
        self.show_steps = steps
        self.reset()

    def reset(self):
        """Throw away all registers, matrices, results and history."""
        self.emu = Emulator(seed=self.seed, on_step=self.on_step)
        self.checker = Checker()
        self.history = []

    def adopt(self, emulator, program, source):
        """Carry on in the shell from a program that has already run."""
        self.emu = emulator
        self.emu.on_step = self.on_step
        self.checker = Checker()
        self.checker.run(program.instructions)
        self.history = source.splitlines()

    def on_step(self, node, label):
        """Called by the emulator after each instruction. Prints the label and the new state."""
        if not self.show_steps:
            return
        print(f"  > {label}")
        report = step_report(self.emu, node)
        if report:
            print(report)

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

    def cmd_help(self, arg):
        """Print the help text."""
        print(HELP)

    def cmd_state(self, arg):
        """Show every register, or just one. A subregister shows its parent."""
        if arg:
            target = self.emu.quantum_vars.get(arg)
            if target is None:
                known = ", ".join(self.emu.quantum_vars) or "none yet"
                print(f"  no register named {arg!r} (known: {known})")
            elif isinstance(target, QVector):
                print(format_register(target))
            else:
                print(format_register(target.parent, touched=target.indices))
            return
        top_level = [v for v in self.emu.quantum_vars.values() if isinstance(v, QVector)]
        if not top_level:
            print("  no registers yet - try: INITIALIZE R 2")
        for reg in top_level:
            print(format_register(reg))

    def cmd_results(self, arg):
        """Print every stored measurement result."""
        if not self.emu.classical_vars:
            print("  no measurements yet")
        for name, bits in self.emu.classical_vars.items():
            print(f"  {name} = [{', '.join(map(str, bits.read()))}]")

    def cmd_matrices(self, arg):
        """List the matrices defined so far."""
        names = list(self.emu.matrix_vars)
        print("  " + (", ".join(names) if names else "no matrices defined yet"))

    def cmd_matrix(self, arg):
        """Print one matrix."""
        if arg not in self.emu.matrix_vars:
            print(f"  no matrix named {arg!r} (see :matrices)")
        else:
            print(format_matrix(self.emu.matrix_vars[arg]))

    def cmd_examples(self, arg):
        """List the example programs."""
        for i, path in enumerate(list_examples(), start=1):
            print(f"  {i:>2}. {path.stem:<32} {describe_example(path)}")
        print("  run one with  :example N")

    def cmd_example(self, arg):
        """Reset, then show and run an example, picked by number or by part of its name."""
        files = list_examples()
        match = None
        if arg.isdigit() and 1 <= int(arg) <= len(files):
            match = files[int(arg) - 1]
        else:
            match = next((p for p in files if arg and arg in p.stem), None)
        if match is None:
            print("  no such example - see :examples")
            return
        self.reset()
        source = match.read_text(encoding="utf-8")
        print(f"--- {match.name} ---")
        print(source.rstrip() + "\n---")
        self.run_text(source)

    def cmd_load(self, arg):
        """Run a .qasm file inside this session."""
        try:
            self.run_text(Path(arg).read_text(encoding="utf-8"))
        except OSError as exc:
            print(f"  cannot read file: {exc}")

    def cmd_save(self, arg):
        """Save everything typed so far to a file."""
        try:
            Path(arg).write_text("\n".join(self.history) + "\n", encoding="utf-8")
            print(f"  saved {len(self.history)} line(s) to {arg}")
        except OSError as exc:
            print(f"  cannot write file: {exc}")

    def cmd_history(self, arg):
        """Print the accepted lines typed so far."""
        for line in self.history:
            print("  " + line)

    def cmd_reset(self, arg):
        """Clear the session."""
        self.reset()
        print("  all registers, matrices and results cleared")

    def cmd_steps(self, arg):
        """Turn the state printing after each step on or off."""
        if arg.lower() in ("on", "off"):
            self.show_steps = arg.lower() == "on"
        print(f"  step-by-step state display is {'ON' if self.show_steps else 'OFF'}")

    def cmd_seed(self, arg):
        """Make measurements repeatable from now on."""
        if not arg.lstrip("-").isdigit():
            print("  usage: :seed 42")
            return
        self.seed = int(arg)
        self.emu.rng = np.random.default_rng(self.seed)
        for reg in self.emu.quantum_vars.values():
            if hasattr(reg, "rng"):
                reg.rng = self.emu.rng
        print(f"  measurements are now reproducible (seed {self.seed})")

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
