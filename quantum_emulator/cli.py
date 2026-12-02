"""Command line entry point.

    python -m quantum_emulator                        interactive shell
    python -m quantum_emulator prog.qasm              run a program, show results and final state
    python -m quantum_emulator prog.qasm --steps      also print the state after every instruction
    python -m quantum_emulator prog.qasm --shots 500  run it 500 times and print a histogram
    python -m quantum_emulator prog.qasm -i           run it, then stay in the shell with its state loaded
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .assembler import DEFAULT_MAX_QUBITS, AssemblyError, assemble
from .display import format_register, step_report
from .emulator import Emulator, ExecutionError
from .shell import Shell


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


def print_step(emu, node, label):
    """Print one instruction and the state it produced. Used by --steps."""
    print(f"> {label}")
    report = step_report(emu, node)
    if report:
        print(report)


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
