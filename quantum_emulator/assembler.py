"""The assembler. It turns source text into a checked list of instructions.

It works in three stages:

    text -> tokenize() -> tokens -> Parser -> instruction tree -> Checker -> Program

The tokenizer cuts the text into words. The parser checks that the words form
valid instructions. The checker checks that the names and sizes make sense.
Every problem is reported with its line number, and the assembler keeps going
after an error so one run shows as many as possible (see AssemblyError.errors).

One instruction per line:

    INITIALIZE name [size | [bits]]        INITIALIZE R 2     INITIALIZE R [01]
    SELECT sub source offset count         SELECT S R 0 2
    APPLY matrix register                  APPLY H R          APPLY R(pi/4) R
    name CONCAT|TENSOR matrix matrix       U TENSOR H H
    name INVERSE|CONTROLLED matrix         V INVERSE U
    MEASURE register result                MEASURE R RES
    STATE register (or DUMP register)      STATE R
    IF (result ==|!= [bits]) THEN statement|{...} [ELSE statement|{...}]
    WHILE (result ==|!= [bits]) { ... }

Limits:
    DEFAULT_QUBITS      size of a register when INITIALIZE gives none (8)
    DEFAULT_MAX_QUBITS  largest register a program may ask for (20, about 16 MB)
    MAX_MATRIX_QUBITS   largest matrix built with TENSOR or CONTROLLED (10 qubits)
"""

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .gates import BUILTIN_GATES, num_qubits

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


class AssemblyError(Exception):
    """Raised by assemble(). The list of every AsmError found is in .errors."""

    def __init__(self, errors):
        """Keep the list of errors and join their messages."""
        self.errors = list(errors)
        super().__init__("\n".join(str(e) for e in self.errors))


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


_NAME = re.compile(r"[A-Za-z_]\w*")
_CALL = re.compile(r"([A-Za-z_]\w*)[ \t]*\(([^()]*)\)")
_CALL_START = re.compile(r"([A-Za-z_]\w*)[ \t]*\(")
_BITS = re.compile(r"\[[^\]\n]*\]")
_INT = re.compile(r"\d+")
_OP = re.compile(r"==|!=")
_SIMPLE_TOKENS = (("BITS", _BITS), ("OP", _OP), ("NAME", _NAME), ("INT", _INT))


class _SkipRestOfLine(AsmError):
    """An error that also means the rest of the line should be ignored."""


def _strip_comment(raw_line):
    """Remove a // or # comment from the end of a source line."""
    return re.split(r"//|#", raw_line, maxsplit=1)[0]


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


_BINARY_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.Pow: operator.pow}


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


class Parser:
    """Turns tokens into instruction objects.

    It checks the grammar only, not whether the names exist. When a line has an
    error the parser records it, skips the line and carries on with the next one.
    """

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

    def expect(self, punct, line):
        """Take the punctuation mark punct, or raise an error if it is not next."""
        token = self.peek()
        if token is None or token.line != line or token.text != punct:
            raise AsmError(f"expected '{punct}'", line)
        self.pos += 1

    def finish_statement(self, line):
        """Check nothing is left on the line, except ELSE or a closing brace."""
        token = self.peek()
        if token is not None and token.line == line and token.text.upper() != "ELSE" and token.text != "}":
            raise AsmError(f"unexpected extra operand {token.text!r}", line)

    def parse(self):
        """Parse the whole program and return its instructions. Errors are kept in self.errors."""
        return self.block(top_level=True)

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

    def parse_select(self, line):
        """Parse SELECT dest src offset count."""
        dest = self.next_name(line, "a subregister name")
        src = self.next_name(line, "a source register")
        offset = self.next_integer(line, "an OFFSET (integer)")
        count = self.next_integer(line, "NUMQUBITS (integer)")
        self.finish_statement(line)
        return Select(line, dest, src, offset, count)

    def parse_apply(self, line):
        """Parse APPLY matrix target."""
        matrix = self.next_matrix(line, "a matrix to apply")
        target = self.next_name(line, "a target register")
        self.finish_statement(line)
        return Apply(line, matrix, target)

    def parse_measure(self, line):
        """Parse MEASURE target result."""
        target = self.next_name(line, "a register to measure")
        result = self.next_name(line, "a result variable")
        self.finish_statement(line)
        return Measure(line, target, result)

    def parse_dump(self, line):
        """Parse STATE target or DUMP target."""
        target = self.next_name(line, "a register to display")
        self.finish_statement(line)
        return Dump(line, target)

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

    def parse_condition(self, line):
        """Parse ( RES == [10] ) and return the name, the operator and the bits."""
        self.expect("(", line)
        result = self.next_name(line, "a result variable")
        op = self.next_operand(line, "'==' or '!='", {"OP"}).text
        bits = self.next_bits(line)
        self.expect(")", line)
        return result, op, bits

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


@dataclass
class RegisterInfo:
    """What the checker remembers about a quantum name: register or subregister, its size, and the register it lives in."""
    kind: str
    size: int
    root: str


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


class Checker:
    """Does a dry run of the program.

    It never touches amplitudes. It only keeps track of names and sizes, so it can
    reject unknown names, qubits that do not exist and matrices of the wrong size
    before anything runs.
    """

    def __init__(self, max_qubits=DEFAULT_MAX_QUBITS):
        """Start with no registers, matrices or results."""
        self.max_qubits = max_qubits
        self.registers = {}
        self.matrices = {}
        self.results = {}
        self.errors = []

    def report(self, message, line):
        """Record an error and keep checking, so more errors can be found."""
        self.errors.append(AsmError(message, line))

    def run(self, body):
        """Check a list of instructions in order."""
        for node in body:
            getattr(self, "check_" + type(node).__name__)(node)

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

    def lookup_register(self, name, line):
        """Return what is known about a register name, or report an error if it does not exist."""
        if name not in self.registers:
            self.report(f"unknown register or subregister {name!r}", line)
        return self.registers.get(name)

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

    def check_Measure(self, node):
        """The target must exist. The result gets one bit per qubit."""
        target = self.lookup_register(node.target, node.line)
        if target is not None:
            self.results[node.result] = target.size

    def check_Dump(self, node):
        """The target must exist."""
        self.lookup_register(node.target, node.line)

    def check_condition(self, node):
        """The result must exist and the bit pattern must have the same length."""
        if node.result not in self.results:
            self.report(f"unknown result variable {node.result!r} (MEASURE into it first)", node.line)
        elif len(node.bits) != self.results[node.result]:
            self.report(
                f"cannot compare {node.result} ({self.results[node.result]} bit(s)) "
                f"with a {len(node.bits)}-bit pattern", node.line)

    def check_If(self, node):
        """Check the condition, then both branches."""
        self.check_condition(node)
        self.run(node.then_body)
        self.run(node.else_body)

    def check_While(self, node):
        """Check the condition, then the body."""
        self.check_condition(node)
        self.run(node.body)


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
