// Every line below is an assembler error - run it to see the messages
INITIALIZE R 2
SELECT S R 1 2        // out of range
APPLY H Q9            // unknown register
APPLY CNOT S2         // unknown register
APPLY FOO R           // unknown matrix
APPLY R(pi/ R         // bad angle
HADAMARD R            // unknown instruction
MEASURE R             // missing operand
INITIALIZE R2 [012]   // bad bit pattern
APPLY H R extra       // extra operand
U TENSOR H            // missing operand
W CONCAT H CNOT       // operands act on different numbers of qubits
INITIALIZE BIG 40     // too many qubits
IF (NOPE == [1]) THEN APPLY X R
H TENSOR X X          // cannot redefine built-in
WHILE (RES != [1]) {
  APPLY X R
