// U followed by INVERSE U returns the register to its exact starting state
INITIALIZE R [10]
HH TENSOR H H
U CONCAT HH CNOT
V INVERSE U
APPLY U R
DUMP R
APPLY V R
DUMP R              // back to |10> with amplitude 1
