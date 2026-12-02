// Grover search over 4 items for the marked state |11>: one iteration is enough
INITIALIZE R 2
HH TENSOR H H
XX TENSOR X X
APPLY HH R          // uniform superposition
APPLY CZ R          // oracle: flips the sign of |11>
D1 CONCAT HH XX     // diffusion operator  H X CZ X H
D2 CONCAT D1 CZ
D3 CONCAT D2 XX
DIFF CONCAT D3 HH
APPLY DIFF R
MEASURE R RES       // always [1,1]
