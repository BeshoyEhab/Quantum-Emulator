// Quantum Fourier Transform on 2 qubits, applied to the basis state |01>
INITIALIZE R [01]
HI TENSOR H I2
IH TENSOR I2 H
CR CONTROLLED R(pi/2)          // controlled phase of 90 degrees
APPLY HI R
APPLY CR R
APPLY IH R
APPLY SWAP R
DUMP R                         // equal probabilities, phases 1, i, -1, -i
