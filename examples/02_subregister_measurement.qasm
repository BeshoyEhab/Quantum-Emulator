// Lecture example 2: measure ONLY the first qubit, then continue computing
INITIALIZE R 2
U1 TENSOR H I2
APPLY U1 R
SELECT S1 R 0 1
MEASURE S1 RES1     // collapses qubit 0 only
APPLY CNOT R        // copies the collapsed value onto qubit 1
MEASURE R RES       // always [0,0] or [1,1]
