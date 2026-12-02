// CONTROLLED builds a Toffoli (CCNOT) from CNOT: flips the last qubit iff the first two are 1
TOFFOLI CONTROLLED CNOT
INITIALIZE A [110]
APPLY TOFFOLI A
MEASURE A RES_A     // [111]
INITIALIZE B [010]
APPLY TOFFOLI B
MEASURE B RES_B     // [010]  (unchanged)
