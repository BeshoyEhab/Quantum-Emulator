// Lecture example 1: equal superposition of all 4 basis states
INITIALIZE R 2
U TENSOR H H
APPLY U R
DUMP R             // 4 amplitudes of 0.5, P = 0.25 each
MEASURE R RES
