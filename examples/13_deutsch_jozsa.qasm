// Deutsch-Jozsa with 1 input qubit: is f constant or balanced? One oracle call decides.
INITIALIZE R [01]              // input qubit X = 0, helper qubit = 1
SELECT X R 0 1
APPLY H R
APPLY CNOT R                   // oracle for the balanced function f(x) = x
                               // (delete this line to test the constant function f(x) = 0)
APPLY H X
MEASURE X VERDICT              // [1] = balanced, [0] = constant
