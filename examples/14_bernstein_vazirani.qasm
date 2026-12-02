// Bernstein-Vazirani: find the hidden string s = 11 with a single oracle call
INITIALIZE R [001]             // inputs: qubits 0,1   helper: qubit 2 (starts as |1>)
SELECT IN R 0 2
SELECT Q01 R 0 2
SELECT Q12 R 1 2
APPLY H R
// oracle for f(x) = s.x : one CNOT into the helper for every 1 in s
APPLY CNOT Q12                 // s[1] = 1 :  qubit 1 -> helper
APPLY SWAP Q12                 // s[0] = 1 :  qubit 0 -> helper is not adjacent,
APPLY CNOT Q01                 //             so swap the helper next to it,
APPLY SWAP Q12                 //             do the CNOT, and swap back
APPLY H IN
MEASURE IN SECRET              // [1,1]
