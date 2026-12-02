// Quantum teleportation with classically controlled corrections.
// Q0 holds an arbitrary state, which is moved to Q2. We verify it by undoing
// the preparation on Q2: the check qubit must be 0 every single time.
INITIALIZE R 3
SELECT Q0 R 0 1
SELECT Q1 R 1 1
SELECT Q2 R 2 1
SELECT Q01 R 0 2
SELECT Q12 R 1 2

PREP CONCAT H T          // |0> -> (|0> + e^{i pi/4}|1>)/sqrt(2)
UNPREP INVERSE PREP
APPLY PREP Q0            // the message

APPLY H Q1               // Bell pair on Q1,Q2
APPLY CNOT Q12
APPLY CNOT Q01           // Bell-basis measurement of Q0,Q1
APPLY H Q0
MEASURE Q0 M0
MEASURE Q1 M1
IF (M1 == [1]) THEN APPLY X Q2
IF (M0 == [1]) THEN APPLY Z Q2

APPLY UNPREP Q2
MEASURE Q2 CHECK         // always [0]  => teleportation worked
