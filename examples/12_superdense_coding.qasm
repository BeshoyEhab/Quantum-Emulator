// Superdense coding: Alice sends 2 classical bits to Bob using ONE qubit
INITIALIZE R 2
SELECT A R 0 1                 // Alice's qubit (qubit 1 of R belongs to Bob)
APPLY H A
APPLY CNOT R                   // shared Bell pair
// Alice encodes her message by acting on HER qubit only:
//    00 -> nothing    01 -> X    10 -> Z    11 -> X then Z
APPLY X A
APPLY Z A                      // message = 11
// Bob decodes:
APPLY CNOT R
APPLY H A
MEASURE R MSG                  // [1,1]  Try removing the X or the Z to send 10 or 01
