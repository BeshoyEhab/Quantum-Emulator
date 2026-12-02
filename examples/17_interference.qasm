// Interference: H then H cancels, but a Z in the middle turns it into a bit flip
INITIALIZE A 1
APPLY H A
APPLY H A                      // paths cancel: |0> again
INITIALIZE B 1
APPLY H B
APPLY Z B                      // changes only the sign of the |1> path
APPLY H B                      // paths now add up on |1>
MEASURE A RES_A                // always [0]
MEASURE B RES_B                // always [1]
