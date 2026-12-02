// Phase gate R(theta) + classical IF/THEN/ELSE on a measurement outcome
INITIALIZE R 1
APPLY H R
APPLY R(pi/2) R      // |+> -> (|0> + i|1>)/sqrt(2)
DUMP R
MEASURE R RES
IF (RES == [1]) THEN APPLY X R ELSE APPLY H R
DUMP R
