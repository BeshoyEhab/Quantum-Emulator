// Bell state (|00> + |11>)/sqrt(2): outcomes are perfectly correlated
INITIALIZE R 2
U1 TENSOR H I2
APPLY U1 R
APPLY CNOT R
DUMP R
MEASURE R RES
