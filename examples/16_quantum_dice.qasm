// A fair 8-sided die from 3 qubits. Try:  python main.py examples/16_quantum_dice.qasm --shots 800
INITIALIZE R 3
APPLY H R                      // H on every qubit -> all 8 outcomes equally likely
MEASURE R ROLL
