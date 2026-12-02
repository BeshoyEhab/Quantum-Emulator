// One qubit through every basic gate (run it with --steps to watch each one)
INITIALIZE Q 1
APPLY X Q          // bit flip:   |0> -> |1>
APPLY H Q          // superposition: |1> -> (|0> - |1>)/sqrt(2)
APPLY H Q          // interference: back to |1> exactly
APPLY Z Q          // phase flip: |1> -> -|1>   (probabilities do not change!)
APPLY S Q          // quarter turn: multiplies |1> by i
APPLY T Q          // eighth turn: multiplies |1> by e^(i pi/4)
APPLY Y Q          // |1> -> -i|0> (up to the phases collected so far)
MEASURE Q BIT
