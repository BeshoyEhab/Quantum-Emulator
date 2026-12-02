// WHILE loop from the lecture: keep re-rolling until we measure [10]
INITIALIZE R1 2
U TENSOR H H
APPLY U R1
MEASURE R1 RES
WHILE (RES != [10]) {
  APPLY U R1
  MEASURE R1 RES
}
