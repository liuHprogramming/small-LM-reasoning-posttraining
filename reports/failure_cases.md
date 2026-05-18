# Qualitative Failure Case Export

These examples were selected from the old-curriculum continuation's held-out failures. They emphasize the discovered mixed-digit weakness and compare how later checkpoints answer the same prompts. This is a stress test, not a representative accuracy estimate.

## Selected-Case Accuracy

| Model | Selected-Case Accuracy |
|---|---:|
| Old curriculum continuation | 0/12 (0.0%) |
| Targeted mixed-digit SFT | 4/12 (33.3%) |
| KL-RL polish beta=0.05 | 4/12 (33.3%) |
| KL-RL + copy penalty | 4/12 (33.3%) |

The targeted curriculum fixes several format-corruption failures from the old continuation, but the remaining misses show a persistent digit substitution weakness such as turning `3 + 83` into `3 + 83 = 96` or `2 + 53` into `2 + 63 = 65`. This gives the project a concrete next research target instead of only a final score.

## Prediction Matrix

| Case | Target | Category | Old curriculum continuation | Targeted mixed-digit SFT | KL-RL polish beta=0.05 | KL-RL + copy penalty |
|---|---:|---|---:|---:|---:|---:|
| What is 97 + 8? | 105 | mixed digit, carry, sum >= 100 | 185 (wrong) | 95 (wrong) | 95 (wrong) | 95 (wrong) |
| What is 62 + 3? | 65 | mixed digit, no carry, sum < 100 | 95 (wrong) | 65 (correct) | 65 (correct) | 65 (correct) |
| What is 3 + 83? | 86 | mixed digit, no carry, sum < 100 | 69 (wrong) | 96 (wrong) | 96 (wrong) | 95 (wrong) |
| What is 2 + 53? | 55 | mixed digit, no carry, sum < 100 | 58 (wrong) | 45 (wrong) | 65 (wrong) | 65 (wrong) |
| What is 7 + 61? | 68 | mixed digit, no carry, sum < 100 | 77 (wrong) | 78 (wrong) | 72 (wrong) | 72 (wrong) |
| What is 3 + 29? | 32 | mixed digit, carry, sum < 100 | 138 (wrong) | 32 (correct) | 51 (wrong) | 51 (wrong) |
| What is 4 + 86? | 90 | mixed digit, carry, sum < 100 | 88 (wrong) | 80 (wrong) | 80 (wrong) | 80 (wrong) |
| What is 9 + 10? | 19 | mixed digit, no carry, sum < 100 | 98 (wrong) | 19 (correct) | 19 (correct) | 19 (correct) |
| What is 37 + 8? | 45 | mixed digit, carry, sum < 100 | 125 (wrong) | 35 (wrong) | 55 (wrong) | 35 (wrong) |
| What is 83 + 48? | 131 | two digit, carry, sum >= 100 | 141 (wrong) | 121 (wrong) | 121 (wrong) | 121 (wrong) |
| What is 47 + 62? | 109 | two digit, no carry, sum >= 100 | 119 (wrong) | 119 (wrong) | 109 (correct) | 109 (correct) |
| What is 65 + 44? | 109 | two digit, no carry, sum >= 100 | 119 (wrong) | 109 (correct) | 109 (correct) | 109 (correct) |

## Completion Details

### What is 97 + 8?

Target: `105`. Category: mixed digit, carry, sum >= 100.

- Old curriculum continuation: `185 (wrong)`
  - Completion: + 8 + 88 = 185.<br>Answer: 185
- Targeted mixed-digit SFT: `95 (wrong)`
  - Completion: 97 + 8 = 95.<br>Answer: 95
- KL-RL polish beta=0.05: `95 (wrong)`
  - Completion: 97 + 8 = 95.<br>Answer: 95
- KL-RL + copy penalty: `95 (wrong)`
  - Completion: 97 + 8 = 95.<br>Answer: 95

### What is 62 + 3?

Target: `65`. Category: mixed digit, no carry, sum < 100.

- Old curriculum continuation: `95 (wrong)`
  - Completion: + 3 + 33 = 95.<br>Answer: 95
- Targeted mixed-digit SFT: `65 (correct)`
  - Completion: 62 + 3 = 65.<br>Answer: 65
- KL-RL polish beta=0.05: `65 (correct)`
  - Completion: 62 + 3 = 65.<br>Answer: 65
- KL-RL + copy penalty: `65 (correct)`
  - Completion: 62 + 3 = 65.<br>Answer: 65

### What is 3 + 83?

Target: `86`. Category: mixed digit, no carry, sum < 100.

- Old curriculum continuation: `69 (wrong)`
  - Completion: + 3 + 33 = 69.<br>Answer: 69
- Targeted mixed-digit SFT: `96 (wrong)`
  - Completion: 3 + 83 = 96.<br>Answer: 96
- KL-RL polish beta=0.05: `96 (wrong)`
  - Completion: 3 + 83 = 96.<br>Answer: 96
- KL-RL + copy penalty: `95 (wrong)`
  - Completion: 3 + 83 = 95.<br>Answer: 95

### What is 2 + 53?

Target: `55`. Category: mixed digit, no carry, sum < 100.

- Old curriculum continuation: `58 (wrong)`
  - Completion: + 3 + 33 = 58.<br>Answer: 58
- Targeted mixed-digit SFT: `45 (wrong)`
  - Completion: 2 + 43 = 45.<br>Answer: 45
- KL-RL polish beta=0.05: `65 (wrong)`
  - Completion: 2 + 63 = 65.<br>Answer: 65
- KL-RL + copy penalty: `65 (wrong)`
  - Completion: 2 + 63 = 65.<br>Answer: 65

### What is 7 + 61?

Target: `68`. Category: mixed digit, no carry, sum < 100.

- Old curriculum continuation: `77 (wrong)`
  - Completion: + 1 + 1 = 277.<br>Answer: 77
- Targeted mixed-digit SFT: `78 (wrong)`
  - Completion: 7 + 61 = 78.<br>Answer: 78
- KL-RL polish beta=0.05: `72 (wrong)`
  - Completion: 7 + 61 = 72.<br>Answer: 72
- KL-RL + copy penalty: `72 (wrong)`
  - Completion: 7 + 61 = 72.<br>Answer: 72

### What is 3 + 29?

Target: `32`. Category: mixed digit, carry, sum < 100.

- Old curriculum continuation: `138 (wrong)`
  - Completion: + 9 + 99 = 138.<br>Answer: 138
- Targeted mixed-digit SFT: `32 (correct)`
  - Completion: 3 + 39 = 32.<br>Answer: 32
- KL-RL polish beta=0.05: `51 (wrong)`
  - Completion: 3 + 49 = 51.<br>Answer: 51
- KL-RL + copy penalty: `51 (wrong)`
  - Completion: 3 + 49 = 51.<br>Answer: 51

### What is 4 + 86?

Target: `90`. Category: mixed digit, carry, sum < 100.

- Old curriculum continuation: `88 (wrong)`
  - Completion: + 6 + 6 1 688.<br>Answer: 88
- Targeted mixed-digit SFT: `80 (wrong)`
  - Completion: 4 + 86 = 80.<br>Answer: 80
- KL-RL polish beta=0.05: `80 (wrong)`
  - Completion: 4 + 86 = 80.<br>Answer: 80
- KL-RL + copy penalty: `80 (wrong)`
  - Completion: 4 + 86 = 80.<br>Answer: 80

### What is 9 + 10?

Target: `19`. Category: mixed digit, no carry, sum < 100.

- Old curriculum continuation: `98 (wrong)`
  - Completion: 9 9 + 09 = 98.<br>Answer: 98
- Targeted mixed-digit SFT: `19 (correct)`
  - Completion: 9 + 10 = 19.<br>Answer: 19
- KL-RL polish beta=0.05: `19 (correct)`
  - Completion: 9 + 10 = 19.<br>Answer: 19
- KL-RL + copy penalty: `19 (correct)`
  - Completion: 9 + 10 = 19.<br>Answer: 19
