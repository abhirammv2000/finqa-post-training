# Results

### finqa test

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 4.3% | 3.1% to 5.5% | 2.8% | 5.1% | 14.0% | 40.9% | 40.0% |
| sft | 66.4% | 63.7% to 69.2% | 38.2% | 68.1% | 66.4% | 100.0% | 0.1% |
| dpo | 67.4% | 64.7% to 70.1% | 38.4% | 69.2% | 67.4% | 100.0% | 0.0% |
| grpo | 67.3% | 64.6% to 70.0% | 38.2% | 69.1% | 67.3% | 100.0% | 0.0% |

| Pair | Only first right | Only second right | p (exact McNemar) |
|---|---|---|---|
| base vs sft | 4 | 715 | 8.05e-207 |
| sft vs dpo | 5 | 17 | 0.0169 |
| sft vs grpo | 23 | 34 | 0.185 |
| dpo vs grpo | 23 | 22 | 1 |

### finqa dev

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 5.2% | 3.9% to 6.7% | 3.4% | 5.8% | 18.7% | 38.7% | 44.4% |
| sft | 67.8% | 64.6% to 70.8% | 39.7% | 69.5% | 67.8% | 99.9% | 0.2% |
| dpo | 68.6% | 65.5% to 71.6% | 39.8% | 70.3% | 68.6% | 100.0% | 0.2% |
| grpo | 69.8% | 66.7% to 72.9% | 41.5% | 71.2% | 69.8% | 100.0% | 0.2% |

| Pair | Only first right | Only second right | p (exact McNemar) |
|---|---|---|---|
| base vs sft | 7 | 558 | 5.89e-155 |
| sft vs dpo | 3 | 10 | 0.0923 |
| sft vs grpo | 18 | 36 | 0.0198 |
| dpo vs grpo | 20 | 31 | 0.161 |

### gsm8k test

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 48.0% | 43.6% to 52.4% | 48.0% | 48.8% | 67.4% | 71.4% | 35.8% |
| sft | 27.2% | 23.2% to 31.2% | 27.2% | 27.8% | 27.2% | 99.8% | 4.5% |
| dpo | 27.6% | 23.6% to 31.6% | 27.6% | 27.8% | 27.6% | 100.0% | 5.9% |
| grpo | 29.2% | 25.2% to 33.2% | 29.0% | 29.6% | 29.2% | 100.0% | 8.5% |

| Pair | Only first right | Only second right | p (exact McNemar) |
|---|---|---|---|
| base vs sft | 165 | 61 | 3.01e-12 |
| sft vs dpo | 4 | 6 | 0.754 |
| sft vs grpo | 8 | 18 | 0.0755 |
| dpo vs grpo | 9 | 17 | 0.169 |

