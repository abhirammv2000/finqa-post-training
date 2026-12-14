# Results

### finqa test

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 4.3% | 3.1% to 5.5% | 2.8% | 5.1% | 14.0% | 40.9% | 40.0% |
| sft | 66.4% | 63.7% to 69.2% | 38.2% | 68.1% | 66.4% | 100.0% | 0.1% |
| dpo | 67.4% | 64.7% to 70.1% | 38.4% | 69.2% | 67.4% | 100.0% | 0.0% |
| grpo | 67.3% | 64.6% to 70.0% | 38.2% | 69.1% | 67.3% | 100.0% | 0.0% |
| qwen2.5-3b | 30.8% | 28.2% to 33.5% | 18.7% | 41.9% | 33.0% | 91.8% | 46.9% |
| phi-4-mini | 41.6% | 38.7% to 44.4% | 27.3% | 54.6% | 41.8% | 97.7% | 35.9% |
| qwen2.5-7b | 25.9% | 23.4% to 28.6% | 18.9% | 48.4% | 26.1% | 98.6% | 10.4% |
| mistral-7b | 39.6% | 36.9% to 42.4% | 21.6% | 42.0% | 40.3% | 94.8% | 30.0% |
| granite-3.3-8b | 43.3% | 40.4% to 46.2% | 34.6% | 62.8% | 43.3% | 99.0% | 34.4% |

| Pair | Only first right | Only second right | p (exact McNemar) | Scale-tolerant: only first, only second, p |
|---|---|---|---|---|
| base vs sft | 4 | 715 | 8.05e-207 | 5, 726, 3.06e-208 |
| sft vs dpo | 5 | 17 | 0.0169 | 5, 17, 0.0169 |
| sft vs grpo | 23 | 34 | 0.185 | 23, 34, 0.185 |
| dpo vs grpo | 23 | 22 | 1 | 23, 22, 1 |
| grpo vs qwen2.5-3b | 468 | 50 | 3.88e-86 | 378, 67, 1.07e-53 |
| grpo vs phi-4-mini | 378 | 83 | 5.1e-46 | 261, 95, 4.97e-19 |
| grpo vs qwen2.5-7b | 531 | 57 | 2.36e-97 | 325, 88, 5.04e-33 |
| grpo vs mistral-7b | 379 | 62 | 1.34e-56 | 376, 66, 9.35e-54 |
| grpo vs granite-3.3-8b | 366 | 91 | 3.96e-40 | 183, 111, 3.18e-05 |

### finqa dev

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 5.2% | 3.9% to 6.7% | 3.4% | 5.8% | 18.7% | 38.7% | 44.4% |
| sft | 67.8% | 64.6% to 70.8% | 39.7% | 69.5% | 67.8% | 99.9% | 0.2% |
| dpo | 68.6% | 65.5% to 71.6% | 39.8% | 70.3% | 68.6% | 100.0% | 0.2% |
| grpo | 69.8% | 66.7% to 72.9% | 41.5% | 71.2% | 69.8% | 100.0% | 0.2% |

| Pair | Only first right | Only second right | p (exact McNemar) | Scale-tolerant: only first, only second, p |
|---|---|---|---|---|
| base vs sft | 7 | 558 | 5.89e-155 | 7, 568, 6.51e-158 |
| sft vs dpo | 3 | 10 | 0.0923 | 3, 10, 0.0923 |
| sft vs grpo | 18 | 36 | 0.0198 | 19, 34, 0.0534 |
| dpo vs grpo | 20 | 31 | 0.161 | 20, 28, 0.312 |

### gsm8k test

| Model | Accuracy | 95% CI | Within 0.1% | Scale-tolerant | Any format | Answer line | Right answer, wrong working |
|---|---|---|---|---|---|---|---|
| base | 48.0% | 43.6% to 52.4% | 48.0% | 48.8% | 67.4% | 71.4% | 35.8% |
| sft | 27.2% | 23.2% to 31.2% | 27.2% | 27.8% | 27.2% | 99.8% | 4.5% |
| dpo | 27.6% | 23.6% to 31.6% | 27.6% | 27.8% | 27.6% | 100.0% | 5.9% |
| grpo | 29.2% | 25.2% to 33.2% | 29.0% | 29.6% | 29.2% | 100.0% | 8.5% |
| qwen2.5-3b | 81.2% | 77.8% to 84.6% | 81.0% | 81.2% | 81.4% | 99.2% | 28.6% |
| phi-4-mini | 87.2% | 84.2% to 90.2% | 87.2% | 87.4% | 87.2% | 99.4% | 24.3% |
| qwen2.5-7b | 73.8% | 70.0% to 77.6% | 73.6% | 74.6% | 74.2% | 99.4% | 31.4% |
| mistral-7b | 56.0% | 51.6% to 60.4% | 56.0% | 56.0% | 56.2% | 93.2% | 19.1% |
| granite-3.3-8b | 86.4% | 83.2% to 89.4% | 86.0% | 86.6% | 87.6% | 97.2% | 24.8% |

| Pair | Only first right | Only second right | p (exact McNemar) | Scale-tolerant: only first, only second, p |
|---|---|---|---|---|
| base vs sft | 165 | 61 | 3.01e-12 | 167, 62, 2.6e-12 |
| sft vs dpo | 4 | 6 | 0.754 | 6, 6, 1 |
| sft vs grpo | 8 | 18 | 0.0755 | 9, 18, 0.122 |
| dpo vs grpo | 9 | 17 | 0.169 | 9, 18, 0.122 |
| grpo vs qwen2.5-3b | 12 | 272 | 3.06e-65 | 13, 271, 6.42e-64 |
| grpo vs phi-4-mini | 4 | 294 | 1.28e-81 | 3, 292, 1.34e-82 |
| grpo vs qwen2.5-7b | 19 | 242 | 2.03e-50 | 17, 242, 4.05e-52 |
| grpo vs mistral-7b | 41 | 175 | 6.58e-21 | 42, 174, 2.77e-20 |
| grpo vs granite-3.3-8b | 5 | 291 | 2.93e-79 | 5, 290, 5.75e-79 |

