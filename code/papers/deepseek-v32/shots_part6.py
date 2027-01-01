"""Highlighted excerpts for Part 6 (§3 and §3.1 up to Equation 7). Pages are 0-based."""
from paper_shots import run

JOBS = [
    dict(name='p6-pipeline', page=4, anchor='After continued pre-training, we perform post-training', highlight=['specialist distillation and mixed RL training', 'employs sparse attention in the same way'],
         above=22, end='mixed RL training.'),
    dict(name='p6-specialists', page=5, anchor='pre-trained DeepSeek-V3.2 base checkpoint. In addition', highlight=['six specialized domains', 'only marginally below those', 'effectively eliminated through'],
         above=2, end='subsequent RL training.'),
    dict(name='p6-mixed-rl', page=5, anchor='For DeepSeek-V3.2, we still adopt Group Relative', highlight=['merge reasoning, agent, and human alignment training into one RL stage', 'catastrophic forgetting'],
         above=2, end='multi-stage training paradigms.'),
    dict(name='p6-rewards', page=5, anchor='approach effectively balances performance', highlight=['rule-based outcome reward, length penalty, and language', 'consistency reward', 'prompt has its own rubrics for evaluation'],
         above=2, end='rubrics for evaluation.'),
    dict(name='p6-speciale', page=5, anchor='DeepSeek-V3.2 integrates reasoning, agent', highlight=['trained exclusively', 'on reasoning data with a reduced length penalty', 'dataset and reward method from DeepSeekMath-V2'],
         above=2, end='mathematical proofs.'),
    dict(name='p6-equation5', page=6, anchor='We first review the objective of GRPO', highlight=['group of responses', 'sampled from the old policy'], above=28, below=124, band=(26, 108)),
    dict(name='p6-advantage', page=6, anchor='is the importance sampling ratio between', highlight=['is the importance sampling ratio between the current and old policy', 'subtracting the average reward of the group from the reward of output'],
         above=42, below=96),
    dict(name='p6-math-std', arxiv_id='2402.03300', page=13, anchor='Formally, for each question', highlight=['dividing by the group standard deviation'],
         above=16, end='defined in equation (3).'),
    dict(name='p6-equation7', page=6, anchor='Unbiased KL Estimate', highlight=['obtain an unbiased KL estimate using the importance-sampling'], above=4, below=84, band=(26, 62)),
    dict(name='p6-gradient', page=6, anchor='As a direct result of this adjustment', highlight=['the gradient of this KL estimator becomes unbiased', 'assigns disproportionately large, unbounded', 'weights to maximize the likelihood of these tokens'],
         above=2, end='training dynamics. In practice'),
    dict(name='p6-strength', page=6, anchor='dynamics. In practice, we find', highlight=['different domains benefit from varying strengths of KL', 'or even omitting it entirely can yield improved performance'], above=2, below=40),
    dict(name='p6-math-k3', arxiv_id='2402.03300', page=13, anchor='And different from the KL penalty term', highlight=['unbiased estimator', 'which is guaranteed to be positive'], above=2, end='guaranteed to be positive.'),
]

if __name__ == '__main__':
    run(JOBS)
