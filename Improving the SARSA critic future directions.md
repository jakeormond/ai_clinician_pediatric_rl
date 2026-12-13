# Improving the SARSA critic: future directions

Dec 11, 2026 · @Jake

## Why the critic needs work

The SARSA and FQE critics rank actions consistently (advantages are positive at every seed), but their absolute level is not reliable, so V, V\_mu, dV and dV\_mc are excluded from the paper.

| Check | CHOC (alpha 0.023) | MIMIC (alpha 0.029) |
| --- | --- | --- |
| Interior MC gap (V\_mu minus observed return) | −0.50 to −0.56, CI excludes 0 | +0.47, +0.33, +0.14, −0.07, +0.95 across seeds |
| Mean signed Bellman residual (train) | −0.0141, about −mean reward | −0.008 to +0.021 across seeds |
| Correlation of V\_mu with observed return (interior rows, test) | 0.15–0.24 | 0.03–0.10 |

The level offset is roughly the mean signed residual divided by (1 − gamma), a factor of 40. The Bellman loss cannot see it: a 0.5 offset adds about 0.0125 to the per-step residual, against reward noise of sd 0.76 (CHOC) and 1.24 (MIMIC). Loss, Q means and early stopping can all look converged at the wrong level.

Within-critic differences cancel a constant offset, which is why advantages remain usable. Differences between two critics (V\_pi minus V\_mu) do not.

## 1. Select and stop on level-aware diagnostics

Stop using the Bellman loss as the measure of critic quality. Instead track, on validation data:

- the mean signed Bellman residual, which should approach 0;
- the interior-row Monte Carlo gap (rows with at least 119 later rows in the stay), which should approach 0;
- the interior-row correlation between V\_mu and observed return.

Use these for early stopping and for choosing training length, so a flat loss is no longer taken as convergence.

## 2. Fit the behaviour critic to observed returns

SARSA here evaluates the clinicians' own behaviour, which is plain policy evaluation. The critic can therefore be regressed directly on the observed discounted return, with no bootstrapping, and the level is then pinned to the data by construction. The costs are higher variance and truncated returns at stay ends.

A standard compromise is n-step or TD(lambda) returns:

- sum the real rewards for n steps (n near 40 gives most of the weight at gamma 0.975), then bootstrap from the critic only for the tail;
- bootstrap only where a stay ends without death, since death is the only terminal event;
- the pipeline already has an `n_step` setting, currently 0.

## 3. Give the critic a known baseline

The reward is the hourly change in health score H, so the discounted return telescopes (derived by hand; verify numerically against the real returns before relying on it):

```latex
G_t = -H_t + \frac{1-\gamma}{\gamma} \sum_{j \ge 1} \gamma^{j} H_{t+j}
```

The return is minus the current health score plus a discounted average of future scores. The first term is known at every state. The critic could be parameterised as Q(s,a) = −H(s) + g(s,a), with g predicting a discounted average of future health scores. That target is much smoother than a sum of hourly differences, so the loss should be more sensitive to level errors. This is untested: the benefit is a hypothesis, and stay ends and the zeroed final row need care.

## 4. Initialisation, target updates and reward tails

- Initialise the output bias near mean reward / (1 − gamma): about 0.33 for MIMIC and 0.6 for CHOC.
- Revisit target-network update rate and training length. Level information travels slowly through a horizon of about 40 steps, so it can keep moving after the loss has flattened.
- Treat the heavy reward tails deliberately (MIMIC rewards reach −36 and +23). Clipping or Huber loss stabilises training but biases the mean, so check the MC gap afterwards.

## 5. Estimate the noise ceiling

The interior-row correlation of 0.03–0.10 on MIMIC may be close to what is achievable, because hourly returns are very noisy. Fit a flexible supervised model directly to observed returns on train and score its held-out R-squared on validation. That number is the realistic upper bound for any critic, and it shows whether further work should target ranking quality or level calibration and cross-seed stability.

## Suggested order and stopgap

1. Establish the noise ceiling (direction 5), which needs no new RL training.
2. Add level-aware stopping and monitoring (direction 1).
3. Retrain SARSA with n-step or Monte Carlo targets (direction 2).
4. Test the health-score baseline parameterisation (direction 3).
5. Apply the initialisation and target-update fixes (direction 4) alongside any retrain.

A stopgap for sensitivity analyses is an affine recalibration: subtract the mean interior MC gap measured on train. It removes the level offset but does nothing for ranking, so it is a patch, not a fix.

## Causality: do fluid and vasopressor doses move the health score?

The paper shows the CQL policy has positive advantage under critics trained on observational data. It does not show that doses cause changes in health score, which is the premise of using that score as a reward. Sicker patients receive more fluid and vasopressor and also have worse trajectories, so the raw association is confounded by indication. The within-severity shuffle control (69–90% of the SARSA advantage retained) also says most of the advantage reflects a dose-by-severity pattern, which fits either a real effect or confounded state dependence.

Checks to run, roughly from cheapest to most involved:

1. **Action-ablated critic.** Train the same critic without the action input. If held-out Monte Carlo error and correlation barely change, the data carry little information about action effects and the advantages come from state differences.
2. **Placebo test with future dose.** Regress the health-score change over the previous hours on the dose given at t. A clear effect on the past signals confounding, because dose cannot affect what already happened.
3. **Adjusted dose-response.** Model the health-score change over the next 1–6 hours on dose, adjusting for current state and recent history, with stay-level clustering. Look at lag structure: vasopressor effects should appear within hours, and fluid boluses should be short-lived.
4. **Event study at initiation.** Align stays on first vasopressor start and compare health-score trajectories with matched stays that did not start at that time. This relies on parallel pre-trends, which the pre-start window can test.
5. **Time-varying confounding methods.** Marginal structural models with inverse-probability weights, or g-computation, with a positivity check (does every severity level contain a range of doses?).
6. **Quasi-experimental variation.** Look for variation unrelated to patient state: prescriber or shift preference, or guideline thresholds such as a blood-pressure cut-off that triggers vasopressor use (regression discontinuity).
7. **Mediation through physiology.** Show that dose moves the physiological inputs (blood pressure, heart rate, lactate) in the expected direction, and that the health score responds to those inputs.

Two issues with the health score itself need checking before any dose-to-score result is interpreted:

- **Direct dose-input channel.** The DDH takes doses as inputs, and the reward models omit them only at the final timestep. A dose that is masked at one step appears as ordinary history in the next step's score, so a one-step change in score (the reward) can include a direct effect of the previous dose through the DDH's learned weights, not through physiology. Those weights come from association: if clinicians give vasopressors to sicker patients, the model may have learned that recent vasopressor use predicts worse outcomes. Check: recompute the score with all dose inputs masked in the history and compare the rewards. If they move, retrain a dose-blind DDH so any dose effect must pass through physiology.
- **Surrogate problem.** Dose acting on blood pressure, heart rate or lactate is the intended pathway. But the score is a prognostic marker learned from association, and a physiological value moved by a drug may not carry the prognosis of the same value arising naturally. A dose could raise the score without improving outcomes. Showing that it does needs outcome data (mortality or time to discharge), for example across patients whose doses differed for reasons unrelated to their state. This is a limitation of the premise of using the score as a reward, separate from confounding.
