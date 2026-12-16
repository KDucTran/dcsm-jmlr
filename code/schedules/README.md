# DCSM with starting-point budgets

## Online prediction

From this directory, the example below takes two raw logit vectors for the same token prefix. Replace them with logit vectors from two prompts that share a vocabulary. The same token ID must denote the same symbol in both vectors.

~~~python
import numpy as np
from dcsm import DCSM

controller = DCSM(prefix_bits=1)
reference_logits = np.array([0.6, -0.5, 1.7])
passage_logits = np.array([1.3, 0.1, -0.3])
h, p, q = controller.predict(reference_logits, passage_logits)
assert np.isclose(np.exp(h).sum(), 1)
y = int(h.argmax())
end_id = 2
gain = controller.observe(p[y], q[y], next_bits=6 if y == end_id else 8)
print(y, gain)
~~~

Run predict before observing a token. Each call to observe uses two natural log probabilities for the same target. Use an annotation for teacher forcing or the emitted token for decoding. Feed that target to both models. At a prompt reset keep the controller state. One controller serves one trajectory.

The limit supplied after position i starts there and applies to all later targets. Earlier constraints remain active. Set next_bits to 6 at every step for token protection. For protection only from completed answers, use 6 at end markers and float("inf") elsewhere. The example uses an eight-bit limit in the interior. All three choices take constant state per stream. Producing the vocabulary distribution still requires both logit vectors.

## Offline bound

~~~python
from dcsm import envelope

bound, increments = envelope([1, 8, 6, 8], proposal_bits=20)
print(bound, increments.sum())
~~~

The list contains the prefix budget and the three interior limits for four predictions. The initial budget must be positive and no larger than any later one. The solver receives the terminal proposal gain in bits and returns the bound on the controlled gain and the log ratios on a path achieving equality. It uses the realised schedule retrospectively. The online update has no access to the terminal gain. The optimality assertion concerns fixed schedules at nonnegative proposal gains.

## Replays

~~~bash
python test_dcsm.py
python experiment.py
python plot.py
~~~

The experiment reads the recorded scores in ../main/data/. In limits.csv, policy gives the budget in bits inside an answer. Every completed answer has a six-bit limit. The prefix uses one bit. The Bayes row is the equal-prior comparator. The fields token_dd, origin_dd and answer_dd give TT, AT and AA in Table 2. In placement.csv, delta is the gain after a one-token delay minus the gain with on-time protection. The last two columns evaluate the delayed rule from the original answer boundaries and from the newly protected positions, respectively.
