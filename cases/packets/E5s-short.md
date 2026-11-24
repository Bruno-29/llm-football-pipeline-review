# Two methods for valuing on-the-ball actions in soccer (method excerpts)

Verbatim method excerpts from a blog post (Method ZT) and a research paper (Method AVF). Author names and other sections are omitted.

## Method ZT

```text
Operate on event-level data, due to availability constraints.
Reward moving the ball not just into high-xG shooting positions, but also into 'threatening' positions that can in turn lead to high-xG shooting positions with high likelihood.
There is of course no single solution that is 'correct' here. As always, there's a trade-off between modelling complexity and accuracy. The purpose of this post, though, is to introduce one possible
modelling approach, and walk through how it can be implemented and used to analyze buildup play.
Let's go through those requirements again, this time proposing and refining a solution as we go along:
Reward individual player actions: our model should assign a score to each player action (pass or dribble) based on how much it contributed to the buildup play.
Event-level data: we do not have access to any player tracking data; we only have a list of sequential events along with basic attributes for each event, such as the player in possession, time elapsed in the match, start location, end location, etc.
Independence from end outcome: each action should be assigned a score in isolation, disregarding what happened before and after it in the possession.
As far as relevant input signals go, this effectively leaves us with just the start and end locations of the action. How can we assign a score based on just those?
We can build off the 'difference in xG' approach and assign a value to every location on the pitch.
When in possession...
One simplified way of viewing buildup play is as follows: when a team has possession in a certain position, they can either shoot (and score with some probability), or move the ball to a different
location via a pass or a dribble. This continues until the team either loses possession, or scores a goal.
If we run with this simplified model of buildup play, what does the data look like? From each position, how often do players shoot (and how often do they score?), how often do they move the ball,
and where do they move it to? The following visualization aggregates data over a whole season (2017-18) of Premier League games, go ahead and explore how players behave by clicking on different zones!
After playing around with this view of the data, you should begin to see that every zone location \((x, y)\) has certain attributes:
Move probability \(m_{x,y}\): when a player has possession in zone \((x, y)\), how often do they opt to move (i.e. pass or dribble) the ball as their next action?
Shoot probability \(s_{x,y}\): when a player has possession in zone \((x, y)\), how often do they opt to shoot as their next action? In our simplified universe, players can only either move or shoot, so by definition \(m_{x,y} + s_{x,y} = 100\%\).
Move transition matrix \(T_{x,y}\): in the cases where the player moves from zone \((x, y)\), what is the probability that they move to each of the other zones? The visualization above shows these probabilities in shades of green.
Goal probability \(g_{x,y}\): in the cases where the player shoots from zone \((x, y)\), what is the probability that the shot turns into a goal? Note that this quantity is essentially a very simple implementation of xG!
Note: for the purposes of this simplified model, we consider only 'successful' moves, i.e. moves that were completed without possession being lost.
You could, quite easily, consider all attempted moves as well, though at the cost of making your model slightly more complex (and harder to concisely explain in a blog post!).
Another note: if you have a quantitative background, this might remind you of a Markov model where each grid location is a state, and passing or dribbling leads to state transitions.
Looking beyond checkmate
The key intuition here is that when you have possession in zone \((x, y)\), you have a choice: you can either shoot and score with some probability, or you can move the ball to a different location.
Given this background, we can formulate the problem as follows.
Note: admittedly, the next couple of sections get quite technical (though I've tried to break down the math as much as possible).
Although I'd strongly recommend reading through them, if you'd prefer to skip these and jump to the results of the model, click here.
Deriving ZT
Note: for the purposes of this post, we're working with a 16x12 grid on the pitch, which gives us 192 zones.
In practice, you can choose a different resolution based on how much data you have!
Let \(V_{x,y}\) be the 'value' that our algorithm assigns to zone \((x, y)\).
Now imagine you have the ball at your feet in zone \((x, y)\). You have two choices: shoot, or move the ball.
Based on past data, we know that whenever you shoot from here, you will score with probability \(g_{x, y}\).
Thus, if you shoot, your expected payoff is \(g_{x,y}\).
Or, you can opt to move the ball via a pass to a teammate or by dribbling it yourself. But there's another choice to make here: which of the 192 zones should you move it to?
Say you choose to move the ball to some new zone, \((z, w)\). In this case, your expected payoff is the value at zone \((z, w)\), i.e. \(V_{z, w}\).
But this was just one of the 192 choices that you had; how can we compute the expected payoff for all of the 192 choices in totality?
Here's where the move transition matrix \(T_{x,y}\) comes in: based on past data, we know where you're likely to move the ball to whenever you're in zone \((x, y)\), so we can proportionally weight the payoffs from each of the 192 zones.
Specifically, for each zone \((z, w)\), the payoff is \(T_{(x,y)\rightarrow(z,w)} \times V_{z,w}\), i.e. the probability of moving to that zone times the reward from that zone.
To get the total expected payoff for moving the ball, we must sum this quantity over all possible zones:
$$\sum_{z=1}^{16} \sum_{w=1}^{12} T_{(x,y)\rightarrow(z,w)} \times V_{z,w} $$
Finally, let's piece it all together. We computed the payoff if you shoot as \(g_{x, y}\), and the payoff if you move the ball as \(\sum_{z=1}^{16} \sum_{w=1}^{12} T_{(x,y)\rightarrow(z,w)} \times V_{z,w}\).
Based on past data, we know that you tend to shoot \(s_{x,y}\) percent of the time, and you opt to move the ball \(m_{x,y}\) percent of the time.
Therefore, let's weight these two outcomes based on the probability of each of them happening, to obtain our final value for zone \(x, y\):
$$V_{x,y} = (s_{x,y} \times g_{x,y}) + (m_{x,y} \times \sum_{z=1}^{16} \sum_{w=1}^{12} T_{(x,y)\rightarrow(z,w)} V_{z,w})$$
This quantity looks beyond the checkmate; it values locations based on not just the immediate shooting threat, but the potential to induce danger later in the possession sequence.
It is inherently designed to capture a notion of 'threat', so 'Zone Threat' (ZT) seems like an apt name for it.
Putting it all together with the updated variable name, we get the following equation:
$$\boxed{\texttt{ZT}_{x,y} = (s_{x,y} \times g_{x,y}) + (m_{x,y} \times \sum_{z=1}^{16} \sum_{w=1}^{12} T_{(x,y)\rightarrow(z,w)} \texttt{ZT}_{z,w})}$$
Note: for simplicity, in this example I've discretized start and end locations to the grid cell that they fall in.
You can still compute the ZT map using a fixed-size grid, but when computing values for events, you can use the exact location coordinates to get more precise estimates!
```

## Method AVF

```text
3 AVF: A FRAMEWORK FOR VALUING
PLAYER ACTIONS
This section introduces the AVF (Valuing Actions by Estimating
Probabilities) framework for valuing actions performed by soccer
players. First, we show how to use scoring and conceding proba-
bilities to compute objective action values. Next, we show how to
convert a set of action values to a player rating that represents the
player’s total offensive and defensive contribution to their team.
3.1 Converting scoring and conceding
probabilities to action values
Broadly speaking, most actions in a soccer game are performed
with the intention of (1) increasing the chance of scoring a goal,
or (2) decreasing the chance of conceding a goal. Given that the
influence of most actions is temporally limited, one way to assess
an action’s effect is by calculating how much it alters the chances
of both scoring and conceding a goal in the near future. We treat
the effect of an action on scoring and conceding separately as these
effects may be asymmetric in nature and context dependent.
Suppose that for each game state Si = [a1, . . . , ai ], we have
access to the probabilities of scoring and conceding in the near
future for the home team h and the visiting team v. Let Pscor es (Si , h)
and Pconcedes (Si , h) denote the probability of the home team h
respectively scoring and conceding in the near future. Similarly,
let Pscor es (Si , v) and Pconcedes (Si , v) denote the probability of the
visiting team v respectively scoring and conceding in the near
future.
Valuing an action for a team then requires assessing the change
in probability for both scoring and conceding as a result of action
ai moving the game from state Si−1 to state Si . The change in
probability for team x scoring, where x can be either the home
team h or the visiting team v, can be computed as:
∆Pscor es (ai , x) = Pscor es (Si , x)− Pscor es (Si−1, x). (1)
This change will be positive if the action increased the probability
that team x will score a goal. We call this change ∆Pscor es (ai , x)
the offensive value of an action ai for team x. Similarly, the change
in probability for team x conceding can be computed as:
∆Pconcedes (ai , x) = Pconcedes (Si , x)− Pconcedes (Si−1, x). (2)
This change will be positive if the action increased the probability
that team x will concede a goal. However, all actions should always
aim to decrease the probability of conceding. That is why we call
the negation of this change −∆Pconcedes (ai , x) the defensive value
of an action ai for team x.
We combine Equations 1 and 2 to derive an action’s total AVF
value.
Definition 1 (AVF Value). The total AVF value of an action
is the sum of that action’s offensive value and defensive value.
V (ai , x) = ∆Pscor es (ai , x) + (−∆Pconcedes (ai , x)) (3)
Given that we are usually interested in the value of an action for the
team of the player performing the action, we use V (ai ) to denote
V (ai , xi ), where xi is the team of the player performing action ai .
The AVF framework provides a simple approach to valuing
actions that is independent of the representation used to describe
the actions. The framework’s strength is that it transforms the sub-
jective task of valuing an action into the objective task of predicting
the likelihood of a future event in a natural way.
3.2 Converting action values to player ratings
Our method assigns a value to each individual action. We can aggre-
gate the individual action values into a player rating for multiple
time granularities as well as along several different dimensions. A
player rating could be derived for any given time frame, where the
most natural ones would include a time window within a game, a
full game, or a full season. Regardless of the time frame, we compute
a player rating in the same manner. Since spending more time on
the pitch offers more opportunities to contribute, we compute the
player ratings per 90 minutes of game time. Given a time frame T
and player p, we compute the player’s rating as
ratinд(p) = 90 m Õ
ai ∈ATp
V (ai ), (4)
where ATp is the set of actions the player p performed during time
frame T , V (ai ) is computed according to Definition 1, and m is the
number of minutes the player played during T . This player rating
captures the average net goal difference contributed to the player’s
team per 90 minutes.
Additionally, instead of summing over all actions, a player’s
rating can be computed per action type. This allows constructing
a player profile, which may enable identifying different playing
styles. In general, player ratings can be computed along different
dimensions, depending on the use case.
4 ESTIMATING SCORING AND CONCEDING
PROBABILITIES
This section describes our method for estimating the scoring and
conceding probabilities required by the AVF framework. Let дoal(h)
denote a goal scored by the home team h, and дoal(v) denote a goal
scored by the visiting team v. Our task can then be defined as:
Given: game state Si = [a1, . . . , ai ];
Estimate: the probability of scoring and conceding in the near
future for the home team h and the visiting team v, which
we denote by:
Pscor es (Si , h) = P(дoal(h)∈ F k i |Si )
Pconcedes (Si , h) = P(дoal(v)∈ F k i |Si )
Pscor es (Si , v) = P(дoal(v)∈ F k i |Si )
Pconcedes (Si , v) = P(дoal(h)∈ F k i |Si )
where F k i = [ai+1, . . . , ai+k ] is the sequence of k actions
that follow action ai , and k is a user-defined parameter.
Because Pconcedinд (Si , h) = Pscor inд (Si , v) and Pscor inд (Si , h) =
Pconcedinд (Si , v), we only have to estimate the probability of scor-
ing and conceding for one team, and we get the probabilities of
the other team for free. We leverage this fact by only estimating
the scoring and conceding probabilities for the team that possessed
the ball in game state Si . Hence, our task simplifies to two separate
binary probabilistic classification problems with identical inputs
but different labels.
Given: game state Si , where xi is the team in possession of the
ball during Si ;
Estimate: (1) Pscor es (Si , xi ), and (2) Pconcedes (Si , xi ).
For both binary classification problems we train a probabilistic
classifier to estimate the probabilities. In principle, any machine
learning model (e.g., Logistic Regression, Random Forest, or Neu-
ral Network) that predicts a probability could be used to address
these tasks. However, an important criteria is that the probability
estimates should be well-calibrated [22]. We use CatBoost [26] and
justify this selection empirically in Section 5.6.3.
Applying a standard machine learning algorithm requires con-
verting the sequence of actions [a1, a2, . . . , am ] describing an entire
game into examples in the feature-vector format. Thus, one training
example is constructed for each game state Si . We now describe
how we compute the labels and features for each game state.
4.1 Constructing labels
For the first classification problem of estimating Pscor es (Si , xi ), we
assign a game state Si a positive label (= 1) if the team possessing
the ball after action ai scored a goal in the subsequent k actions,
and a negative label (= 0) in all other cases. Similarly, for the second
classification problem of estimating Pconcedes (Si , xi ), we assign a
game state Si a positive label (= 1) if the team possessing the ball
after action ai conceded a goal in the subsequent k actions, and a
negative label (= 0) in all other cases.
In both binary classification problems, k is a user-defined pa-
rameter that represents how far ahead in the future we look to
determine the effect of an action. In this paper, we chose k = 10
based on domain knowledge and preliminary experiments.
4.2 Constructing features
For each example, instead of defining features based on the entire
current game state Si = [a1, ..., ai ], we only consider the previous
three actions [ai−2, ai−1, ai ]. Approximating the game state in this
manner offers several advantages. First, most machine learning
techniques require examples to be described by a fixed number of
features. Converting game states with varying numbers of actions,
and hence different amounts of information, into this format would
necessarily result in a loss of information. Second, considering a
small window focuses attention on the most relevant aspects of the
current context. The number of actions to consider is a parameter
of the approach, and three actions was empirically found to work
well. From these three actions, we define features that impact the
probability of a goal being scored in the near future. Based on the
ADL representation, we consider three categories of features.
1. ADL features. For each of the three actions, we define a
set of categorical and real-valued features based on information
explicitly included in the ADL representation. We consider cate-
gorical features for an action’s type and result, and the body part
used by the player performing the action. Similarly, we consider
real-valued features for the (x, y)-coordinates of the action’s start
and end locations, and the time elapsed since the start of the game.
2. Complex features. The complex features combine informa-
tion within an action and across consecutive actions. Within each
action, these features include (1) the distance and angle to the goal
for both the action’s start and end locations, and (2) the distance
covered during the action in both the x and y directions. Between
two consecutive actions, we compute the distance and elapsed time
between them and whether the ball changed possession. These
features provide some intuition about the current speed of play.
3. Game context features. The game context features are (1)
the number of goals scored in the game by the team possessing the
ball after action ai , (2) the number of goals scored in the game by
the defending team after action ai , and (3) the goal difference after
action ai . We include these features because teams often adapt their
playing style to the current scoreline (e.g., a team that is 1-0 ahead
will play more defensively than a team that is 0-1 behind).
```
