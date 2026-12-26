# Why a small world model fails at walls

[LeWorldModel](https://arxiv.org/abs/2603.19312) is a small AI that imagines what will happen next and picks its moves from that. In the game PushT, a dot pushes a T shaped block until it matches a goal picture. I looked for where the released model breaks, and why.

The full report is `index.html`: download it and open it in a browser.

**In short**
- Most lost goals involve a wall. On 85 goals touching a wall, a version with extra practice won 52% in the first 25 moves. With perfect guessing of how a plan ends it won 81%. Some of those wins push the block through a wall, a game glitch; without them it is 45% against 65%. So bad guesses cost 20 to 29 points there.
- Where the wall is can be read inside the model, but its guess holds only about a quarter of the wall's effect on the block's place.
- Two reasons are supported: wall turns were 0.4% of its training steps, and it is taught to guess picture codes, not movement. Fixing both made single wall turns better (error 17 to 13 degrees).
- That was not shown to win more goals than the same amount of extra practice without the two fixes (90, 89, 85 against 98, 96, 96 of 131). Why is still open.

**Limits.** One model, one game, one to three training runs per version. Goals come from a clumsy scripted player, so scores can't be compared with the paper. All versions with this extra practice got worse on human play. The report lists what was not tested and which small scripts were not reviewed.

## The scripts

`tools/` holds the test scripts. Most start with what they do and how to run them; `demo_walls`, `glitch_goals`, `near_or_touch`, `wall_chart`, `wall_check`, `what_breaks` and `why_fail` do not say how. `jobs.py` needs [calder](https://github.com/6xvl/calder), which is not included, and its test of groups of parts used a calder version that is not published. They expect a folder `data` inside `tools/` with the released PushT weights, and the [official code](https://github.com/lucas-maes/le-wm) with its packages. The folder names were changed for this copy and the scripts were not run again after that. Weights and data are not included.

## Credits

- LeWorldModel, its code (MIT) and its weights are the work of its authors: [paper](https://arxiv.org/abs/2603.19312), [code](https://github.com/lucas-maes/le-wm). This project is not connected to them.
- Related work, including others who found the general problem first, is listed in the report.
- The tests, scripts and report here are by [6xvl](https://github.com/6xvl), MIT licence.
