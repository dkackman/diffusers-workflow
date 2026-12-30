# A declared task rate for `interpolate_frames` (#2333)

Status: **declined 2026-12-29** (issue #2333, closed not planned).
`interpolate_frames` gets no rate, and `cost=` is still refused on a
device-consuming command. A workflow that uses it is priced from its own run
history after its first success.

Why it was declined:

- The approved #1619 plan excludes pricing a command that runs a model, and
  the #2331 ruling upheld that for `matte_video`.
- #2331's second reopen trigger is not met: the only timing is one 2x run at
  one length and one frame size.
- The gap is small: the reported run took 15 s, was accepted with
  `minutes: null`, and succeeded.

Correction to the design below: the proposed rate leaves out frame size. RIFE
runs on the whole padded frame (`dw/tasks/interpolate_frames.py`), so a 1080p
clip has about four times the pixels of the clip that was timed, and a rate
with a 2x margin could quote low there. That is read from the code, not timed.

Reopen if either happens:

- a report from real work (not a QA probe) where a missing
  `interpolate_frames` or `matte_video` price led to a wrong quote or a
  blocked run;
- `interpolate_frames` timings at two or more clip lengths, two or more frame
  sizes, and 2x, 4x and 8x, showing that one formula fits.

## The gap

`interpolate_frames` declares no rate, so a task-only workflow with a
frame-rate doubling step, no cost block and no run history answers
`minutes: null`.

## Why this is a decision

The #1619 plan excluded commands that run a model, and the registry refuses
`cost=` on a `consumes_device=True` command (`dw/tasks/registry.py`
`_checked_cost`). The ruling on #2331 upheld that for `matte_video`
(`../2331-matte-video-task-rate.md`) and named a reopen trigger: "a second
fixed-model command turns up with a measured, frame-proportional time". This
report is offered as that trigger. It is from a QA run, not from real work.

`interpolate_frames` is RIFE v4.13. `model_name` and `filename` change where
the weights come from, not the network.

## What is measured

One run, job `58cf725823b6` on lem (`cuda:1`): 265 frames at 960x544, 24 fps,
`multiplier: 2`. From the server log, about 1 s to load the weights and 5 s to
interpolate, roughly 0.45 s per input second. Nothing has measured
`multiplier` 4 or 8, `refill`, a CPU or `mps`, or another frame size.

## The time depends on the arguments

The model runs once per new frame:

- `multiplier` 2, 4 and 8 make 1, 3 and 7 frames per source gap.
- `refill: "held"` makes one frame per held frame, so never more than
  `multiplier: 2` does.

A single flat rate that covers 8x would quote the 2x case about seven times too
high.

## Proposal

- `interpolate_frames` declares `{"fixed_seconds": 5, "per_input_second": 1}`,
  the per-second figure being for one new frame per source gap (about twice the
  measured rate).
- A declared rate may name an integer argument that multiplies the per-second
  figure by the argument minus one: `multiplier`, default 2. `refill` counts as
  2.
- A command that consumes a device may declare a rate only if it says the rate
  holds on CUDA alone. Away from CUDA the workflow stays unpriced and
  `unpriced_reason` names the command.
- Before the rate ships, time 4x and 8x on lem to check that the time follows
  the frame count.
- `matte_video` then meets the same rule, with the figures already in its own
  proposal. It is included only if the ruling says so.
- `docs/TASKS.md` (*Adding a task*) and the `docs/ARCHITECTURE.md`
  *Adding a task* row say the new rule.

## Without it

`interpolate_frames` stays unpriced until the workflow has run history. It can
still be run by acknowledging `minutes: null`.

## The sweep the issue asks for

Done in #2331: the commands that run no model now declare rates, apart from
`batch_decode_post_process`, which is never in a task-only workflow. What
remains unpriced is the commands that consume a device.
