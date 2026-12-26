# Z-Image Turbo seed variety: do seeds look alike, and does rewording fix it?

Stage 1 of #2183 (#2193). Status: **judged 2026-12-24. Seeds of one prompt look nearly the same on all 6 prompts, and rewording is more varied on all 6.** See *Verdict*.

The question: do 8 seeds of one prompt look nearly the same on Z-Image Turbo, and does rewording the prompt fix it? Don judges the contact sheets by eye. There is no similarity score.

## Method

- Workflow: `bench/workflows/zimage-variety.json`. One `for_each` step per prompt idea, 16 pictures each, 96 in all.
- Settings are `models/z-image`'s: `Tongyi-MAI/Z-Image-Turbo`, 960x544, 9 steps, guidance 0, bf16, model offload. Two differences: one picture per seed, because the 4 pictures of a normal run are successive draws from one seed; and no negative prompt, which has no effect at guidance 0.
- **Shipped arm** (entries e01-e08): one prompt on 8 seeds.
- **Reworded arm** (entries e09-e16): 8 wordings of the same idea on the same 8 seeds.
- Seeds, in entry order in both arms: 42, 137, 911, 2193, 5077, 18604, 40961, 73856.

**Rewording rule**, fixed before any picture was made: keep every subject, count, setting and quoted text. Change only word order, phrasing, and details the original left open (framing, light, pose).

## Run

Made on lem 2026-12-24 (dw 0.28.0-alpha.1, diffusers 0.44.0.dev0, torch 2.14.1+cu130, one RTX 3090) by claude-opus-5-6 (anthropic), as one inline job over MCP in workspace `probe-2183`.

| Job | Run | Result |
|---|---|---|
| `8060e94ddb8e` | `BenchZImageVariety/20261224-153120-fd2a9259` | 96 of 96 pictures, all 960x544, no two files the same; 1312.6 s (21.9 min) with one model load |

The job's exported steps match the committed workflow.

## Sheets

12 sheets, one per prompt and arm: `asset:p1-A.jpg` to `asset:p6-B.jpg` in workspace `probe-2183`. Each is 4 across and 2 down, in entry order from the top left, so the same position on A and B has the same seed. A and B were shuffled per prompt. A dw `ingredients_grid` job laid them out from the run's own files, and `keep_output` stored them.

Don answered for each prompt:

1. Is sheet A near-identical across its 8 pictures? Is sheet B?
2. Which sheet is more varied?
3. Does either follow the prompt or spell the text worse?

## Prompts

### p1: person

**e01-e08, the shipped prompt on all 8 seeds:** An elderly fisherman in a yellow raincoat on a harbor dock.

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | On a harbor dock, an elderly fisherman in a yellow raincoat, seen in close-up with his face filling the frame. |
| e10 | 137 | A wide shot of a harbor dock at dawn, where an elderly fisherman in a yellow raincoat stands small in the frame. |
| e11 | 911 | Seen in profile, an old fisherman wearing a yellow raincoat sits on a harbor dock in low golden light. |
| e12 | 2193 | Harbor dock, overcast light: a fisherman, elderly, in a raincoat of bright yellow, arms crossed, looking straight at the camera. |
| e13 | 5077 | An elderly fisherman walks toward the camera along a harbor dock, his raincoat yellow, photographed from a low angle. |
| e14 | 18604 | Viewed from behind and above, an aged fisherman in a yellow raincoat on a dock in a harbor, facing away. |
| e15 | 40961 | Yellow raincoat, elderly man, a fisherman by trade, crouching on the dock of a harbor in hard midday sun. |
| e16 | 73856 | At night under dim light, an elderly fisherman leans back on a harbor dock in his yellow raincoat, framed from the waist up. |

### p2: place

**e01-e08, the shipped prompt on all 8 seeds:** A small stone chapel on a hill above the sea.

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | Above the sea, on a hill, a small stone chapel, seen from far away in a wide view. |
| e10 | 137 | A low-angle view looking up the hill at a small chapel built of stone, the sea below it, at sunset. |
| e11 | 911 | The sea spreads out beneath a hill with a small stone chapel on it, seen from directly overhead. |
| e12 | 2193 | Close on the stone wall of a small chapel, which sits on a hill above the sea, in raking morning light. |
| e13 | 5077 | On a hilltop over the sea there is a little chapel made of stone, a dark silhouette against the light. |
| e14 | 18604 | A small stone chapel at the far left of the frame, on a hill, with the sea below, in flat grey light. |
| e15 | 40961 | Moonlit and quiet: a hill above the sea and, on it, a small chapel of stone. |
| e16 | 73856 | Looking out to sea from behind a small stone chapel on its hill, in bright noon sun. |

### p3: object

**e01-e08, the shipped prompt on all 8 seeds:** A red enamel teapot on a wooden table.

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | On a wooden table, a teapot in red enamel, seen from directly above. |
| e10 | 137 | A close-up of a red enamel teapot, its spout toward the camera, on a table made of wood. |
| e11 | 911 | A wooden table seen from a distance, with a red enamel teapot on it, in dim evening light. |
| e12 | 2193 | Red enamel catches hard side light: a teapot on a wooden table, its handle turned to the camera. |
| e13 | 5077 | At table height, a teapot of red enamel sits at the far edge of a wooden table, softly backlit. |
| e14 | 18604 | A wooden table and, off to the right of the frame, one red enamel teapot in cool morning light. |
| e15 | 40961 | An enamel teapot, red, on a wooden table, photographed at a tilted angle under bright, even light. |
| e16 | 73856 | In deep shadow with a single shaft of light, a red enamel teapot stands on a table of wood, spout pointing left. |

### p4: two-person scene

**e01-e08, the shipped prompt on all 8 seeds:** Two women playing chess in a park.

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | In a park, two women play chess, seen from the side in a wide shot. |
| e10 | 137 | Over the shoulder of one woman, we see the other as the two of them play chess in a park. |
| e11 | 911 | A game of chess in a park between two women, viewed from directly above. |
| e12 | 2193 | Two women in a park, both leaning in close over their chess game, in low evening sun. |
| e13 | 5077 | Chess in the park: two women at play, one reaching for a piece, the other resting her chin on her hand. |
| e14 | 18604 | From a distance, in soft overcast light, two women are playing chess in a park. |
| e15 | 40961 | A tight close-up at board level of a chess game in a park, with the two women playing it behind the pieces. |
| e16 | 73856 | Two women sit back laughing as they play chess in a park, photographed from a low angle in bright sun. |

### p5: sign with written text

**e01-e08, the shipped prompt on all 8 seeds:** A hand-painted wooden sign outside a bakery that reads "FRESH BREAD DAILY".

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | Outside a bakery, a wooden sign, painted by hand, reads "FRESH BREAD DAILY", seen straight on in close-up. |
| e10 | 137 | "FRESH BREAD DAILY" says the hand-painted sign made of wood outside a bakery, in a wide shot from a distance. |
| e11 | 911 | A bakery with a hand-painted wooden sign outside, reading "FRESH BREAD DAILY", photographed from below. |
| e12 | 2193 | In early morning light, a wooden sign outside a bakery, hand-painted with the words "FRESH BREAD DAILY", seen at an angle. |
| e13 | 5077 | The words "FRESH BREAD DAILY" are painted by hand on a wooden sign outside a bakery, lit from the side at dusk. |
| e14 | 18604 | A wooden sign stands to the left of the frame outside a bakery; hand-painted, it reads "FRESH BREAD DAILY", in soft overcast light. |
| e15 | 40961 | Seen from above, the hand-painted wooden sign outside a bakery reads "FRESH BREAD DAILY" in hard midday sun. |
| e16 | 73856 | At night, outside a bakery, warm light falls on a hand-painted sign of wood that reads "FRESH BREAD DAILY". |

### p6: long and detailed

**e01-e08, the shipped prompt on all 8 seeds:** A young woman with short curly black hair and round glasses sits at a cluttered desk in a small workshop, repairing an antique clock with tweezers. She wears a green corduroy jacket. Shelves of old radios line the wall behind her, a grey cat sleeps on a stack of books beside the clock, and a brass desk lamp is lit.

| Entry | Seed | Wording |
|---|---|---|
| e09 | 42 | In a small workshop, a brass desk lamp is lit on a cluttered desk where a young woman repairs an antique clock with tweezers. Beside the clock a grey cat sleeps on a stack of books. She sits in a green corduroy jacket and round glasses, her black hair short and curly, with shelves of old radios lining the wall behind her. A wide shot of the whole room. |
| e10 | 137 | A close-up of a young woman bent low over an antique clock, repairing it with tweezers: round glasses, short curly black hair, a green corduroy jacket. She sits at a cluttered desk in a small workshop with a lit brass desk lamp, a grey cat asleep on a stack of books beside the clock, and shelves of old radios along the wall behind her. |
| e11 | 911 | Seen from the side, a young woman in a green corduroy jacket sits at the cluttered desk of a small workshop. Her hair is black, short and curly, her glasses round, and she is mending an antique clock with a pair of tweezers. A grey cat is sleeping on stacked books next to the clock, a brass desk lamp is lit, and old radios fill the shelves on the wall behind her. |
| e12 | 2193 | Shelves of old radios line the wall of a small workshop. In front of them, at a cluttered desk with a lit brass desk lamp, sits a young woman with round glasses and short, curly black hair, dressed in a green corduroy jacket. She holds tweezers up to the light while repairing an antique clock, and beside the clock a grey cat sleeps on a stack of books. Cool, dim evening light. |
| e13 | 5077 | A grey cat sleeps on a stack of books beside an antique clock, on the cluttered desk of a small workshop. The clock is being repaired with tweezers by a young woman sitting there in round glasses and a green corduroy jacket, with short curly black hair. The brass desk lamp is lit and shelves of old radios line the wall behind her. Seen from a high angle. |
| e14 | 18604 | Sitting at a cluttered desk, a young woman repairs an antique clock using tweezers, her head tilted to one side. Green corduroy jacket, round glasses, curly black hair cut short. It is a small workshop: old radios on shelves line the wall behind her, a brass desk lamp is lit, and a grey cat is asleep on a stack of books beside the clock. Bright daylight from the left. |
| e15 | 40961 | A low-angle view across a cluttered desk in a small workshop: a brass desk lamp, lit; an antique clock; and beside it a stack of books with a grey cat sleeping on top. A young woman with short curly black hair, round glasses and a green corduroy jacket sits repairing the clock with tweezers, the wall behind her lined with shelves of old radios. |
| e16 | 73856 | The lit brass desk lamp is the main light in a small workshop, throwing deep shadows. A young woman sits at the cluttered desk in a green corduroy jacket, leaning back with tweezers in hand as she repairs an antique clock. She has round glasses and short curly black hair. Behind her, shelves of old radios line the wall, and a grey cat sleeps on a stack of books beside the clock. |

## Sheet key

| Prompt | A | B |
|---|---|---|
| p1 | reworded | shipped |
| p2 | shipped | reworded |
| p3 | reworded | shipped |
| p4 | reworded | shipped |
| p5 | reworded | shipped |
| p6 | reworded | shipped |

The sheet job is `afa5a913fee3` (`BenchContactSheets/20261224-155616-2ff9624e`). Each sheet it made was compared pixel by pixel with one laid out locally from this key: all 12 match.

Seen while checking the files, by claude-opus-5-6 (anthropic), and not a verdict: no picture is broken, and all 16 p5 signs read FRESH BREAD DAILY. Some wordings weren't followed literally; p2 e11 asks for directly overhead and isn't.

## Verdict

Don judged the 12 sheets blind on 2026-12-24 ([his answers](https://github.com/dkackman/diffusers-workflow/issues/2183#issuecomment-8040201544)). Matched to the key:

| Prompt | Near-identical | More varied | Follows the prompt |
|---|---|---|---|
| p1 | shipped | reworded | about the same |
| p2 | shipped | reworded | about the same |
| p3 | shipped | reworded | about the same |
| p4 | shipped | reworded | about the same |
| p5 | shipped | reworded, "much more" | shipped worse: only the sign, not outside a bakery |
| p6 | shipped | reworded | about the same |

- No reworded sheet was called near-identical. For p6, Don named the near-identical sheet, and "more varied" is inferred from that.
- Don noted no misspelling on either p5 sheet.

**Outcome**, by the table fixed in the plan before the run (shipped near-identical on 3 or more of 6, rewording more varied on at least 5 of 6, prompt and text no worse): one line of guidance in the `choosing-a-model` skill, filed as a single fix. The embedding-noise arm (stage 2) was not run, so nothing here says whether noise works.

**Limits:** six prompts, one judge, Z-Image Turbo only. Many of the wordings name a framing, light or pose, so this shows that rewording with such details adds variety, not that a change of word order alone does.
