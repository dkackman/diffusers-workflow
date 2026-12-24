# Audio8 reference length: 3 s, 8 s or 18 s (#2147, #2191)

Design and gate, committed before any arm ran. Plan v2 is on #2147. The result, with the scores, the file key and Don's ranking, is in `audio.md`, *Reference length: 3 s, 8 s or 18 s* (#2192): no clear winner, so the 5-10 s advice stays.

## Gate

A length wins if all of these hold:

- Don ranks it first for likeness on at least 2 of 3 lines, **for both voices**;
- it is not his least natural pick overall for either voice;
- it loses no more words than medium A, over all seeds;
- its mean similarity is not below medium A's.

A length effect smaller than the A/B wording effect (the score's move when only the reference's words change) is not a finding.

## Voices

Two public-domain LibriVox readings of the Gettysburg Address: John Greenman (`gettysburg_johng_librivox`, the #1386 source) and reader LAW (`gettysburgaddress_150anniv_1311_librivox`).

The plan's second voice was the Director from NOTES (booth jobs `8d850b7b02f0`, `b8db58f07ad3`). Its stop rule turned them away: the first take is 14.4 s long but holds about 5.7 s of speech, under the 11 s the rule asks for. LAW is the second public-domain reader the rule names as the replacement.

## References

Seconds are in the source recording. Every cut is levelled to -23 LUFS by `bench/workflows/audio8-2147-references.json`.

| Voice | Arm | Cut | Length | Words |
|---|---|---|---|---|
| Greenman | short A | 38.83-42.04 | 3.21 s | Now we are engaged in a great civil war, |
| Greenman | medium A | 38.83-47.69 | 8.86 s | short A + testing whether that nation, or any nation so conceived and so dedicated, |
| Greenman | long | 38.83-58.15 | 19.32 s | medium A + can long endure. + medium B |
| Greenman | short B | 55.10-58.15 | 3.05 s | We have come to dedicate a portion of that field. |
| Greenman | medium B | 50.57-58.15 | 7.58 s | We are met on a great battlefield of that war. + short B |
| Greenman | held out | 141.59-147.24 | 5.65 s | by the people, for the people, shall not perish from the earth. |
| LAW | short A | 52.52-55.57 | 3.05 s | The brave men, living and dead, who struggled here |
| LAW | medium A | 52.52-59.99 | 7.47 s | short A + have consecrated it, far above our poor power to add or detract. |
| LAW | long | 52.52-70.75 | 18.23 s | medium A + medium B + It is for us, the living, rather, |
| LAW | short B | 60.70-64.30 | 3.60 s | The world will little note nor long remember what we say here, |
| LAW | medium B | 60.70-67.20 | 6.50 s | short B + but it can never forget what they did here. |
| LAW | held out | 9.78-13.58 | 3.80 s | brought forth upon this continent a new nation, conceived in liberty |

Medium A and medium B overlap by 0 s for both voices. No phrase of a held-out clip is in any reference for that voice.

## Clips

`bench/arms/audio8-2147-reference-length.json`: 10 jobs (5 arms x 2 voices) of `bench/workflows/audio8-2147-clone-score.json`, each 3 lines x 3 seeds (11, 22, 33), so 90 clips.

1. The ferry was already leaving when the last passengers came running down the pier.
2. She folded the letter twice, put it back in the drawer, and never spoke of it again.
3. If the rain holds off until evening, we should have the whole roof finished before dark.

**The listening set is seed 22**, fixed here in advance: short A, medium A and long, 3 lines, 2 voices, 18 clips at -21 LUFS under shuffled names, plus the two held-out clips.
