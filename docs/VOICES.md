# Voices across recordings

The diarizer numbers a recording's speakers in the order they first speak;
the numbers mean nothing in the next recording. To name a speaker in a new
recording as someone already named, the app saves people's voices as
speaker embeddings (core/embed.c, ReDimNet2 B4) and asks core/voices.c
whether a new speaker is one of them. This is speaker grouping with
embeddings: a saved person's clip is compared with the new speaker's clips,
and an answer of no one is the safe answer, since it leaves the person to
say who it is.

## The rule

- **Clips**: 4 s of the speaker, 0.25 s into a stretch of at least 4.5 s
  that no other speaker's stretch overlaps; at most three, spread evenly
  over the recording (`pk_voice_clips`; eight until 2026-12-07, "Three
  clips a speaker").
- **A speaker with little speech**, fewer than three such clips, is heard
  in more of what they said (`pk_voice_pieces`): 4 s windows back to back
  through each clean piece of their speech of 4.5 s or more, and then the
  clean pieces of 1.5 s to 4.5 s put end to end and cut into 4 s. Three
  at most, as before, and the same votes.
- **A profile**: one clip of a speaker: the first that is their voice,
  over the cutoff with at least half of their other clips, and the first
  of all where none is (`pk_voice_first`). (`pk_voice_profile` sums
  several clips' embeddings and makes the sum length 1; the rule is
  measured with one clip.)
- **A person**: one profile, the speaker they were saved as, or several,
  their voices: one more each time the user says a speaker the rule did
  not name is them, up to the five the rule was measured with. A name the
  rule gave adds none, so a wrong name cannot change who a person is.
  Keeping people and their profiles is the caller's; the rule is told
  whose each profile is.
- **A vote**: each clip votes for the person whose profile it is nearest,
  when its cosine is over 0.46 and 0.05 over the nearest profile of anyone
  else (`PK_VOICE_CUTOFF`, `PK_VOICE_MARGIN`). A person's other profiles
  are not runners-up.
- **A name**: the person at least two clips and more than half of them
  voted for (`pk_voice_name`). A speaker with one clip is the person it
  votes for at a cutoff of 0.55 (`PK_VOICE_ALONE`), or at 0.50 when it is
  0.15 over the nearest profile of anyone else (`PK_VOICE_NEAR`,
  `PK_VOICE_NEAR_CLEAR`), or at 0.46 when it is 0.20 over it
  (`PK_VOICE_CLEAR`); with none, no one.

The clip length, the margin and the votes come from the research that
chose the model (two speakers' embeddings, two models, four lengths). The
cutoff comes from the first test below, and several profiles a person
from the second.

## The test (2026-11-25)

106 episodes of two shows (Pivot, Prof G Markets) through
`piquito-c speakers`, 575 speakers, 514 with clips. Each speaker was
labelled from the episode's transcript and title (a host, a guest, an ad,
someone unnamed), and each named person was saved from one clip of the
first episode they speak in: 65 people. Every other speaker was then named
or not against all 65. An episode uploaded twice was counted once, and a
clip played in two episodes (the same recording) was left out.

At the research's cutoff, 0.397, 186 of the 187 speakers who were a saved
person, in another episode, were named, and none as someone else: the
hosts, the returning guests and the stand-in hosts across both shows, with
their different rooms. 33 speakers labelled as someone else, or no one,
were named. Peter listened to each beside the saved person's clip:

| A named speaker's median cosine to the person | Heard as                                    |
| --------------------------------------------- | ------------------------------------------- |
| 0.41-0.45                                     | 4 someone else (three ads, a movie trailer) |
| 0.49-0.76                                     | 27 the same person, 2 unsure (0.62, 0.69)   |

The 27 were labelling's misses, not the model's: ads the hosts read
themselves, labelled as ads, and second guests the transcript never named,
whom the model named as the returning guest they were. The cutoff, 0.46,
is the middle of the gap between them:

| Cutoff | Returning speakers named | Heard as someone else, named |
| ------ | ------------------------ | ---------------------------- |
| 0.397  | 186 of 187               | 4                            |
| 0.45   | 186                      | 0                            |
| 0.46   | 185                      | 0                            |
| 0.50   | 182                      | 0                            |
| 0.55   | 157                      | 0                            |

With three clips saved for each person instead of one, a speaker heard as
someone else was still named at 0.50, and at 0.46 one more that had not
been named before, so not listened to: one clip is the profile.

core/voices.c gives the same names as the test's Python on all 514
speakers, and the same clips for all 575 (a local check: the episodes'
audio and its embeddings stay off the repository).

Not measured: recordings that are not podcasts, a room or microphone
change for the same person beyond the shows' own, children's voices,
languages other than English, and a person saved from a clip of someone
else (the app's ask decides that, not this).

## The test with several voices (2026-12-04)

A person is not always heard as their one saved clip has them: another
room, another microphone, an ad they read. In the app, a host reading an ad
was not named as the host. So a person may have several profiles, and the
question is what names that adds, and what wrong ones.

The same episodes, labels and verdicts as the first test: 104 episodes
(the two uploaded twice left out), 504 speakers with clips, the 65 people.
187 speakers are a saved person in another episode by their label, and 27
more by Peter's ear (17 ads a host read, 10 others); 4 he heard as someone
else and 2 he was unsure of; 93 are ads, clips and guests no one has
listened to, and 39 are two voices under one number.

**The rule.** With the margin against the next profile, whoever's, a
person's second voice is their first's runner-up and takes their names
away: with every person given a voice from each of the first five episodes
they are known in, 0 of 166 returning speakers were named. With the margin
against the nearest profile of anyone else, 166 of 166. With one profile a
person the two are one rule: core/voices.c gives the names it gave before
on all 504 speakers, and with several the names of the test's Python
(100 profiles, and 269; a local check, like the first test's).

**As the app is used.** The episodes are gone through in an order. Each
person is saved from one clip of the first episode they speak in. A
speaker known to be a saved person whom the rule does not name is named by
the user, and that adds a voice to the person, the speaker's first clip;
the episodes after are named against every voice.

In the test's own order, by date, one voice names 185 of the 187 and all
27, and several voices change nothing. The two not named each add a voice
(a host in one episode, whose clips score 0.41 to 0.57, four votes of
eight; a guest whose second appearance scores -0.07 to 0.20 with the clip
she was saved from, two labels the test took as one person), and no later
speaker's name changes, with two, three or five voices allowed: 185, 27,
and none of the 4 heard as someone else.

That order saved the hosts from clips that serve them well. Over 30 random
orders of the episodes, each person saved from whichever episode comes
first, summed:

| Voices a person, at most | Returning speakers named, of 5,597 | Ad reads named, of 505 | Named as someone else | Times the user named someone |
| ------------------------ | ---------------------------------- | ---------------------- | --------------------- | ---------------------------- |
| 1                        | 5,178 (92.5%)                      | 374 (74%)              | 20                    | 550                          |
| 2                        | 5,459 (97.5%)                      | 453 (90%)              | 1                     | 190                          |
| 3                        | 5,483 (98.0%)                      | 470 (93%)              | 1                     | 149                          |
| 5                        | 5,490 (98.1%)                      | 471 (93%)              | 1                     | 141                          |
| 5, the rule as it was    | 4,086 (73.0%)                      | 280 (55%)              | 1                     | 1,736                        |

The 10 others heard as a saved person were named in every order by every
row, and none of the 4 heard as someone else in any. No speaker one voice
named right went unnamed with two, three or five. An order has 213 such
speakers on average; the worst named 125 of its own with one voice, and
with five the worst named 204.

The ad reads are what one voice loses first, and what several bring back:
97 more of them named with five voices, 42 by a voice that was itself an
ad read and 50 by a voice from an episode's own track. Of the 135 voices
added, 72 were a host's track of an episode, 33 an ad a host read, and 30
the second label of the guest above.

**Named as someone else.** All 20 with one voice are a host named as one
guest, whose saved clip is the host's voice: the diarizer's track of the
guest opens on the host's line introducing him (0.55 with the host's own
profile, 0.04 to 0.11 with the rest of the guest's track). A host saved
from a clip that serves them badly is then nearer his. Several voices
leave 1 of the 20, an ad read at 0.43 to 0.49 with that clip. It is the
case the first test left unmeasured, a person saved from a clip of someone
else, and the cutoff does not answer it: 0.50 leaves that one unnamed, and
with it 45 speakers that one voice named right at 0.46.

**How many.** In 1,950 saved people over the 30 orders, 83 gained a voice:
50 ended with two, 20 with three, 7 with four, 6 with five. Five was
reached in 2 orders, by 6 of the user's 141 acts. Turning those away named
5,490 returning speakers and replacing the oldest added voice 5,492: the
test does not tell the two apart. Two voices lose 31 returning speakers
and 18 ad reads that five name.

**Which clip.** A voice is the speaker's first clip, as a person's first
profile is. The sum of the speaker's clips as the voice named more (5,517
and 487, in 98 acts) and no one else wrongly here, but a sum is nearer to
strangers too: with each person's one profile the sum of their saved
track's clips, the ad voice Peter heard as someone else is named as a
guest at 0.46, 0.50 and 0.55, and with the clip nearest the track's other
clips, at 0.46. With the first clip it is not named at any. One profile
alone, tried on every speaker known to be someone else (64,215 trials, no
other profile to be the margin against): the first clip names 15 (7 by
two tracks whose first clip is another speaker's, 0.04 to 0.25 with the
rest of its own track; 7 a host as a guest whose clip is near his; 1 a
guest as another), and the sum 7, six of them one guest as another.

**The first clip that is theirs.** The 20 wrong names came of one saved
clip, and a first clip is not always the speaker's: of 274 tracks of known
people with two clips or more, the first clip is over the cutoff with at
least half of the track's other clips in 266, the second is the first that
is in 7, and none is in 1. Saving a person, and adding a voice, by the
first clip that is (`pk_voice_first`) changes one of the 65 profiles in
the test's own order, the guest's above, and none of its names at 0.46,
nor its counts at 0.50 and 0.55. Over the 30 orders:

| Voices a person, at most | The profile              | Returning speakers named, of 5,597 | Ad reads named, of 505 | Named as someone else | Times the user named someone |
| ------------------------ | ------------------------ | ---------------------------------- | ---------------------- | --------------------- | ---------------------------- |
| 1                        | the first clip           | 5,178                              | 374                    | 20                    | 550                          |
| 1                        | the first that is theirs | 5,309                              | 389                    | 0                     | 404                          |
| 5                        | the first clip           | 5,490                              | 471                    | 1                     | 141                          |
| 5                        | the first that is theirs | 5,530                              | 473                    | 0                     | 99                           |

Alone on the 64,215 trials it names 8, the 15 less the 7 of the two
tracks; and with every known track a voice, none of the 4 heard as someone
else, as the first clip. The worst order named 125 of its known speakers
with one voice by the first clip and 169 by this, and with five voices
204 and 207. core/voices.c takes the clip the test's Python does on all
504 speakers: not the first for 23 of them.

**The cutoff and the margin stay.** At 0.50, five voices name 5,473
returning speakers and 464 ad reads, and with a margin of 0.10 they name
5,436 and 463. Neither removes a name known to be wrong but the 1 above.

**The most profiles.** With no user, and every person given a voice from
each of the first five episodes they are known in (100 profiles), from
sixteen, or from every one (269, a host's 82): none of the 4 heard as
someone else is named, and the nearest of them stays at one vote of three
(0.59 with the first profile of the guest it was compared with). Only 18
of the 65 people are known in a second episode, 15 of them in four more
at most, so what many voices of a guest would name is measured on few
people.

**Not listened to.** Names several voices give that no one has heard,
counted neither way: two unnamed guests of two episodes, each named by
the second voice of the guest above (0.48 to 0.62, eight votes of eight);
a news clip named as a politician by a second clip of him (0.47 and 0.55,
its only two clips); and one or two tracks of two voices under one number,
named as a returning guest or a host. One voice gives the same names in
the orders where that clip is the one the person was saved from.

Not measured: an ad read that no saved clip of the host names (in this
test a host saved from a good clip has every ad read named, so the app's
case is only as near as a badly saved host); a voice added by mistake,
which names that speaker's later appearances as the person, as it was
told; a speaker with one clip as a voice; and what the first test left
out.

## Names before the end (2026-12-04)

Measured and not built: what the rule says of a speaker from the clips
there are 2, 5 and 10 minutes into a recording, beside what it says at
the end. The same 104 episodes and the first test's 65 profiles. The rows
are the held diarizer's as `pk_hold_to` gives them at each time, the clips
`pk_voice_clips`' over the stretches so far, and an early speaker is the
end's speaker it shares most speech with. (The same run's end gives the
first test's turns for every episode and its names for all 504 speakers;
101 of the episodes are long enough for the 10 minutes.)

| Into the recording | Speakers named | The end's name | Another name at the end | No name at the end | Hosts named, of those the end names |
| ------------------ | -------------- | -------------- | ----------------------- | ------------------ | ----------------------------------- |
| 2 minutes          | 101            | 98             | 2                       | 1                  | 96 of 152                           |
| 5 minutes          | 144            | 143            | 0                       | 1                  | 128 of 147                          |
| 10 minutes         | 149            | 148            | 0                       | 1                  | 130 of 145                          |

The two renamed at 2 minutes were named against their label: a host named
as a stand-in host from the six clips of her first two minutes, and a
host named as the guest saved from the host's line. The one that loses its
name at 5 and 10 minutes is a host, named right, whom the end gives four
votes of eight: the host the first test leaves unnamed.

A stricter rule for the early name: at 2 minutes only 0.55 with four votes
leaves none of the three, and names 29 (29 of the 152 hosts). At 5
minutes a cutoff of 0.50 names 137, every one the end's name (124 of 147
hosts). At 10 minutes 0.50 still names the host the end does not, and
0.55 names 121, every one the end's (107 of 145 hosts).

**The diarizer's numbers are not the end's.** A voice held later takes the
diarizer back, and the rows from there are heard again: in 22 of the 104
episodes it goes back past 2:00 later on, in 4 past 5:00 and in 1 past
10:00. Of the speakers with 10 s of speech by then, 69 of 256, 16 of 264
and 5 of 267 are in another column at the end (83.7%, 96.8% and 98.7% of
their speech stays in its column). The number a speaker is shown by, the
order of first speech, is another at the end for 27, 50 and 51 of them,
in 16, 25 and 27 episodes: the voices held are heard again after the
recording and take their places in the order (of the 25 episodes at 5
minutes, voices were held in 24 and two numbers joined in 6). Of the 144
speakers named at 5 minutes, 5 are in another column at the end and 24
have another number. An early name belongs to the speech it was heard in,
not to a number.

Not measured: a time between these three, an early name with several
voices a person, and anything that is not these two shows.

## Speakers with little speech (2026-12-04)

A soundbite, an ad, a caller: the rule takes one clip from a stretch
however long it is, and none from a stretch under 4.5 s, so a speaker of
one long stretch has one clip and a speaker of short answers none, and
neither is named or, with none, saved. In the app a soundbite of a
president, named by hand, was "Speaker 4" again in the next recording he
was in. Of the test's 575 speakers 82 have one clip (22 s of clean
speech at the median) and 61 none (5.5 s).

**What a short speaker could be heard in**, tried on the 214 speakers
known to be a saved person in another episode, each cut down to the
clips named (the rule as it is, against the 65 people; "stranger" is the
same speaker with their person not saved, where any name is wrong):

| heard only in                              | speakers | named right | named wrong | stranger named |
| ------------------------------------------ | -------- | ----------- | ----------- | -------------- |
| two of the rule's clips (two stretches)    | 214      | 195 (91.1%) | 0           | 1              |
| three of the rule's clips                  | 199      | 197 (99.0%) | 0           | 1              |
| two windows back to back in one stretch    | 211      | 198 (93.8%) | 1           | 1              |
| three windows back to back                 | 149      | 148 (99.3%) | 0           | 0              |
| two pooled clips (short pieces end to end) | 170      | 151 (88.8%) | 0           | 0              |
| three pooled clips                         | 164      | 158 (96.3%) | 0           | 0              |
| two 2 s clips                              | 214      | 167 (78.0%) | 1           | 1              |
| four 2 s clips                             | 204      | 176 (86.3%) | 1           | 1              |
| one clip, cutoff 0.46                      | 214      | 205 (95.8%) | 1           | 6              |
| one clip, cutoff 0.55                      | 214      | 184 (86.0%) | 1           | 1              |
| one clip, cutoff 0.65                      | 214      | 129 (60.3%) | 1           | 1              |

Windows in one stretch and pooled pieces name as two clips of two
stretches do; 2 s clips name fewer; one clip alone names six strangers at
the rule's cutoff, and 86% of its people at 0.55, where the one stranger
left is the stretch that follows. The wrong name in the windows' row, and
in the one-clip rows, is a
host's stretch that is another person's voice (the diarizer's column
opens on a stand-in host: cosine 0.67 with her, 0.30 with the host): the
whole of a short speaker is one voice, and a long speaker's other clips
outvote such a stretch. The stranger named from two of the rule's clips
is a guest at 0.48 and 0.49 from another guest.

**The rule taken** (`pk_voice_pieces`): a speaker with fewer than three of
the rule's clips is heard instead in windows, 4 s back to back from
0.25 s into each clean piece of 4.5 s or more (a stretch of theirs less
every other speaker's stretches), spread evenly when there are more than
eight; and, while there is room, in pooled clips, the clean pieces of
1.5 s to 4.5 s with 0.25 s off each end, end to end in order, each 4 s a
clip and what is left over dropped. Three or more of the rule's clips are
kept as they are, so every speaker the two tests above name is heard as
before.

On the test's 200 speakers with fewer than three of the rule's clips (the
people's own saved speakers left out):

| the rule's clips | speakers | two clips or more now | one | none | named before | named now |
| ---------------- | -------- | --------------------- | --- | ---- | ------------ | --------- |
| none             | 61       | 14                    | 16  | 31   | 0            | 4         |
| one              | 77       | 67                    | 10  | 0    | 0            | 7         |
| two              | 62       | 62                    | 0   | 0    | 18           | 18        |

"Named now" is with one clip's vote, below; the windows and pooled clips
alone are the seven of the middle row. 22 of the 200 are known to be a
saved person (the label, or Peter's ear): 15 were named, all right, and
20 are, all right; the 18 named before keep their names. The seven new
names from two clips or more are four of a host's (about a minute of
speech each: one clip by the rule, eight now), two ads named as the hosts
of the show they are in, which no one has listened to, and a soundbite
named as the president it is by its words. The two known and not named:
a host with no clean piece, and a speaker labelled a host whose four
clips are at 0.10 and under with him.

**One clip** is all a speaker of a few seconds has: in the recording this
began with, the two soundbites are 6 s and 7 s of speech, a clip each.
Each of the 1,541 clips of the 214 known speakers, taken alone:

| cutoff | names its person | names someone else | named with its person not saved |
| ------ | ---------------- | ------------------ | ------------------------------- |
| 0.46   | 1,474 (95.7%)    | 1                  | 15                              |
| 0.50   | 1,412 (91.6%)    | 1                  | 4                               |
| 0.55   | 1,263 (82.0%)    | 1                  | 1                               |
| 0.60   | 1,049 (68.1%)    | 1                  | 1                               |

The one left from 0.55 on, in both columns, is the clip of the host's
stretch that is the stand-in host's voice, named as her. A margin of 0.10
or 0.15 in place of 0.05 changes nothing at 0.55 but 16 right names lost
at 0.15. So one clip names at 0.55 (`PK_VOICE_ALONE`), with the margin
every vote has. Of the test's 26 speakers with one clip, four are named:
soundbites at 0.60, 0.57 and 0.56 with the people named (the next
person's 0.41 and 0.38), each theirs by its words or its label, and a
montage of a show's stand-in hosts at 0.59 with one of them (next 0.30).
A fifth soundbite, the first one's speaker by its words, is at 0.54 and
not named; the rest are at 0.44 and under. None of these has been
listened to. 31 speakers still have no clip: under 1.5 s clean at a time,
or under 4 s of it in all.

**One clip, clear of everyone else.** The rule above went to a store of
14 people saved from other recordings. Short speakers who are none of them
stayed unnamed in four recordings (0.31 and under with the nearest
person), and so did the soundbite this began with: its clip is at 0.49
with its person, saved from another recording, and the next person is at
0.26. A clip that near to one person and that far from the rest is rare
for a stranger, so one clip also names when it is over the rule's cutoff
and well clear of the next person. The same 1,541 clips, named when over
0.55 or:

| or over, and clear by    | names its person | names someone else | named with its person not saved | of the 26 named |
| ------------------------ | ---------------- | ------------------ | ------------------------------- | --------------- |
| (0.55 only)              | 1,263 (82.0%)    | 1                  | 1                               | 4               |
| 0.46, 0.25               | 1,277 (82.9%)    | 1                  | 1                               | 4               |
| 0.50, 0.20               | 1,305 (84.7%)    | 1                  | 2                               | 4               |
| **0.46, 0.20**           | 1,311 (85.1%)    | 1                  | 4                               | 4               |
| 0.50, 0.15               | 1,371 (89.0%)    | 1                  | 2                               | 5               |
| 0.46, 0.15               | 1,393 (90.4%)    | 1                  | 5                               | 5               |
| 0.50, 0.15 or 0.46, 0.20 | 1,377 (89.4%)    | 1                  | 4                               | 5               |

A margin without the higher cutoff is worse: over 0.46 and 0.20 clear
alone names 79.8% and 4 strangers. The strangers named are all one host's
clips as the stand-in host whose voice hers is like (0.46 to 0.54, 0.22 to
0.24 clear; the fifth, at 0.15, a guest as another guest), a pair no
margin here separates. Taken: 0.46 and 0.20 (`PK_VOICE_CLEAR`), the
loosest row that names the soundbite, on Peter's word that a wrong name
in a few hundred is better than a blank as often: a name the rule gives
is marked as one, is corrected by renaming, and adds no profile to the
person. The last row names 66 clips more with the same four strangers and
is not taken: a third step for a band of clips that differs only where
many people are saved.

With fewer people saved the next person is farther, and with one saved
there is none, so the second test is the rule's cutoff alone. 40 draws of
n of the 65 people, every clip against each draw, a clip whose person is
not drawn a stranger's:

| people saved | known clips named right, 0.55 only | with 0.46 and 0.20 | strangers' clips named, 0.55 only | with 0.46 and 0.20 |
| ------------ | ---------------------------------- | ------------------ | --------------------------------- | ------------------ |
| 1            | 93.2%                              | 98.3%              | 0 of 60,147                       | 10 (0.02%)         |
| 2            | 85.4%                              | 94.9%              | 1 of 59,512                       | 18 (0.03%)         |
| 5            | 78.9%                              | 92.0%              | 4 of 55,661                       | 40 (0.07%)         |
| 14           | 80.7%                              | 89.8%              | 8 of 45,364                       | 45 (0.10%)         |
| 30           | 82.8%                              | 88.7%              | 14 of 36,212                      | 60 (0.17%)         |

Known clips named as someone else are 0.05% and under in every row, the
same with either rule. (The strangers here are the test's known speakers,
who are mostly unlike each other; the 26 above are the kind a recording
brings.)

`pk_voice_pieces` gives the same pieces as the Python that made these
tables, sample for sample, on all 575 speakers of the 106 episodes' turns
(208 of them with fewer than three clips; 126 pooled clips, four pieces
in a clip at most).

## Soundbites found by their words (2026-12-05)

The one-clip rule's second test (0.46 and 0.20 clear) was taken on one
soundbite. To see it on more, every speaker with under three minutes of
speech in the 106 episodes, and in two episodes that came after, was read
in the transcript, and the soundbites of public figures picked out by
what they say: not by voice, and not listened to. One president is in
nine of them (eight recordings; one speech is played in two shows and is
not compared with itself), and three of the nine are speakers the test's
labels name; the rest were not part of any number above. Each of the nine
saved as his one voice in turn, among the test's 64 other people, and
every clip of each other soundbite heard alone, 269 clips:

| a clip alone is named when   | his clips named | named as someone else |
| ---------------------------- | --------------- | --------------------- |
| over 0.55                    | 124 (46%)       | 0                     |
| or over 0.50 and 0.20 clear  | 166 (62%)       | 0                     |
| or over 0.46 and 0.25 clear  | 156 (58%)       | 0                     |
| **or over 0.46, 0.20 clear** | 187 (70%)       | 0                     |
| or over 0.46 and 0.15 clear  | 217 (81%)       | 0                     |
| or over 0.40 and 0.20 clear  | 195 (72%)       | 0                     |

A clip's cosine with the saved soundbite: least 0.31, a quarter under
0.48, median 0.54, a quarter over 0.60. So across recordings half of a
soundbite's clips are under 0.55 with the same man's other soundbite, and
the second test is what names them: of the 100 clips from 0.46 to 0.55,
63 are 0.20 clear of the next person. Heard whole, as the rule hears a
speaker (the votes, or the one clip), 56 of the 70 pairs are named, none
as someone else. One of the nine saves poorly: saved, it names one of
the eight others, and heard, it is named from five of them.

Soundbites of people who are not saved, against all 65: 24 speakers (a
House speaker, a prime minister, cabinet secretaries, candidates, a
senator, reporters), 114 clips. None is named under any row above. The
nearest are at 0.45 (0.01 and 0.09 clear), and the clearest 0.18 at 0.42:
the cutoff the first test's listening put between 0.45 and 0.49 is what
holds them, and no stranger here is both near and clear. Two other saved
people's soundbites from recordings they were not saved in: a former
secretary of state, 7 clips at 0.56 to 0.71, each 0.30 or more clear,
and a chief executive, 4 clips in two recordings at 0.52 to 0.64, 3 named
(the fourth is 0.15 clear).

Three more soundbites are the president's by their words and nothing like
the other nine by voice (0.1 and under with each; 0.43 at most with
anyone): an impression, another speaker, or the model failing. They are
counted with the strangers and wait to be listened to.

The rule stays as it is. 0.15 in place of 0.20 names 30 clips more here
and no stranger, and in the 1,541-clip test one stranger more (5 for 4).

## The one-clip rule in three steps (2026-12-05)

The row not taken on 12-04, a third step between the two, is taken here.
What decided it is each part of the rule measured by itself: the clips it
names that no part before it does, on the three tests above.

The 1,541 clips against the 65 saved people, and with the clip's own
person not saved:

| a clip alone is named when       | names its person | someone else | named with its person not saved |
| -------------------------------- | ---------------- | ------------ | ------------------------------- |
| over 0.55                        | 1,263            | 1            | 1                               |
| 0.46 to 0.55, and 0.20 clear     | 48               | 0            | 3                               |
| 0.50 to 0.55, 0.15 to 0.20 clear | 66               | 0            | 0                               |
| 0.46 to 0.50, 0.15 to 0.20 clear | 16               | 0            | 1                               |

The third row is the step: 4.3% of the clips (3.1% to 5.6% with the 214
speakers resampled), and the fourth what a margin of 0.15 all the way down
would add to it. With fewer people saved, 300 draws a size, the share of
the known people's clips each part names, and of the strangers':

| people saved | 0.46 to 0.55, 0.20 clear | 0.50 to 0.55, 0.15 to 0.20 | 0.46 to 0.50, 0.15 to 0.20 |
| ------------ | ------------------------ | -------------------------- | -------------------------- |
| 2            | 16.82% and 0.031%        | 0.31% and none             | 0.22% and 0.002%           |
| 5            | 9.33% and 0.045%         | 0.53% and 0.003%           | 0.32% and 0.012%           |
| 14           | 8.41% and 0.093%         | 1.89% and 0.015%           | 1.01% and 0.043%           |
| 30           | 5.93% and 0.105%         | 3.25% and 0.025%           | 1.19% and 0.110%           |

Were a known person's clip and a stranger's as common as each other, then
of 5 to 30 people saved the step's names would be right 129 to 204 times
for one that is a stranger's (two clips of the 1,541 are ever the
stranger, and of 2 saved none is), the second part's 56 to 206 times, and
the last column's 11 to 27 times. So the step's names are as good as
those the rule already gave, and the last column's 5 to 12 times worse
than the step's: the step is taken and the last column is not. What the step
is for is a store that has grown: the next person comes nearer as people
are saved, and fewer clips are 0.20 clear of them.

The soundbites, 280 clips of saved people's (the president's 269 and the
two others' 11) and the strangers' 114: over 0.55 names 134, the second
part 63, the step 9 and the last column 22, none as someone else, and no
stranger under any, since no stranger's clip there is over 0.45. They
cannot tell the margins apart.

The rule whole, on the same tests (the middle columns 40 draws of 14):

| a clip alone is named when                  | 65 saved: right, strangers | 14 saved: right, strangers' clips | soundbites |
| ------------------------------------------- | -------------------------- | --------------------------------- | ---------- |
| over 0.55                                   | 82.0%, 1                   | 81.7%, 0.02%                      | 48%        |
| or over 0.46 and 0.20 clear (12-04)         | 85.1%, 4                   | 90.2%, 0.12%                      | 70%        |
| **or over 0.50 and 0.15, or 0.46 and 0.20** | 89.4%, 4                   | 92.5%, 0.14%                      | 74%        |
| or over 0.46 and 0.15 clear                 | 90.4%, 5                   | 93.6%, 0.20%                      | 81%        |

`PK_VOICE_NEAR` and `PK_VOICE_NEAR_CLEAR` are the step. `pk_voice_name`
itself, given each of the 1,541 clips alone, names 1,377 right, 1 as
someone else and 4 with its person not saved: the first table's sums.

## The network's size (2026-12-06)

The rule above was chosen on ReDimNet2 B2. PalabraAI's release has seven
sizes, B0 to B6, trained alike, and the tests above were run again with
each: all seven in upstream PyTorch at float32, and B1 to B4 as
`pktito-tools convert` writes them at int8, embedded by piquito-c (the
converter refuses B0, B5 and B6, whose layouts the engine does not run).
The clips, who each is and which clip is saved for a person are the same
for every size, and so is the rule: its cutoffs are not moved.

`pk_voice_name` given each of the 1,541 clips alone against the 65 saved
people, the same clips with the speakers in halves 200 ways (the single
cutoff and margin that name the most of one half with at most 2 of its
clips named falsely, used on the other), and the 280 clips of saved
people's soundbites:

| int8, in pktito | names its person | someone else | named with its person not saved | the other half | soundbites |
| --------------- | ---------------- | ------------ | ------------------------------- | -------------- | ---------- |
| B1              | 1,422 (92.3%)    | 1            | 17                              | 87.4% ± 7      | 198        |
| B2              | 1,377 (89.4%)    | 1            | 4                               | 88.2% ± 8      | 206        |
| B3              | 1,427 (92.6%)    | 1            | 6                               | 91.2% ± 6      | 224        |
| **B4**          | 1,450 (94.1%)    | 1            | 4                               | 96.2% ± 3      | 231        |

B4 names 73 clips more than B2 and no one falsely that B2 does not. B3's
50 are inside the spread between halves and it names two strangers more.
B1 names 17 strangers. At float32 B4 names 1,449, 1 and 4: int8 costs it
nothing here, as it cost B2 nothing.

What a larger network changes is a person's own clips. A clip's cosine
with its own person's saved clip, and with the nearest saved person when
its own is not saved:

|     | its own person: lowest 5%, median | a stranger: 99%, the most |
| --- | --------------------------------- | ------------------------- |
| B2  | 0.47, 0.66                        | 0.46, 0.67                |
| B4  | 0.52, 0.68                        | 0.47, 0.72                |

Strangers stay where they were, so the cutoffs stay: B4's best single
cutoff is 0.51 where B2's is 0.50. With the three steps each 0.04 lower
B2 names 1,426 right and 9 strangers, fewer than B4 as it is and more
strangers; with them 0.04 higher B4 names 1,396 right, 1 as someone else
and 1 stranger, which is what a store that wants fewer false names could
take instead. The one stranger nearest of all is nearer in B4 (0.72 for
0.67), and a rule that may name no one falsely names fewer with it.

A speaker with two clips or more, named by the vote: 183 to 186 of the
187 returning speakers at every size from B0 to B6, none as someone else.
Size changes nothing there.

At float32 the larger two: B5 names 1,458 clips alone, 1 and 4, and B6
1,469, 1 and 2; on the other half B5 has 96.3% and B6 94.1%; of the
soundbites B5 names 175, fewer than B2, and B6 245. Neither is ahead of
B4 on all three, and the engine runs neither.

What B4 costs, one clip of 4 s, best of 20 (`piquito-c bench`), and the
most memory of `piquito-c embed` on the M4 Pro:

|     | file   | memory | M4 Pro, 8 threads | Galaxy S24, 6 | Pi 5, 4  |
| --- | ------ | ------ | ----------------- | ------------- | -------- |
| B2  | 5.7 MB | 71 MB  | 9.3 ms            | 26.3 ms       | 176.7 ms |
| B4  | 8.5 MB | 137 MB | 18.7 ms           | 106.3 ms      | 458.0 ms |

A recording's speakers were at most eight clips each (the app's), so its
most was 64 clips: 1.2 s on the M4 Pro, 6.8 s on the S24 and 29 s on the
Pi 5; three since 2026-12-07 (below). B4 is the embedder. Its embeddings are not B2's, and what saves
embeddings saves the model's name beside them (`pk_model_name`).

Not in the tests: two shows supply almost every speaker; a telephone, a
language other than English and a far room are not there. The first
comparison of the sizes, two saved hosts over 215 tracks with each size
at a cutoff of its own, named the same hosts at every size, and B4 one
stranger where B2 named none.

## Three clips a speaker (2026-12-07)

A speaker was heard in eight clips at most; the test says three do as
well. With B4 at the shipped cutoffs, each track of the test cut to its
first k clips (the 187 returning speakers, 65 people saved from one clip
each):

| clips a speaker | named right | named wrong | not named | others named (of 99) |
| --------------- | ----------- | ----------- | --------- | -------------------- |
| 1               | 175         | 1           | 11        | 3                    |
| 2               | 180         | 0           | 7         | 3                    |
| 3               | 186         | 0           | 1         | 5                    |
| 4               | 185         | 0           | 2         | 5                    |
| 5 to 8          | 186         | 0           | 1         | 5                    |

Three spread as `pk_voice_clips` spreads them (the candidates at
floor(t c / 3)) name the same: 186, 0 and 1, the 27 speakers Peter heard
as the same person all named and 1 of the 4 he heard as someone else, at
3, 4 and 8 alike; three at random (100 draws) 185.7 and 0.0. The 169
speakers with little speech, filled to three pieces in place of eight:
20 of the 21 known to be a saved person named, none wrongly, as with
eight; one speaker no one has said is anyone, named with eight, is not
with three. 21 of the clips three take have no embedding in the test (a
window spread differently) and their speakers were scored on fewer.

So the app takes three: a recording of eight speakers is 24 clips, not
64: 0.45 s on the M4 Pro, 2.6 s on the Galaxy S24 and 11 s on the Pi 5
(B4, the clip times above).
