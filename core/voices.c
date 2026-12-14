/* Voices across recordings: which saved person, if any, a recording's
 * speaker is, from speaker embeddings (core/embed.c).
 *
 * A speaker is heard in a few clean clips: 4 s of their speech, from a
 * stretch of at least 4.5 s that no other voice overlaps, 0.25 s past its
 * start (the diarizer's edges are where a turn's first word is lost or the
 * last speaker's breath is in it). A saved person has a profile, one clip
 * of theirs, or several: one more from each recording where the rule did
 * not know them and the user said who it was (another room, another
 * microphone, an ad they read). Each clip of the speaker votes for the
 * person whose profile is nearest, when it is near enough and clearly
 * nearer than anyone else's; the speaker takes a name that at least two
 * clips and more than half of them voted for. One loud clip or an even
 * split names no one, and naming no one is always the safe answer: the
 * person is asked. A speaker heard in one clip has one vote, and it
 * counts only when nearer still (PK_VOICE_ALONE) or well clear of
 * everyone else (PK_VOICE_NEAR_CLEAR, PK_VOICE_CLEAR).
 *
 * The clip length, the margin and the votes come from the research that
 * chose the model; the cutoff from a test with many saved people
 * (docs/VOICES.md, 2026-11-25): 106 episodes of two podcasts, 65 people
 * each saved from one clip of the first episode they speak in, every other
 * speaker named or not. Peter listened to each of the 33 speakers named
 * against their label: the 4 he heard as someone else scored 0.41-0.45,
 * the 27 he heard as the same person 0.49-0.76. The cutoff is the middle
 * of that gap; with it, 185 of the 187 returning speakers were named, and
 * none wrongly. Several profiles a person are from the same test gone
 * through as the app is used (docs/VOICES.md, 2026-12-04).
 *
 * A speaker with little speech has few such clips or none: one stretch,
 * however long, is one clip, and a stretch under 4.5 s is none. One with
 * fewer than three is heard in more of what they said (pk_voice_pieces):
 * 4 s windows back to back through each clean piece of their speech, and
 * the shorter pieces put end to end. Of the same test's 200 speakers with
 * fewer than three clips, 62 had two and 143 have two or more with these;
 * of the 22 known to be a saved person 15 were named and now 20, none
 * wrongly either way, and all 18 the rule had named kept their names
 * (docs/VOICES.md, "Speakers with little speech"). */
#include "piquito.h"

#include <math.h>
#include <string.h>

/* At 16 kHz, the diarizer's rate (pk_spk_seg is in its samples). */
#define CLIP   (4 * 16000)
#define INTO   (16000 / 4)
#define LEAST  (CLIP + 2 * INTO)
/* The clips under which a speaker is heard in windows and pooled pieces,
 * and the shortest clean piece pooled: 1.5 s, 1 s of it used. */
#define FEW    3
#define POOL   (3 * 16000 / 2)

/* The rule's clips, as starts or, where starts is NULL, as pieces. */
static size_t rule_clips(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, int64_t *starts,
                         pk_voice_piece *out) {
    /* The candidates first, in order; then, if there are more than max,
     * max of them spread evenly over the recording. Two passes keep this
     * from needing memory of its own. */
    size_t c = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t k = 0, taken = 0;
        for (size_t i = 0; i < n; i++) {
            if (s[i].speaker != speaker || s[i].end - s[i].start < LEAST)
                continue;
            int64_t a = s[i].start + INTO, b = a + CLIP;
            int     clean = 1;
            for (size_t j = 0; j < n && clean; j++)
                if (s[j].speaker != speaker && s[j].start < b && s[j].end > a)
                    clean = 0;
            if (!clean)
                continue;
            if (pass == 1 && (c <= max || (taken < max && k == taken * c / max))) {
                if (starts)
                    starts[taken] = a;
                else
                    out[taken] = (pk_voice_piece){a, CLIP, (int32_t)taken};
                taken++;
            }
            c += pass == 0;
            k++;
        }
        if (pass == 1)
            return taken;
    }
    return 0;
}

size_t pk_voice_clips(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, int64_t *starts) {
    return rule_clips(s, n, speaker, max, starts, NULL);
}

/* The speaker's next clean piece, a stretch of theirs less every other
 * speaker's stretches, in order: [*a, *b), from the place (*i, *at) keeps
 * (stretch *i, read from *at; start with *i = 0 and *at = -1). 0 when
 * there are no more. No memory: each piece looks through the stretches
 * for the next of anyone else's over what is left of this one. */
static int next_piece(const pk_spk_seg *s, size_t n, int32_t speaker, size_t *i, int64_t *at, int64_t *a,
                      int64_t *b) {
    for (; *i < n; ++*i, *at = -1) {
        if (s[*i].speaker != speaker)
            continue;
        if (*at < 0)
            *at = s[*i].start;
        while (*at < s[*i].end) {
            int64_t c = -1, d = 0;
            for (size_t j = 0; j < n; j++)
                if (s[j].speaker != speaker && s[j].start < s[*i].end && s[j].end > *at &&
                    (c < 0 || s[j].start < c))
                    c = s[j].start, d = s[j].end;
            *a = *at;
            if (c < 0) {
                *b = s[*i].end;
                ++*i, *at = -1;
                return 1;
            }
            *at = d > *at ? d : *at;
            if (c > *a) {
                *b = c;
                return 1;
            }
        }
    }
    return 0;
}

size_t pk_voice_pieces(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, pk_voice_piece *out,
                       size_t *pieces) {
    size_t  clips = 0, np = 0, i;
    int64_t at, a, b, few[FEW];
    /* The rule's clips where there are FEW or more: every speaker the
     * rule was measured on but those it rarely named. */
    if (rule_clips(s, n, speaker, FEW, few, NULL) >= FEW)
        return *pieces = rule_clips(s, n, speaker, max, NULL, out);
    /* Windows: how many there are, then max of them, spread as the
     * rule's clips are. */
    size_t c = 0, k = 0;
    for (i = 0, at = -1; next_piece(s, n, speaker, &i, &at, &a, &b);)
        if (b - a >= LEAST)
            c += (size_t)((b - a - 2 * INTO) / CLIP);
    for (i = 0, at = -1; next_piece(s, n, speaker, &i, &at, &a, &b);) {
        if (b - a < LEAST)
            continue;
        for (int64_t w = a + INTO; w + CLIP <= b - INTO; w += CLIP, k++)
            if (c <= max || (clips < max && k == clips * c / max))
                out[np++] = (pk_voice_piece){w, CLIP, (int32_t)clips}, clips++;
    }
    /* Pooled: the short pieces end to end, a clip each 4 s of them; the
     * pieces of a clip not filled are let go. */
    size_t  whole = np;
    int64_t have = 0;
    for (i = 0, at = -1; clips < max && next_piece(s, n, speaker, &i, &at, &a, &b);) {
        if (b - a < POOL || b - a >= LEAST)
            continue;
        for (int64_t p = a + INTO, q = b - INTO; p < q && clips < max;) {
            int64_t take = q - p < CLIP - have ? q - p : CLIP - have;
            out[np++] = (pk_voice_piece){p, (int32_t)take, (int32_t)clips};
            have += take, p += take;
            if (have == CLIP)
                clips++, whole = np, have = 0;
        }
    }
    *pieces = whole;
    return clips;
}

void pk_voice_profile(const float *clips, size_t n, int dim, float *out) {
    memset(out, 0, (size_t)dim * sizeof *out);
    for (size_t i = 0; i < n; i++)
        for (int d = 0; d < dim; d++)
            out[d] += clips[i * (size_t)dim + d];
    double len = 0;
    for (int d = 0; d < dim; d++)
        len += (double)out[d] * out[d];
    if (len > 0)
        for (int d = 0; d < dim; d++)
            out[d] = (float)(out[d] / sqrt(len));
}

static double cosine(const float *a, const float *b, int dim) {
    double s = 0;
    for (int d = 0; d < dim; d++)
        s += (double)a[d] * b[d];
    return s;
}

/* The clip to save a speaker by: the first that is their voice, which is
 * the first unless a stretch the diarizer gave them opens on someone
 * else's line. Their voice: over the cutoff with at least half of their
 * other clips, the vote a clip must win to count for a name. Of 274 tracks
 * of known people in the test it is the first clip in 266, the second in
 * 7 and none in 1 (the first, then); saved by their first clip whatever it
 * was, one guest's was the host introducing him, and hosts were named as
 * that guest 20 times in 30 orders of the episodes, and never with this
 * (docs/VOICES.md, 2026-12-04, the first clip that is theirs). */
size_t pk_voice_first(const float *clips, size_t n, int dim) {
    for (size_t i = 0; i < n; i++) {
        size_t near = 0;
        for (size_t j = 0; j < n; j++)
            near += j != i && cosine(clips + i * (size_t)dim, clips + j * (size_t)dim, dim) > PK_VOICE_CUTOFF;
        if (near * 2 + 1 >= n)
            return i;
    }
    return 0;
}

/* Whom clip x votes for: the person of the nearest profile, if it is over
 * the cutoff and the margin ahead of the nearest profile of anyone else
 * (or no one else is saved); -1 for no vote. A person's other profiles are
 * not runners-up: their second voice is near their first, and with the
 * margin against the next profile whoever's it is, people given five
 * voices had 0 of 166 returning speakers named, where this names all 166
 * (docs/VOICES.md, 2026-12-04, the rule as it was). With a profile a
 * person this is the next profile, as the cutoff's test had it.
 *
 * One pass: best is the nearest profile so far and who its person, other
 * the nearest so far of anyone but who. When the nearest changes hands,
 * the old best was nearer than all the rest and is not the new person's,
 * so it is the new other. */
static int32_t vote(const float *x, const float *profiles, const int32_t *person, size_t n, int dim,
                    double cutoff, double margin) {
    double  best = -2, other = -1;
    int32_t who = -1;
    for (size_t p = 0; p < n; p++) {
        double c = cosine(x, profiles + p * (size_t)dim, dim);
        if (p && person[p] == who) {
            best = c > best ? c : best;
        } else if (c > best) {
            other = p ? best : other, best = c, who = person[p];
        } else if (c > other) {
            other = c;
        }
    }
    return best > cutoff && best - other >= margin ? who : -1;
}

int32_t pk_voice_name(const float *clips, size_t n, const float *profiles, const int32_t *person,
                      size_t n_profiles, int dim) {
    if (n == 0 || n_profiles == 0)
        return -1;
    /* One clip is all a speaker of a few seconds has, a soundbite of 6 s:
     * it names them alone at a higher cutoff, or at the rule's when no
     * one else is near. Each of the test's 1,541 clips of known speakers
     * taken alone: at the rule's cutoff and margin 15 name a stranger; at
     * PK_VOICE_ALONE one does, a host's stretch that is another person's
     * voice, and 82.0% name their person; with the clips PK_VOICE_CLEAR
     * ahead of the next person as well, 4 do, all as one person whose
     * voice a host's is like, and 85.1% name theirs. A wrong name in 400
     * for a soundbite named in a recording more (docs/VOICES.md, "One
     * clip"; a clip of 0.49 with the next person at 0.26 was the case).
     * With few people saved the next person is far, and the second test
     * is the rule's cutoff alone: of 14 saved, a stranger's clip is named
     * 1 time in 1,000, of 30, 1.7 (the same section).
     *
     * Between the two, a clip over PK_VOICE_NEAR needs to be less clear,
     * PK_VOICE_NEAR_CLEAR: 66 clips more name their person (89.4%) and
     * no stranger more is named, and of 5 to 30 people saved the names
     * this step adds are a stranger's no more often than those of the
     * step under it (129 to 204 right for one stranger's, 56 to 206
     * there). It is the many saved who need it: of 2 it adds 0.3% of
     * clips, of 30, 3.3%, as the next person comes nearer. The same
     * margin down to the rule's cutoff is not taken: the names it adds
     * are a stranger's 5 to 12 times as often (docs/VOICES.md, "The
     * one-clip rule in three steps"). */
    if (n == 1) {
        static const double step[3][2] = { { PK_VOICE_ALONE, PK_VOICE_MARGIN },
                                           { PK_VOICE_NEAR, PK_VOICE_NEAR_CLEAR },
                                           { PK_VOICE_CUTOFF, PK_VOICE_CLEAR } };
        for (int s = 0; s < 3; s++) {
            int32_t who = vote(clips, profiles, person, n_profiles, dim, step[s][0], step[s][1]);
            if (who >= 0)
                return who;
        }
        return -1;
    }
    /* A name needs more than half the clips' votes, so it is the majority
     * vote if there is one (Boyer and Moore's: the one candidate left when
     * each vote cancels a different one), counted again to see that it is.
     * No memory, and each clip compared with the profiles twice. */
    int32_t cand = -1;
    size_t  lead = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t v = vote(clips + i * (size_t)dim, profiles, person, n_profiles, dim, PK_VOICE_CUTOFF,
                         PK_VOICE_MARGIN);
        if (lead == 0)
            cand = v, lead = 1;
        else
            lead += v == cand ? 1 : (size_t)-1;
    }
    if (cand < 0)
        return -1;
    size_t votes = 0;
    for (size_t i = 0; i < n; i++)
        votes += vote(clips + i * (size_t)dim, profiles, person, n_profiles, dim, PK_VOICE_CUTOFF,
                         PK_VOICE_MARGIN) == cand;
    return votes >= 2 && votes * 2 > n ? cand : -1;
}
