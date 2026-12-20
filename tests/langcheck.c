/* langcheck: core/language.c on texts whose language is known.
 *
 *   tests/langcheck                   the fixtures: exit 0 if every one holds
 *   tests/langcheck --scripts T.tsv   the languages told by their writing:
 *                                     for each code of the file's lines
 *                                     (code, tab, text), how many of its
 *                                     texts are called each
 *   tests/langcheck --eval HELD.tsv   the measurement: each language's
 *                                     held-out transcripts as texts of 5 to
 *                                     200 words, every word weighted and not
 *   tests/langcheck --guess T.tsv [K] pk_language_guess on each code's lines
 *                                     (code, tab, text), each a text, or run
 *                                     together and cut into texts of K words:
 *                                     how many are called each language
 *
 * HELD.tsv is tools/langwords.py --lines: a language's code, a tab and a
 * transcript a line, from transcripts the table was not counted in. A
 * language's lines are run together in order and cut into texts of K words;
 * each text is right, wrong, or no answer. English's precision is the share
 * of texts called English that are, its recall the share of English texts
 * called English: what turning on the English rules rests on.
 *
 * It includes core/language.c, for its parts that are static. */
#include "language.c"

#include <stdio.h>
#include <stdlib.h>

static int fails;

/* The next word of *s, between any of the characters of sep, ended in place,
 * or NULL at the end: strtok's split without its hidden state, which
 * Android's C library marks deprecated (a warning in every make adb). */
static char *word(char **s, const char *sep) {
    char *w = *s + strspn(*s, sep);
    if (!*w)
        return NULL;
    char *e = w + strcspn(w, sep);
    *s = *e ? e + 1 : e;
    *e = '\0';
    return w;
}

static const char *guess(const char *text) {
    static char buf[4096];
    pk_tword w[512];
    size_t n = 0;
    snprintf(buf, sizeof buf, "%s", text);
    char *p = buf;
    for (char *t; n < 512 && (t = word(&p, " "));)
        w[n++] = (pk_tword){ t, 0, 0 };
    return pk_language_guess(w, n);
}

static void expect(const char *text, const char *want) {
    const char *got = guess(text);
    if (!(got == want || (got && want && !strcmp(got, want)))) {
        fails++;
        printf("langcheck: FAIL \"%.40s...\": %s, not %s\n", text, got ? got : "none", want ? want : "none");
    }
}

/* text is called anything but not */
static void expect_not(const char *text, const char *not) {
    const char *got = guess(text);
    if (got && !strcmp(got, not)) {
        fails++;
        printf("langcheck: FAIL \"%.40s...\": %s\n", text, got);
    }
}

static void fixtures(void) {
    expect("And says, how do I get to Dublin? I think about normative questions all the time, "
           "and what we owe to each other.", "en");
    expect("Der Hund lief über die Straße, und die Kinder sahen ihm nach, als er im Park verschwand.", "de");
    expect("El perro cruzó la calle y los niños lo miraron hasta que desapareció en el parque de la ciudad.", "es");
    expect("Le chien a traversé la rue et les enfants l'ont regardé jusqu'à ce qu'il disparaisse dans le parc.", "fr");
    /* Russian's commonest words are Ukrainian's and Bulgarian's too: one
     * sentence of them is no answer, two are Russian */
    expect("Собака перебежала улицу, и дети смотрели ей вслед, пока она не исчезла в парке.", NULL);
    expect("Собака перебежала улицу, и дети смотрели ей вслед, пока она не исчезла в парке. Потом они "
           "вернулись домой, потому что уже было поздно, и мама ждала их к ужину.", "ru");
    expect("THE DOG RAN ACROSS THE STREET AND THE CHILDREN WATCHED IT UNTIL IT WAS GONE INTO THE PARK.", "en");
    expect("So I think.", NULL);                                /* too few words */
    /* told by their writing: a word a character or a few, as Cohere's are */
    expect("多 く の 場 合、 海 外 の ギ ャ ップ イ ヤ ー コ ース に 入 学 する", "ja");
    expect("报 告 总 告 称, 没有 人 能 保 证 目 前 在 伊 拉 克", "zh");
    expect("이제 과학적 데이터가 거대한 규모의 이 탄소 경제는 지난", "ko");
    expect("\xD9\x87\xD8\xB0\xD8\xA7 \xD8\xA7\xD9\x84\xD9\x83\xD8\xAA\xD8\xA7\xD8\xA8 "
           "\xD8\xA7\xD9\x84\xD8\xAC\xD8\xAF\xD9\x8A\xD8\xAF", "ar");
    expect("Tôi biết rằng những người này đã đến đây từ rất lâu rồi và họ không muốn về.", "vi");
    expect("今 日", NULL);                                      /* too few letters */
    expect("Tokyo 2020 was held in 2021, and 東京 was its host city, as everyone there knew.", "en");
    expect("", NULL);
    /* GigaAM's: Armenian and Georgian by their writing, the nine by their letters */
    expect("Հայաստանը գտնվում է Հարավային Կովկասում, և նրա մայրաքաղաքը Երևանն է։", "hy");
    expect("საქართველო მდებარეობს კავკასიაში და მისი დედაქალაქი თბილისია.", "ka");
    expect("Қазақстан Орталық Азиядағы ең үлкен мемлекет, оның астанасы Астана қаласы, ал ең ірі қаласы Алматы.",
           "kk");
    /* ң and ө are Kazakh's, Tatar's and Bashkir's too: Kyrgyz writes the fewest letters */
    expect("Кыргызстан Борбордук Азиядагы тоолуу өлкө, анын борбору Бишкек шаары жана калкы көп эмес.", "ky");
    expect("Татарстан Идел буенда урнашкан җөмһүрият, аның башкаласы Казан шәһәре, анда бик күп кеше яши.", "tt");
    expect("Башҡортостан Урал тауҙарының көньяғында урынлашҡан, уның баш ҡалаһы Өфө ҡалаһы.", "ba");
    expect("Тоҷикистон дар Осиёи Марказӣ ҷойгир аст ва пойтахти он шаҳри Душанбе мебошад, ки дар он одамони "
           "зиёд зиндагӣ мекунанд.", "tg");
    expect("Беларусь знаходзіцца ў цэнтры Еўропы, і яе сталіца Мінск з'яўляецца самым вялікім горадам краіны.",
           "be");
    expect("Azərbaycan Cənubi Qafqazda yerləşən bir ölkədir və onun paytaxtı Bakı şəhəridir, burada çoxlu insan "
           "yaşayır.", "az");
    expect("Türkmenistan Merkezi Aziýada ýerleşýän döwlet bolup, onuň paýtagty Aşgabat şäheri hasaplanýar we ol "
           "ýerde köp adam ýaşaýar.", "tk");
    expect("O'zbekiston Markaziy Osiyoda joylashgan davlat bo'lib, uning poytaxti Toshkent shahri hisoblanadi va u "
           "yerda ko'p odam yashaydi.", "uz");
    /* and not where the 25 write some of their letters: Ukrainian's і without
     * ў ы э, Turkish without ə, Slovak's ý, English's dog's */
    expect_not("увагу на попередження про небезпеку. Загалом, це не більше ніж", "be");
    expect_not("Türkiye'nin başkenti Ankara'dır ve en kalabalık şehri İstanbul'dur, burada milyonlarca insan "
               "yaşıyor.", "az");
    expect_not("je taktiež východiskom pre výstup na sopku Nyiragongo a jedným", "tk");
    expect("The dog's bowl and the frog's pond were by the log's end, so the dog's owner went there.", "en");
    /* nor in English with two Kyrgyz words, a twentieth: its ASCII words
     * are letters the Russian-script alphabets do not write */
    expect("We spent the whole week walking through the mountains near the border, and every evening the guide "
           "told us stories about the old villages, the long winters and the people who still live there, and "
           "then he said өлкө көп.", "en");
    /* folding and punctuation: "Über" is "über", "«die»" is "die" */
    char buf[WORD_MAX];
    if (!normal("\xC2\xAB" "Die" "\xC2\xBB,", buf) || strcmp(buf, "die") || !normal("\xC3\x9C" "ber", buf) ||
        strcmp(buf, "\xC3\xBC" "ber") || !normal("\xD0\x9E\xD0\xBD\xD0\xB8", buf) || strcmp(buf, "\xD0\xBE\xD0\xBD\xD0\xB8") ||
        normal("...", buf)) {
        fails++;
        printf("langcheck: FAIL normalizing a word\n");
    }
    /* the table is sorted, as the search needs, and every word normalized */
    for (size_t i = 1; i < sizeof PK_LANG_WORDS / sizeof *PK_LANG_WORDS; i++)
        if (strcmp(PK_LANG_WORDS[i - 1].w, PK_LANG_WORDS[i].w) >= 0) {
            fails++;
            printf("langcheck: FAIL the table is not in order at %s\n", PK_LANG_WORDS[i].w);
            break;
        }
}

/* ------------------------------------------------------------- --eval --- */

typedef struct { char code[3]; char **words; size_t n, cap; } lang_text;

/* a copy of s (strdup is POSIX's, not C11's) */
static char *copy(const char *s) {
    size_t n = strlen(s) + 1;
    char *c = malloc(n);
    if (!c) exit(2);
    return memcpy(c, s, n);
}

static void eval(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    lang_text langs[LANG_N] = { 0 };
    char line[16384];
    while (fgets(line, sizeof line, f)) {
        char *tab = strchr(line, '\t');
        if (!tab || tab - line != 2)
            continue;
        size_t l = 0;
        while (l < LANG_N && strncmp(PK_LANG_CODES[l], line, 2)) l++;
        if (l == LANG_N)
            continue;
        lang_text *t = &langs[l];
        memcpy(t->code, line, 2);
        char *p = tab + 1;
        for (char *w; (w = word(&p, " \n\r"));) {
            if (t->n == t->cap && !(t->words = realloc(t->words, (t->cap = t->cap ? 2 * t->cap : 4096) * sizeof *t->words)))
                exit(2);
            t->words[t->n++] = copy(w);
        }
    }
    fclose(f);
    static const size_t K[] = { 5, 10, 20, 50, 100, 200 };
    printf("words  weights   texts  right  wrong  none   English: precision recall\n");
    for (size_t k = 0; k < sizeof K / sizeof *K; k++)
        for (int weighted = 1; weighted >= 0; weighted--) {
            long right = 0, wrong = 0, none = 0, total = 0, en_said = 0, en_right = 0, en_texts = 0;
            long confused[LANG_N][LANG_N] = { { 0 } };
            pk_tword *w = malloc(K[k] * sizeof *w);
            for (size_t l = 0; l < LANG_N; l++)
                for (size_t at = 0; at + K[k] <= langs[l].n; at += K[k]) {
                    for (size_t i = 0; i < K[k]; i++) w[i] = (pk_tword){ langs[l].words[at + i], 0, 0 };
                    int64_t score[LANG_N];
                    int g = winner(score, scores(w, K[k], weighted, score), LANG_MARGIN);
                    total++;
                    en_texts += l == 5;
                    if (g < 0) none++;
                    else if ((size_t)g == l) right++;
                    else { wrong++; confused[l][g]++; }
                    if (g == 5) { en_said++; en_right += l == 5; }
                }
            free(w);
            printf("%5zu  %-8s %6ld  %5.1f%% %5.2f%% %5.1f%%  %8.2f%% %6.1f%%", K[k], weighted ? "idf" : "flat", total,
                   100.0 * right / total, 100.0 * wrong / total, 100.0 * none / total,
                   en_said ? 100.0 * en_right / en_said : 100.0, en_texts ? 100.0 * en_right / en_texts : 0.0);
            /* the commonest confusions */
            for (int top = 0; top < 3; top++) {
                long most = 0; size_t a = 0, b = 0;
                for (size_t i = 0; i < LANG_N; i++)
                    for (size_t j = 0; j < LANG_N; j++)
                        if (confused[i][j] > most) most = confused[i][j], a = i, b = j;
                if (!most) break;
                printf("  %s->%s %ld", PK_LANG_CODES[a], PK_LANG_CODES[b], most);
                confused[a][b] = 0;
            }
            putchar('\n');
        }
}

/* --scripts FILE: a line is a language's code, a tab and a text; for each
 * code, how many of its texts by_script calls each language, or none */
static void scripts(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    static const char *SAID[] = { "ar", "ja", "ko", "vi", "zh", "none" };
    struct { char code[3]; long said[6]; } t[64] = { 0 };
    size_t nt = 0;
    char line[16384];
    while (fgets(line, sizeof line, f)) {
        char *tab = strchr(line, '\t');
        if (!tab || tab - line != 2)
            continue;
        size_t l = 0, n = 0, k = 0;
        while (l < nt && strncmp(t[l].code, line, 2)) l++;
        if (l == 64)
            continue;
        if (l == nt)
            memcpy(t[nt++].code, line, 2);
        pk_tword w[1024];
        char *p = tab + 1;
        for (char *x; n < 1024 && (x = word(&p, " \n\r"));)
            w[n++] = (pk_tword){ x, 0, 0, 0, 0 };
        const char *got = by_script(w, n);
        while (k < 5 && (!got || strcmp(got, SAID[k]))) k++;
        t[l].said[k]++;
    }
    fclose(f);
    printf("texts of    ar     ja     ko     vi     zh   none\n");
    for (size_t l = 0; l < nt; l++)
        printf("%s      %6ld %6ld %6ld %6ld %6ld %6ld\n", t[l].code, t[l].said[0], t[l].said[1], t[l].said[2],
               t[l].said[3], t[l].said[4], t[l].said[5]);
}

/* --guess FILE [K]: for each code, how many of its texts pk_language_guess
 * calls each language, or none; a text a line, or K words of its lines
 * run together */
static void guesses(const char *path, size_t k) {
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(2); }
    enum { CODES = 64 };
    struct { char code[3]; char **words; size_t n, cap; long texts, none, right, said[CODES]; } t[CODES] = { 0 };
    char said[CODES][3] = { { 0 } };
    size_t nt = 0, ns = 0;
    char line[16384];
    pk_tword *w = malloc((k ? k : 2048) * sizeof *w);
    if (!w) exit(2);
    while (fgets(line, sizeof line, f)) {
        char *tab = strchr(line, '\t');
        if (!tab || tab - line != 2)
            continue;
        size_t l = 0, n = 0;
        while (l < nt && strncmp(t[l].code, line, 2)) l++;
        if (l == CODES)
            continue;
        if (l == nt)
            memcpy(t[nt++].code, line, 2);
        char *p = tab + 1;
        for (char *x; (x = word(&p, " \n\r"));) {
            if (k) {
                if (t[l].n == t[l].cap && !(t[l].words = realloc(t[l].words, (t[l].cap = t[l].cap ? 2 * t[l].cap : 4096) * sizeof *t[l].words)))
                    exit(2);
                t[l].words[t[l].n++] = copy(x);
            } else if (n < 2048)
                w[n++] = (pk_tword){ x, 0, 0, 0, 0 };
        }
        if (k)
            continue;
        const char *got = pk_language_guess(w, n);
        t[l].texts++;
        if (!got) { t[l].none++; continue; }
        size_t g = 0;
        while (g < ns && strcmp(said[g], got)) g++;
        if (g == CODES) continue;
        if (g == ns) memcpy(said[ns++], got, 2);
        t[l].said[g]++;
    }
    fclose(f);
    for (size_t l = 0; k && l < nt; l++) {
        for (size_t at = 0; at + k <= t[l].n; at += k) {
            for (size_t i = 0; i < k; i++) w[i] = (pk_tword){ t[l].words[at + i], 0, 0, 0, 0 };
            const char *got = pk_language_guess(w, k);
            t[l].texts++;
            if (!got) { t[l].none++; continue; }
            size_t g = 0;
            while (g < ns && strcmp(said[g], got)) g++;
            if (g == CODES) continue;
            if (g == ns) memcpy(said[ns++], got, 2);
            t[l].said[g]++;
        }
        for (size_t i = 0; i < t[l].n; i++) free(t[l].words[i]);
        free(t[l].words);
    }
    free(w);
    printf("texts of %zu words: code, texts, right, none, and each wrong answer\n", k);
    for (size_t l = 0; l < nt; l++) {
        long right = 0;
        for (size_t g = 0; g < ns; g++)
            if (!strcmp(said[g], t[l].code)) right = t[l].said[g];
        printf("%s %6ld %6ld %6ld ", t[l].code, t[l].texts, right, t[l].none);
        for (size_t g = 0; g < ns; g++)
            if (t[l].said[g] && strcmp(said[g], t[l].code))
                printf(" %s %ld", said[g], t[l].said[g]);
        putchar('\n');
    }
}

int main(int argc, char **argv) {
    if ((argc == 3 || argc == 4) && !strcmp(argv[1], "--guess")) {
        guesses(argv[2], argc == 4 ? (size_t)strtoul(argv[3], NULL, 10) : 0);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--scripts")) {
        scripts(argv[2]);
        return 0;
    }
    if (argc == 3 && !strcmp(argv[1], "--eval")) {
        eval(argv[2]);
        return 0;
    }
    fixtures();
    printf("langcheck: %s\n", fails ? "FAIL" : "ok");
    return fails != 0;
}
