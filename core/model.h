/* What core/model.c binds out of a .pkf and the rest of core/ runs.
 * Internal: the public interface is piquito.h. */
#ifndef PK_MODEL_H
#define PK_MODEL_H

#include "piquito.h"
#include "kernels.h"

#include <stddef.h>
#include <stdint.h>

/* ----------------------------------------------------------- the VAD --- */

/* Silero VAD at 16 kHz (core/vad.c): the shapes are its architecture's */
#define PK_VAD_NFFT    256
#define PK_VAD_BINS    129        /* n_fft / 2 + 1 */
#define PK_VAD_HOP     128
#define PK_VAD_FRAME   512        /* samples a frame: 32 ms */
#define PK_VAD_CONTEXT 64         /* samples of the last frame read again */
#define PK_VAD_WIN     4          /* STFT windows a frame */
#define PK_VAD_C1      128
#define PK_VAD_C2      64
#define PK_VAD_C3      64
#define PK_VAD_C4      128
#define PK_VAD_HIDDEN  128
#define PK_VAD_GATES   512

typedef struct {
    const float *window, *fcos, *fsin;
    const float *w1, *b1, *w2, *b2, *w3, *b3, *w4, *b4;
    const float *wx, *wh, *bg;     /* LSTM: input and hidden weights, folded bias */
    const float *hw, *hb;          /* the head */
    uint16_t rev[PK_VAD_NFFT / 2];
    pk_fft   fft;
} pk_vadw;

/* ------------------------------------------------------- the encoder --- */

typedef struct {               /* a PK_Q8 matrix (core/pkf.h) */
    const int8_t *q;
    const float  *s;           /* a scale a row */
    uint32_t rows, cols;
} pk_q8;

typedef struct {
    const float *ff1_nw, *ff1_nb, *att_nw, *att_nb, *conv_nw, *conv_nb;
    const float *ff2_nw, *ff2_nb, *out_nw, *out_nb;
    pk_q8 ff1_up, ff1_down, ff2_up, ff2_down;
    pk_q8 q, k, v, pos, o;
    const float *bias_u, *bias_v;
    pk_q8 pw1, pw2;
    const float *dw, *dw_b;
} pk_layer;

/* ------------------------------------------------------- the decoder --- */

typedef struct {               /* an LSTM layer: gates i f g o */
    pk_q8 wx, wh;              /* [4P][P] */
    const float *b;            /* [4P], the two biases summed */
} pk_lstmw;

/* ----------------------------------------------------- the diarizer --- */

/* A layer of Nemotron 3 Diarization's encoder (core/diar.c): a pre-LN
 * Transformer block, rotary attention and a GELU feed-forward */
typedef struct {
    const float *att_nw, *att_nb, *ff_nw, *ff_nb;
    pk_q8 q, k, v, o, up, down;
    const float *o_b, *up_b, *down_b;
} pk_tlayer;

/* The most speakers a diarizer's file may have: Nemotron 3's eight, and
 * room for a model of twice as many */
#define PK_MAX_SPK 16

/* A Streaming Sortformer's network and speaker cache (core/pkf.h, its
 * params and tensors) */
typedef struct {
    uint32_t stack, proj_dim, upsample, n_spk;
    uint32_t chunk_len, chunk_left, chunk_right, fifo_len, cache_len, update_period, sil_frames;
    float    rope_theta, score_threshold, boost_latest, strong_boost, weak_boost, min_pos_scores;
    const float *rope_freq;    /* [d_model / n_heads / 2] */
    pk_q8    stack_w;          /* [d_model][stack n_mels] */
    const float *embed_nw, *embed_nb, *final_nw, *final_nb;
    pk_tlayer *layers;
    pk_q8    proj, up, head_hidden, head_out;
    const float *proj_b, *up_b, *head_hidden_b, *head_out_b;
    const float *sil;          /* [d_model]: the learned silence frame */
} pk_diarw;

/* ------------------------------------------------ the speaker embedder --- */

/* ReDimNet2's network (core/embed.c), as core/model.c builds it from a
 * "redimnet2" file: every weight float32, its q8 kernels expanded, and
 * what torch computes from the weights once - the BatchNorms' affine, the
 * stage mixes' softmax - computed once at load. */

/* The most stages a file may have: ReDimNet2's B0 to B6 have six */
#define PK_EMB_STAGES 8
/* A time context block's ConvNeXt-like blocks, and its attention's heads:
 * constants of ReDimNet2's code ('conv+att'), not of a checkpoint */
#define PK_EMB_CNX 4
#define PK_EMB_HEADS 4

/* A 1x1 convolution or a linear layer as pk_k_gemm_f32 takes it: w in
 * panels of 16 rows, [rows16 / 16][n][16], the rows past rows zero; b
 * [rows16], the same */
typedef struct {
    float   *w, *b;
    uint32_t rows, rows16, n;
} pk_lin;

typedef struct {                 /* a 2-D residual block (basic_resnet) */
    float *dw1, *dw2;            /* [c][9], the 3x3 depthwise convolutions */
    pk_lin pw1, pw2;             /* pw2 with bn2 folded in */
    float *bn1_a, *bn1_b;        /* bn1, after the ReLU, as a scale and shift */
} pk_eblock;

typedef struct {                 /* a ConvNeXt-like block over time */
    float *dw, *dw_b;            /* [hC][k] and [hC], the BatchNorm folded in */
    pk_lin pw;
    uint32_t k;
} pk_ecnx;

typedef struct {                 /* a time context block ('conv+att') */
    uint32_t hC;
    pk_lin red, exp;             /* CF to hC, and back */
    float *red_lnw, *red_lnb;
    pk_ecnx cnx[PK_EMB_CNX];
    pk_lin q, k, v, o, up, down; /* the Transformer layer */
    float *ln1w, *ln1b, *ln2w, *ln2b;
} pk_etcm;

typedef struct {
    uint32_t sf, st, stt, blocks, exp;   /* strides (stt the time's from the first), blocks */
    uint32_t c_in, f_in, c, f, cexp;     /* the 2-D shape in, out, and inside the blocks */
    float   *mix;                /* [stage + 1][CF]: the outputs before it, softmaxed */
    float   *down_w, *down_b;    /* [cexp][sf stt], the strided convolution */
    pk_eblock *b;                /* [blocks] */
    pk_lin   proj;               /* cexp to c, its BatchNorm folded in; rows 0 if exp is 1 */
    pk_etcm *t;                  /* or NULL: a stage without one */
} pk_estage;

typedef struct {
    uint32_t win, bins, C, CF, n_stages, embed_dim, bottleneck, time_stride, c_last, f_last;
    int      norm_signal, preemph, pool_2d;
    float    eps;                /* the features' guard */
    float    pre[2];             /* the pre-emphasis filter, x[i-1] and x[i]'s */
    pk_lin   dft;                /* [2 bins][win]: the cos rows, then the sin rows, windowed */
    pk_lin   mel;                /* [F][bins] */
    float   *stem_w, *stem_b, *stem_lnw, *stem_lnb;
    pk_estage st[PK_EMB_STAGES];
    float   *fin_mix;            /* [n_stages + 1][CF] */
    pk_lin   l1x, l1s, l2;       /* the pooling's attention: linear1 split into its
                                    columns on the frames and on their mean and std */
    float   *hbn_a, *hbn_b;      /* the head's BatchNorm */
    pk_lin   head;
    void   **mem;                /* what the load allocated, freed with the model */
    size_t   n_mem, cap_mem;
} pk_embw;

/* ------------------------------------------------- Cohere Transcribe 2 --- */

/* A matrix of a "cohere-asr" file (core/pkf.h): int8, or float32 panels
 * where f is set, or bfloat16 panels where h is (the CTC head, widened a
 * panel at a time for the float32 product). With lo.q set, q + lo is the
 * matrix: lo the first's rounding error in int8 of its own, about 14 bits
 * a weight through the same kernel. */
typedef struct {
    pk_q8 q, lo;
    const float *f;
    const uint16_t *h;
    uint32_t rows, cols;
} pk_mat;

typedef struct {               /* a feed-forward: down (silu(gate x) * up x) */
    const float *norm, *gate_b, *up_b, *down_b;
    pk_mat gate, up, down;
} pk_co_ff;

typedef struct {               /* an encoder block (core/cohere_encoder.c) */
    pk_co_ff ff1, ff2;
    const float *att_n, *qn, *kn, *o_b;
    pk_mat q, k, v, o;
    const float *conv_n, *pw1_b, *dw, *dw_b, *pw2_b;
    pk_mat pw1, pw2;
} pk_co_enc;

typedef struct {               /* an attention of the decoder's */
    const float *norm, *qn, *kn;
    pk_mat q, k, v, o;
} pk_co_att;

typedef struct {               /* a decoder layer (core/cohere_decoder.c) */
    pk_co_att self, cross;
    const float *mlp_n;
    pk_mat gate, up, down;
} pk_co_dec;

/* The alignment heads and the alignment tokenizer's tables (core/pkf.h;
 * core/cohere_align.c) */
#define PK_CO_ALIGN_BLOCKS 8
typedef struct {
    uint32_t labels, rows, ctc_layer, boundary_layer, A, K, blocks, window, min_frames;
    float    gn_eps, penalty;
    pk_mat   ctc;
    const float *ctc_b, *enc, *enc_b, *sub, *mel, *mel_b, *out_w, *out_b;
    struct { const float *nw, *nb, *conv, *conv_b, *pw, *pw_b; uint32_t dil; } b[PK_CO_ALIGN_BLOCKS];
    const int32_t *piece, *merge, *chr, *fold, *klass, *compose;
    uint32_t n_merge, n_char, n_fold, n_class, n_compose;
    int32_t  byte_piece[256];  /* the piece that is byte b, or -1 */
} pk_co_align;

typedef struct {
    float    rms_eps, rope_theta, dec_rms_eps, dec_rope_theta;
    const float *rope;         /* [d_model / n_heads / 2] */
    const float *conv0_w, *conv0_b, *dw1_w, *dw1_b, *pw1_b, *dw2_w, *dw2_b, *pw2_b, *out_b;
    pk_mat   sub_pw1, sub_pw2, sub_out;
    pk_co_enc *el;
    const float *enc_norm;
    pk_mat   bridge;           /* [H][d_model] */
    uint32_t dec_layers, H, P, QH, KH, HD, V, max_tokens;
    pk_q8    embed;            /* [V][H], or */
    const float *embedf;       /* its rows in float32 */
    pk_mat   head;             /* the output head: dec.head, or dec.embed's int8 */
    const float *dec_rope, *dec_norm;
    pk_co_dec *dl;
    uint32_t tok_start, tok_eos, tok_context, tok_transcript, tok_pnc, tok_verbatim, tok_clean,
             tok_unklang;
    int      has_align;        /* the file has word times' heads and tables */
    pk_co_align al;
} pk_coherew;
typedef struct {
    const float *n1w, *n1b, *n2w, *n2b, *qb, *kb, *vb, *ob, *fc1b, *fc2b;
    pk_mat q, k, v, o, fc1, fc2;
} pk_qw_enc;

typedef struct {
    const float *in, *post, *qn, *kn;
    pk_mat q, k, v, o, gate, up, down;
} pk_qw_dec;

typedef struct {
    int      aligner;          /* a forced aligner: no generation, a head of classes */
    uint32_t n_samples_min, bins, dft_rows;
    const float *dft;          /* [dft_rows][n_fft] panels */

    uint32_t enc_layers, enc_d, enc_heads, enc_ff, enc_out, sub_channels;
    uint32_t chunk_mels, window;   /* mels a chunk; frames an attention window */
    float    ln_eps;
    const float *conv0_w, *conv0_b, *conv1_b, *conv2_b, *pos;
    pk_mat   conv1, conv2, out;
    pk_qw_enc *el;
    const float *post_w, *post_b, *proj1_b, *proj2_b;
    pk_mat   proj1, proj2;

    uint32_t dec_layers, H, P, QH, KH, HD, V;
    float    rms_eps;
    pk_q8    embed;
    const float *embedf;       /* dec.embedf, [V][H], where the rows are float32 */
    pk_mat   lm;               /* dec.lm, or dec.embed's bytes as a matrix */
    uint32_t n_classes;        /* the head's real rows */
    pk_qw_dec *dl;
    const float *norm, *rope;

    uint32_t eos0, eos1, im_start, im_end, audio_start, audio_pad, audio_end, asr_text;
    uint32_t timestamp, timestamp_ms;
    uint32_t n_merges;
    const uint32_t *merges;    /* [n_merges][3] */
    int      has_vad;
} pk_qwenw;

/* ------------------------------------------- GigaAM Multilingual v2 --- */

#define PK_GA_MAX_STACKS 4

typedef struct {
    const float *ff1_up_b, *ff1_dn_b;
    pk_mat ff1_up, ff1_dn;
    const float *att_n, *att_qk_b, *att_vg_b, *att_o_b;
    pk_mat att_qk, att_vg, att_o;
    const float *conv_in_b, *conv_dw, *conv_dw_b, *conv_wm, *conv_out_b;
    pk_mat conv_in, conv_out;
    const float *ff2_up_b, *ff2_dn_b;
    pk_mat ff2_up, ff2_dn;
    const float *norm;
    const float *film_w, *film_b;   /* [2*Ds][lang_dim], [2*Ds], or NULL */
} pk_ga_layer;

typedef struct {
    uint32_t ds, dim, layers, heads, ff_dim, kernel, layer0;
    pk_mat   proj, proj_t;          /* [dim][ds*D], [ds*D][dim] */
    const float *in_scale;          /* [1] */
    const float *res_scale;         /* [layers + 1] */
} pk_ga_stack;

typedef struct {
    float    log_guard, log_cap, rms_eps, rope_theta;
    uint32_t fe_c1, fe_c2, fe_c3, fe_causal;
    uint32_t n_stacks, q_dim, v_dim, max_ds;
    uint32_t n_langs, lang_dim, film_mask, fusion_hidden;
    const float *fe_c1_w, *fe_c1_b;
    const float *fe_c2_w, *fe_c2_b;
    const float *fe_c3_w, *fe_c3_b;
    const float *fe_dw_w, *fe_dw_b;
    pk_mat   fe_pw1, fe_pw2, fe_out;
    const float *fe_pw1_b, *fe_pw2_b, *fe_out_b;
    const float *rope;
    pk_ga_stack stacks[PK_GA_MAX_STACKS];
    pk_ga_layer *layers;
    const float *out_norm;          /* [2]: scale, eps */
    const float *lang_embed;        /* [n_langs+1][lang_dim], or NULL */
    pk_mat   fusion_w0_x, fusion_w1;
    const float *fusion_w0_l, *fusion_b0, *fusion_b1;
    pk_mat   dec_wx, dec_wh;
    const float *dec_b;
    pk_mat   jenc, jpred, jout;
    const float *jenc_b, *jpred_b, *jout_b;
} pk_gigaamw;

/* ---------------------------------------------------------- Haas TDT --- */

typedef struct {
    const float *norm_w, *norm_b;
    pk_q8        in_proj;          /* [in_pad][P]: q, k, v, f0, g0, b_raw */
    const float *conv_w;           /* [2*H*kh + H*vh][W] */
    pk_q8        f1;               /* [H*kh][vh] */
    pk_q8        g1;               /* [H*vh][vh] */
    const float *g1_b;             /* [H*vh] */
    const float *a;                /* [H]: exp(A_log) > 0 */
    const float *dt_bias;          /* [H*kh] */
    const float *o_norm;           /* [vh] */
    pk_q8        o_proj;           /* [P][H*vh] */
} pk_kda_layer;

typedef struct {
    uint32_t     heads, head_dim, v_dim, conv_size, in_rows, in_pad;
    uint32_t     xscaling;         /* 1 when sqrt(d_model) was folded into sub.out */
    uint32_t     late;             /* encoder frames its tokens come after their sound */
    const float *mode_clean;       /* [P] intended (--clean) vector, or NULL */
    pk_kda_layer *layers;          /* [pred_layers] */
    const float *final_nw, *final_nb; /* [P], or NULL when kda_final_norm == 0 */
} pk_kdaw;

/* ------------------------------------------------------------ a model --- */

#define PK_MAX_DUR 16

struct pk_model {
    const unsigned char *map;  /* the file */
    size_t size;
    void  *raw;                /* the copy pk_model_from_bytes made, or NULL: mapped */
    char   name[64];
    char arch[32];                 /* the file's architecture: its family */
    char id[65];                   /* the file's digest (core/pkf.h) in hex: pk_model_caps' id */
    int    diar;               /* a diarizer's ("sortformer"): the features, the encoder's
                                  shapes and dw below; no decoder, vocabulary or VAD */

    pk_qwenw *qwen;            /* a Qwen3-ASR model, or NULL: core/qwen.h runs it */

    /* the features */
    uint32_t sample_rate, n_fft, win_length, hop, n_mels;
    float    preemph, log_guard, norm_eps;
    const float *mel_fb;       /* [n_mels][n_fft/2+1] */
    uint32_t *mel_lo, *mel_n;  /* each band's first nonzero bin and their count */
    float   *window;           /* [n_fft], the file's window centred in zeros */
    uint16_t *rev;             /* [n_fft/2] */
    pk_fft   fft;

    /* the encoder */
    uint32_t n_layers, d_model, n_heads, ff_dim, conv_kernel, sub_channels;
    float    ln_eps;
    const float *pos_freq;     /* [d_model/2] */
    int      encoder_coreml;   /* a slim file (core/model.c): none of what follows, the
                                  encoder a Core ML model's, given with pk_asr_use_ane,
                                  or the NPU's compiled graph, with pk_asr_use_qnn */
    const float *conv0_w, *conv0_b, *dw1_w, *dw1_b, *pw1_b, *dw2_w, *dw2_b, *pw2_b, *out_b;
    pk_q8    sub_pw1, sub_pw2, sub_out;
    pk_layer *layers;

    /* the decoder and the joint */
    uint32_t vocab, blank, pred_hidden, pred_layers, joint_hidden;
    uint32_t n_dur, dur[PK_MAX_DUR], max_symbols;
    const float *embed;        /* [vocab+1][pred_hidden], row-major */
    pk_lstmw *lstm;
    pk_q8    jenc, jpred, jout;     /* the joint: [J][D], [J][P], [n_out_pad][J] */
    const float *jenc_b, *jpred_b, *jout_b;
    uint32_t n_out, n_out_pad;      /* vocab + 1 + n_dur, and that rounded up to 16 */

    /* the vocabulary (core/tokens.c) */
    uint32_t n_pieces;
    const uint32_t *piece_off;
    const uint8_t  *piece_type;
    const char     *piece_text;
    const char     *punct;
    uint32_t        punct_len;

    /* the metadata table, key\0value\0 ... */
    const char *meta;
    size_t      meta_size;

    pk_vadw vad;

    pk_diarw dw;               /* a diarizer's network and cache (diar) */

    int      embedder;         /* a speaker embedder's ("redimnet2"): sample_rate, n_fft,
                                  hop, n_mels and ew below, nothing else */
    pk_embw  ew;
    pk_coherew *co;            /* a Cohere Transcribe 2 model's ("cohere-asr"), or NULL: the
                                  features, the encoder's shapes, the vocabulary and the VAD
                                  above, and core/cohere.h runs it */
    pk_gigaamw *ga;            /* a GigaAM Multilingual v2 model's ("gigaam-rnnt"), or NULL */
    pk_kdaw    *kda;           /* a Haas TDT model's ("haas-tdt"), or NULL */
};

/* Every byte-level rule core/pkf.h states, on a whole file in memory: 0, or
 * -1 with the reason in err. pk_model_load calls it before forming any
 * pointer into the file; tests/pkfcheck calls it on its malformed corpus. */
int pk_pkf_validate(const unsigned char *buf, size_t n, char *err, size_t errlen);

/* A token and a word as an engine writes them, in the model's time steps
 * (core/asr.h) */
typedef struct { int32_t id, frame, dur; } pk_ftok;
typedef struct { int32_t tok, ntok, start, end; } pk_fword;

#endif /* PK_MODEL_H */
