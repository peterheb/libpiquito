/* Piquito's model file (.pkf): a Parakeet TDT model, its vocabulary, and the
 * Silero VAD that cuts long recordings into its input, in one file, with a
 * table saying where every number in it came from; or a diarizer's, the
 * "sortformer" architecture, or a speaker embedder's, "redimnet2", or a
 * Cohere Transcribe 2 model's, "cohere-asr", or a Qwen3-ASR model's,
 * "qwen3-asr", each at the end. Plain C11;
 * tools/piquito_tools/pkf.py mirrors these structs and writes the file.
 *
 *   [pk_header]                      256 bytes
 *   [pk_param * n_params]            40 bytes each: the architecture's numbers
 *   [pk_tensor * n_tensors]          96 bytes each
 *   [vocabulary]                     the pieces, see below
 *   [metadata]                       key\0value\0 pairs, UTF-8; may be empty.
 *                                    `pktito_min`, where a file has it, is
 *                                    the first release that reads it,
 *                                    "a.b.c": an older one refuses the file
 *   ... zero pad to 64 ...
 *   [tensor data]                    each tensor 64-byte aligned
 *
 * The file is mapped read-only (core/os.h) and every tensor is used where
 * it lies. Every offset is from the start of the file. Integers and floats
 * are little-endian; the engine refuses to build for a big-endian target.
 *
 * The header names the architecture ("parakeet-tdt", "sortformer" or
 * "redimnet2") and
 * every shape the engine needs is a param, so the engine binds tensors to
 * shapes it derived itself and never takes one from a descriptor on trust
 * (core/model.c).
 *
 * ---------------------------------------------------------------- types --
 *
 * PK_F32   float32, row-major.
 *
 * PK_Q8    int8 weights for the encoder's matrix products (backend/kernels.h,
 *          pk_k_gemm_q8), q in [-127, 127], with one float32 scale for each
 *          output row in a tensor of its own, "<name>.scale" [rows]: element
 *          (r, k) of the matrix is q(r, k) * scale[r]. The bytes are in panels
 *          of PK_QR rows, and within a panel in groups of PK_QG inputs:
 *
 *            q(r, k) is at  ((r / 16) * (cols / 4) + k / 4) * 64 + (r % 16) * 4 + k % 4
 *
 *          so a panel is 16 rows by all of cols, one group is 64 bytes, the
 *          4 inputs of each of 16 rows, and a SIMD register of 16 bytes holds
 *          4 rows of 4 inputs - the shape ARM's SDOT and x86's VPDPBUSD
 *          multiply in one instruction, and the shape the A53's SMULL/SADALP
 *          and AVX2's VPMADDUBSW reach in two. rows is a multiple of 16 and
 *          cols of 32.
 *
 * PK_I32   int32, little-endian, row-major: a "cohere-asr" file's tables
 *          (below), each checked value by value when it is bound.
 *
 * PK_BF16  bfloat16, little-endian: a float32's top 16 bits, its sign,
 *          exponent and seven bits of mantissa, the type a Cohere
 *          Transcribe 2 checkpoint holds. A "cohere-asr" file's CTC head
 *          alone (below), which as float32 would be the checkpoint's own
 *          numbers and 16 zero bits each, 23 MB of nano's 46 and 38 MB of
 *          the 2B's 77; widened to float32 for the product
 *          (pk_k_bf16_f32), it is the same floats exactly.
 *
 * ----------------------------------------------------------- vocabulary --
 *
 *   u32  n                      pieces, the vocabulary without the blank
 *   u32  off[n + 1]             where each piece's bytes start, from text[0];
 *                               ascending, off[0] = 0, off[n] = the text's size
 *   u8   type[n]                PK_PIECE_*
 *   ...  text                   the pieces, UTF-8, each as SentencePiece spells
 *                               it (U+2581 for a space), no terminators
 *   u32  np                     bytes of punctuation
 *   ...  punct                  UTF-8: the characters NeMo takes the space
 *                               before away from (core/tokens.c)
 *
 * --------------------------------------------------------------- params --
 *
 *   sample_rate n_fft win_length hop_length n_mels         the features
 *   preemph log_guard norm_eps                              (f32)
 *   n_layers d_model n_heads ff_dim conv_kernel sub_channels   the encoder
 *   ln_eps                                                  (f32)
 *   vocab pred_hidden pred_layers joint_hidden              the decoder
 *   n_durations dur0 .. dur<n-1> max_symbols                TDT's search
 *
 * -------------------------------------------------------------- tensors --
 *
 * D = d_model, F = ff_dim, H = n_heads, C = sub_channels, M = n_mels,
 * K = conv_kernel, P = pred_hidden, J = joint_hidden, V = vocab, N = n_fft:
 *
 *   mel.fb [M][N/2+1] f32           the mel filterbank (librosa's, slaney)
 *   mel.window [win_length] f32     the analysis window (symmetric Hann)
 *   mel.fft.cos, mel.fft.sin [N/2]  cos and sin of 2 pi k / N, the FFT's twiddles
 *   pos.freq [D/2] f32              the positional encoding's frequencies
 *   sub.conv0.w [C][9], .b [C]      3x3 stride 2, from one channel
 *   sub.dw1.w [C][9], .b [C]        3x3 stride 2, depthwise
 *   sub.pw1.w [C][C] q8, .b [C]     pointwise
 *   sub.dw2.w, .b, sub.pw2.w, .b    the same again
 *   sub.out.w [D][C*M/8] q8, .b [D] the projection; its inputs in the order
 *                                   frequency-major, channel-minor, which is
 *                                   NeMo's columns permuted (libpiquito keeps the
 *                                   subsampling's activations channel-last)
 *   l<i>.ff1.norm.w, .b [D]         and so on for ff2, att, conv, out
 *   l<i>.ff1.up [F][D] q8, l<i>.ff1.down [D][F] q8 (holding 0.5 x NeMo's)
 *   l<i>.att.q, .k, .v, .pos, .o [D][D] q8
 *   l<i>.att.bias_u, .bias_v [D]    the position biases, head-major
 *   l<i>.conv.pw1 [2D][D] q8
 *   l<i>.conv.dw [D][K], .dw_b [D]  the depthwise convolution, BatchNorm folded in
 *   l<i>.conv.pw2 [D][D] q8
 *   dec.embed [V+1][P] f32          row V, the blank, is zeros
 *   dec.l<i>.wx, .wh [4P][P] q8, .b [4P]   the LSTMs, gates i f g o, biases summed
 *   joint.enc.w [J][D] q8, .b [J]
 *   joint.pred.w [J][P] q8, .b [J]
 *   joint.out.w [O][J] q8, .b [O]   O = V+1+n_durations rounded up to 16, the
 *                                   rows past V+1+n_durations zero
 *   vad.*                           Silero VAD at 16 kHz, vadito's layout
 *                                   (core/vad.c lists them)
 *
 * and each q8 tensor's .scale beside it.
 *
 * ----------------------------------------------------------- sortformer --
 *
 * A diarizer: NVIDIA's Nemotron 3 Diarization, a Streaming Sortformer
 * (core/diar.c; tools/piquito_tools/diarconvert.py writes it). The same
 * header, types and tables, with no vocabulary (vocab_size 0) and no VAD.
 * Its params:
 *
 *   sample_rate n_fft win_length hop_length n_mels         the features
 *   preemph log_guard                                       (f32)
 *   n_layers d_model n_heads ff_dim                         the encoder
 *   ln_eps rope_theta                                       (f32)
 *   stack proj_dim upsample n_spk                           its input and output
 *   chunk_len chunk_left chunk_right fifo_len cache_len     the streaming, in
 *   update_period sil_frames                                stacked frames
 *   score_threshold boost_latest strong_boost weak_boost    the speaker cache's
 *   min_pos_scores                                          cut (f32)
 *
 * and its tensors, with D, F, M, N as above, dk = D / n_heads, A = stack,
 * U = upsample, R = proj_dim, S16 = n_spk rounded up to 16:
 *
 *   mel.fb, mel.window, mel.fft.cos, mel.fft.sin    as above
 *   rope.freq [dk/2] f32            the rotary positions' frequencies, each
 *                                   the float rope_theta^(-2i/dk) rounds to
 *   stack [D][A*M] q8               A feature frames side by side to an input
 *   embed_norm.w, .b [D]            before the first layer
 *   l<i>.att.norm.w, .b [D]         and ff.norm: a pre-LN Transformer block's
 *   l<i>.att.q, .k, .v, .o [D][D] q8, l<i>.att.o.b [D]
 *   l<i>.ff.up [F][D] q8, .b [F], l<i>.ff.down [D][F] q8, .b [D]
 *   final_norm.w, .b [D]            after the last
 *   proj [R][D] q8, .b [R]
 *   up [U*R][3*R] q8, .b [U*R]      the upsampling convolution over a frame
 *                                   and the ones either side of it, the
 *                                   three frames' inputs side by side
 *                                   (frame-major); output row j*R + c is
 *                                   channel c of the j-th finer frame
 *   head.hidden [R][R] q8, .b [R]
 *   head.out [S16][R] q8, .b [S16]  a row a speaker, the rows past n_spk zero
 *   sil [D] f32                     the learned silence frame of the cache
 *
 * ------------------------------------------------------------ redimnet2 --
 *
 * A speaker embedder: PalabraAI's ReDimNet2, any of B0 to B6 (core/embed.c;
 * tools/piquito_tools/redimnet2.py writes it). The same header, types and
 * tables, with no vocabulary and no VAD. Its params:
 *
 *   sample_rate n_fft win_length hop_length n_mels         the features
 *   feat_eps (f32) norm_signal preemph                      (the last two 0 or 1)
 *   channels n_stages                                       the stem's C, the stages
 *   s<i>.sf s<i>.st s<i>.blocks s<i>.exp s<i>.red           stage i's frequency and
 *                                                           time strides, residual
 *                                                           blocks, channel expansion,
 *                                                           and its time context's
 *                                                           reduction (0: none)
 *   pool_2d bottleneck embed_dim                            the head
 *
 * Its tensors are the checkpoint's own, unfolded, a kernel [out][in x taps]
 * as PyTorch flattens it; each is f32, or for a kernel q8 padded to 16 rows
 * and 32 columns, the engine taking either. C = channels, F = n_mels, CF =
 * C F; stage i's channels c and bands f after its strides, cexp = c exp,
 * hC = CF / red; B = bottleneck, E = embed_dim, bins = n_fft / 2:
 *
 *   spec.preemph [2]                the pre-emphasis filter (with preemph)
 *   spec.re, spec.im [bins][win]    the DFT's cos and sin, windowed (Hamming)
 *   spec.mel [F][bins]              the mel filterbank
 *   stem.w [C][9], .b, stem.ln.w, .b [C]   the 3x3 convolution and its layer norm
 *   s<i>.mix [i+1][CF]              the weights of the outputs before it
 *   s<i>.down.w [cexp][sf stt], .b  the strided convolution (stt: the time
 *                                   strides of stages 0 to i multiplied)
 *   s<i>.b<j>.dw1, .dw2 [cexp][9]   a residual block's depthwise 3x3s, and
 *   s<i>.b<j>.pw1.w, .pw2.w [cexp][cexp], .b; .bn1.w .b .mean .var, .bn2.*
 *   s<i>.proj.w [c][cexp], .b; s<i>.proj.bn.*   back to c (exp > 1)
 *   s<i>.t.red.w [hC][CF], .b; s<i>.t.red.ln.w, .b   the time context (red > 0)
 *   s<i>.t.c<k>.dw.w [hC][K], .b; .bn.*; .pw.w [hC][hC], .b   K = 7, 19, 31, 59
 *   s<i>.t.att.q .k .v .o .w [hC][hC], .b; s<i>.t.ln1.w, .b
 *   s<i>.t.up.w, s<i>.t.down.w [hC][hC], .b; s<i>.t.ln2.w, .b
 *   s<i>.t.exp.w [CF][hC], .b
 *   fin.mix [n_stages+1][CF]
 *   pool.l1.w [B][3 CF], .b; pool.l2.w [CF][B], .b   the attentive pooling
 *   head.bn.* [2 CF]; head.w [E][2 CF], .b
 *
 * and each q8 tensor's .scale beside it.
 *
 * ----------------------------------------------------------- cohere-asr --
 *
 * Cohere Transcribe 2 and Transcribe 2 Nano (core/cohere.h, docs/COHERE.md;
 * tools/piquito_tools/cohere.py writes it): a Conformer encoder with rotary
 * positions, and a Transformer decoder that reads it through
 * cross-attention and writes the transcript a token at a time. The same
 * header, types and tables. Its vocabulary is the tokenizer's pieces by
 * id, with no punctuation: a prompt's token is a control piece, and a byte
 * of a character no piece spells (the tokenizer's "<0xNN>") is
 * PK_PIECE_BYTE, its text that one byte, which alone may be no UTF-8. Its
 * metadata says its `languages` (the codes a caller may tell it, with
 * commas), its `license`, its `source_sha256` (the checkpoint's, 64 hex
 * digits) and `pktito_min`, and a file without one of them is refused.
 * Its params:
 *
 *   sample_rate n_fft win_length hop_length n_mels         the features,
 *   preemph log_guard norm_eps                              Parakeet's
 *   n_layers d_model n_heads ff_dim conv_kernel sub_channels   the encoder
 *   rms_eps rope_theta                                      (f32)
 *   vocab dec_layers dec_hidden dec_mlp                     the decoder
 *   dec_heads dec_kv_heads dec_head_dim
 *   dec_rms_eps dec_rope_theta                              (f32)
 *   max_tokens                                              a chunk's, its prompt's included
 *   tok_start tok_eos tok_context tok_transcript tok_pnc    the prompt's tokens
 *   tok_verbatim tok_clean tok_unklang
 *
 * A matrix ("mat" below) is PK_Q8, or PK_F32 or PK_BF16 in pk_k_gemm_f32's
 * panels, W(k, r) at ((r / 16) cols + k) 16 + r % 16, or PK_Q8 with a second
 * PK_Q8 "<name>.lo" beside it, the first's rounding error: the matrix is
 * their sum. D = d_model, F = ff_dim, C = sub_channels, M = n_mels, K =
 * conv_kernel, dk = D / n_heads; H = dec_hidden, P = dec_mlp, HD =
 * dec_head_dim, Q = dec_heads HD, KV = dec_kv_heads HD, V = vocab:
 *
 *   mel.fb, mel.window, mel.fft.cos, mel.fft.sin    as Parakeet's
 *   sub.conv0.w [C][9], .b; sub.dw1.w, .b; sub.dw2.w, .b   f32, as Parakeet's
 *   sub.pw1.w, sub.pw2.w [C][C] mat, .b [C]
 *   sub.out.w [D][C*M/8] mat, .b [D]          frequency-major, as Parakeet's
 *   enc.rope [dk/2] f32                       the rotary frequencies
 *   l<i>.ff1.norm [D]                         an RMS norm's weight; and ff2's
 *   l<i>.ff1.gate, .up [F][D] mat, .b [F]     SwiGLU: down (silu(gate x) * up x)
 *   l<i>.ff1.down [D][F] mat, .b [D]          holding 0.5 x the checkpoint's
 *   l<i>.att.norm [D]; .q, .k, .v [D][D] mat; .qn, .kn [dk]   the heads' RMS norms
 *   l<i>.att.o [D][D] mat, .b [D]
 *   l<i>.conv.norm [D]; .pw1 [2D][D] mat, .b; .pw2 [D][D] mat, .b
 *   l<i>.conv.dw [D][K], .dw.b [D]            the BatchNorm folded in
 *   enc.norm [D]                              after the last block
 *   bridge [H][D] mat                         the encoder's output at the decoder's width
 *   dec.embed [V][H] q8, or f32 row-major     the tokens' rows, and the head
 *   dec.head [V][H] mat                       the head where it is not dec.embed's int8
 *   dec.rope [HD/2] f32
 *   dec.l<i>.self.norm [H]; .q [Q][H], .k, .v [KV][H], .o [H][Q] mat; .qn, .kn [HD]
 *   dec.l<i>.cross.norm [H]; .q, .k, .v [Q][H], .o [H][Q] mat; .qn, .kn [HD]
 *   dec.l<i>.mlp.norm [H]; .gate, .up [P][H], .down [H][P] mat
 *   dec.norm [H]
 *   vad.*                                     as above
 *
 * With word times (docs/COHERE.md, "Word times"; core/cohere_align.c), the
 * alignment heads and the alignment tokenizer, all there or none. Params:
 *
 *   align_labels                      the CTC head's classes, the blank last
 *   align_ctc_layer align_boundary_layer   the blocks whose output each head reads
 *   align_hidden align_kernel align_blocks the boundary head's width, taps, blocks
 *   align_gn_eps (f32)                its group norms'
 *   align_window align_min_frames     the placement's reach and shortest word, in
 *   align_penalty (f32)               10 ms frames, and its cost a frame of reach
 *
 * and tensors, A = align_hidden, R = align_labels rounded up to 16:
 *
 *   align.ctc [R][D] mat, .b [R]      rows past the labels are 0; bf16, as the
 *                                     converter writes it
 *   align.enc [A][D] f32 panels, .b   the block's output at the head's width
 *   align.sub [8][A]                  what each of a frame's eight 10 ms adds
 *   align.mel [A][5 M] f32 panels, .b a convolution over the features, input [tap][band]
 *   align.b<i>.norm.w, .b [A]         a group norm over every channel and frame
 *   align.b<i>.conv [A][K A] f32 panels, .b   a dilated convolution, input [tap][channel]
 *   align.b<i>.pw [A][A] f32 panels, .b
 *   align.out.w [2][A], .b [2]        a word starts here, a word ends here
 *   align.dil [align_blocks] i32      each block's dilation
 *   align.piece [V] i32               a piece's label, or -1: the alignment tokenizer
 *                                     is the transcript's with fewer pieces
 *   align.merge [n][4] i32            its merges: left, right and joined piece, and
 *                                     rank; sorted by left then right
 *   align.char [n][4] i32             a character's: code point, its own piece or
 *                                     -1, and where in align.fold its NFKC
 *                                     case-folded form is and how long (0: itself);
 *                                     sorted by code point. One not here is itself.
 *   align.fold [n] i32                code points
 *   align.class [n][3] i32            code points first to last, and their class: 1
 *                                     dropped (control, punctuation, symbol), 2 digit,
 *                                     3 '.', 4 U+066B, 5 space; +8 a letter. Sorted,
 *                                     apart; one in none is 0, kept
 *   align.compose [n][3] i32          a character and the mark after it, and the one
 *                                     character NFC makes of them; sorted; ends 0 0 0
 *
 * ----------------------------------------------------- arch "qwen3-asr" --
 *
 * Qwen3-ASR and Qwen3-ForcedAligner (core/qwen.h; the experiment's own
 * branch). The same header, tables and validation, with its own params
 * (core/model.c, bind_qwen, lists them) and these differences:
 *
 * A piece is raw bytes, which may hold a NUL and need not be UTF-8 alone:
 * byte-level BPE cuts characters across tokens. There is no punctuation.
 * Ids no token uses are empty pieces of type PK_PIECE_UNUSED. Its metadata
 * says its `languages`, `license`, `source_sha256` and `pktito_min`, as a
 * "cohere-asr" file's does, and a file without one of them is refused; the
 * languages are codes ("zh,en,yue"), which core/qwen.c's QW_LANG turns
 * into the names Qwen's prompt says them by.
 *
 * A matrix is PK_Q8 as above, or PK_F32 in pk_k_gemm_f32's panels, W(k, r)
 * at ((r / 16) cols + k) 16 + r % 16 (tools/piquito_tools/qwen.py, --f32).
 *
 * D = enc_d, F = enc_ff, O = enc_out, C = sub_channels, M = n_mels,
 * H = dec_hidden, P = dec_mlp, Q = dec_heads * dec_head_dim, K =
 * dec_kv_heads * dec_head_dim, V = vocab, B = n_fft/2 + 1:
 *
 *   mel.fb [M][B] f32                the filterbank
 *   mel.dft [2B, up to 16][n_fft]    Hann window times cos and -sin, panels
 *   enc.conv0.w [C][9], .b [C] f32   3x3 stride 2 from one channel
 *   enc.conv1.w [C][9C] mat, .b [C]  3x3 stride 2 as a matrix over its taps,
 *   enc.conv2.w [C][9C] mat, .b [C]  time-major, then channels
 *   enc.out [D][M/8 C] mat           frequency-major, then channels
 *   enc.pos [13][D] f32              the sinusoids of a second's 13 frames
 *   enc.l<i>.n1.w, .b  .n2.w, .b [D] the layer norms
 *   enc.l<i>.q, .k, .v, .o [D][D] mat, each with .b [D]
 *   enc.l<i>.fc1 [F][D], .fc2 [D][F] mat, each with .b
 *   enc.post.w, .b [D]  enc.proj1 [D][D] mat, .b  enc.proj2 [O][D] mat, .b
 *   dec.embed [V][H] q8              embed_tokens
 *   dec.lm [V][H] mat                lm_head where it is not one int8 matrix
 *                                    with dec.embed; the aligner's is its
 *                                    classes, zero rows up to a multiple of 16
 *   dec.l<i>.in, .post [H]  .qn, .kn [dec_head_dim] f32    the RMS norms' weights
 *   dec.l<i>.q [Q][H], .k, .v [K][H], .o [H][Q] mat
 *   dec.l<i>.gate, .up [P][H], .down [H][P] mat
 *   dec.norm [H], dec.rope [dec_head_dim / 2] f32
 *   tok.merges [n_merges][3] u32     BPE: left, right, merged id, by rank
 *   vad.*                            as above; absent from an aligner
 *
 * ----------------------------------------------------------- gigaam-rnnt --
 *
 * GigaAM Multilingual v2 (core/gigaam.h, docs/GIGAAM.md;
 * tools/piquito_tools/gigaam.py writes it): a multi-stage U-Net Zapformer
 * encoder with causal Conv2d+ConvNeXt frontend (4x subsampling, 40 ms
 * frames), RoPE gated self-attention, depthwise+global-mean convolution
 * modules, optional language conditioning (FiLM + late fusion MLP), and a
 * 1-layer LSTM RNN-T head (`e2e`, formatted text with punctuation and
 * capitalization). The same header, types, SentencePiece vocabulary (no
 * byte pieces, no NeMo punctuation stripping) and required metadata as
 * "cohere-asr". Params:
 *
 *   sample_rate n_fft win_length hop_length n_mels         the features
 *   log_guard log_cap                                       (f32)
 *   fe_c1 fe_c2 fe_c3 fe_causal                             the frontend
 *   n_stacks d_model q_dim v_dim                            the encoder
 *   rms_eps rope_theta                                      (f32)
 *   s<i>.ds s<i>.dim s<i>.layers s<i>.heads                 per-stack geometry
 *   s<i>.ff_dim s<i>.kernel
 *   n_langs lang_dim film_mask fusion_hidden                language conditioning
 *   vocab pred_hidden pred_layers joint_hidden max_symbols  e2e RNN-T decoder
 *
 * Each matrix ("mat") is PK_Q8, PK_Q8 with ".lo", or PK_F32 panels.
 *
 *   mel.fb [M][n_fft/2+1], mel.window [win_length]
 *   fe.c1.w [C1][9], .b; fe.c2.w [C2][9*C1] panels, .b; fe.c3.w [C3][9*C2] panels, .b
 *   fe.dw.w [C3][9], .b; fe.pw1.w [3C3][C3] mat, .b; fe.pw2.w [C3][3C3] mat, .b
 *   fe.out.w [D][F3*C3] mat, .b                             freq-major inputs
 *   enc.rope [q_dim/2]
 *   s<i>.proj [Ds][ds*D] mat, s<i>.proj_t [ds*D][Ds] mat    OrthogonalLinear folded
 *   s<i>.in_scale [1], s<i>.res_scale [Ls+1]
 *   l<g>.ff1.up/dn, .ff2.up/dn mat + .b                     SwishR feed-forwards
 *   l<g>.att.norm, .qk [2H*qd][Ds], .vg [3H*vd][Ds], .o [Ds][H*vd] mat + .b
 *   l<g>.conv.in [2Ds][Ds], .dw [Ds][K], .dw.b, .wm [Ds], .out [Ds][Ds] mat + .b
 *   l<g>.norm [Ds]; optional l<g>.film.w [2Ds][L], .film.b [2Ds]
 *   enc.out_norm [2]                                        scalar [scale, eps]
 *   lang.embed [n_langs+1][L]                               slot 0 = auto
 *   fusion.w0_x [FH][D] mat, .w0_l [FH][L], .b0 [FH], .w1 [D][FH] mat, .b1 [D]
 *   dec.embed [V+1][P] f32; dec.l0.wx, .wh [4P][P] mat, .b [4P]
 *   joint.enc.w [J][D], .pred.w [J][P], .out.w [O][J] mat + .b   O = up16(V+1)
 *   vad.*                                                   Silero VAD
 *
 * -------------------------------------------------------------- haas-tdt --
 *
 * Third Intelligence's Haas TDT ("haas-tdt", docs/HAAS.md;
 * tools/piquito_tools/haas.py writes it): Parakeet TDT's mel preprocessor,
 * 24-layer FastConformer encoder (with RelPositionalEncoding's
 * xscaling = sqrt(d_model) folded into sub.out.{w,b}), ReLU TDT joint and
 * Silero VAD, paired with a 2-layer Kimi Delta Attention (KDA) prediction
 * network, an optional learned `intended` (`--clean`) mode vector, and a
 * byte-fallback SentencePiece vocabulary (PK_PIECE_BYTE + NeMo punctuation).
 * Metadata carries `languages`, `license`, `source_sha256` and `pktito_min`.
 *
 * Params: Parakeet TDT's params above, plus:
 *   xscaling                              0 or 1 (folded into sub.out.{w,b})
 *   kda_heads kda_head_dim kda_v_dim      H, kh (multiple of 16), vh (multiple of 32)
 *   kda_conv kda_final_norm               ShortConv taps W, 0 or 1
 *   has_clean_mode                        0 or 1 (dec.mode.clean present)
 *   late_frames                           0 to 16: the encoder frames these
 *                                         weights write a token after its
 *                                         sound, measured (tools/wordtimes.py)
 *                                         and taken back from its times
 *
 * Tensors: Parakeet TDT's mel.*, pos.freq, sub.*, l<i>.*, joint.* and vad.*,
 * with dec.* replaced by (K = H*kh, Vd = H*vh,
 * I = up16(2K + Vd + 2vh + H)):
 *   dec.embed [V+1][P] f32                row V (blank) is zeros
 *   dec.mode.clean [P] f32                present when has_clean_mode == 1
 *   dec.l<i>.norm.w, .b [P] f32
 *   dec.l<i>.in [I][P] q8                [q; k; v; f0; g0; b_raw], zero-padded
 *   dec.l<i>.conv [2K+Vd][W] f32          causal ShortConv taps for q, k, v
 *   dec.l<i>.f1 [K][vh] q8
 *   dec.l<i>.g1 [Vd][vh] q8, .g1.b [Vd] f32
 *   dec.l<i>.a [H] f32                    exp(A_log) > 0
 *   dec.l<i>.dt_bias [K] f32
 *   dec.l<i>.o_norm [vh] f32
 *   dec.l<i>.o_proj [P][Vd] q8
 *   dec.norm.w, .b [P] f32                present when kda_final_norm == 1
 */
#ifndef PK_PKF_H
#define PK_PKF_H

#include <stdint.h>

#define PK_MAGIC    0x01464b50u   /* "PKF\1" read as a little-endian u32 */
#define PK_VERSION  1
#define PK_ALIGN    64            /* every tensor, from the start of the file */
#define PK_NAME     48            /* bytes in a tensor name, its NUL included */
#define PK_KEY      32            /* bytes in a param key, its NUL included */
#define PK_QR       16            /* rows in a q8 panel */
#define PK_QG       4             /* inputs in a q8 group */

enum { PK_F32 = 0, PK_Q8 = 1, PK_I32 = 2, PK_BF16 = 3, PK_U32 = 4, PK_NTYPES };
enum { PK_PARAM_U32 = 0, PK_PARAM_I32 = 1, PK_PARAM_F32 = 2 };
enum { PK_PIECE_NORMAL = 1, PK_PIECE_UNKNOWN = 2, PK_PIECE_CONTROL = 3,
       PK_PIECE_USER = 4, PK_PIECE_UNUSED = 5,
       PK_PIECE_BYTE = 6 };       /* one byte, a part of a character: "cohere-asr" and "haas-tdt" */

typedef struct {
    uint32_t magic, version;
    char     arch[32];            /* NUL-terminated: "parakeet-tdt", "haas-tdt", "sortformer", "redimnet2", "cohere-asr", "qwen3-asr" or "gigaam-rnnt" */
    char     name[64];            /* NUL-terminated: "parakeet-tdt-0.6b-v2" */
    uint32_t n_params, n_tensors;
    uint64_t params_off, tensors_off;
    uint64_t vocab_off, vocab_size;
    uint64_t meta_off, meta_size;
    uint64_t data_off;            /* where tensors may begin: past every table */
    uint64_t file_bytes;          /* the whole file, so a truncation is caught at once */
    uint8_t  digest[32];          /* SHA-256 of the bytes from data_off on, for tools */
    uint8_t  reserved[256 - 8 - 32 - 64 - 8 - 8 * 8 - 32];
} pk_header;

typedef struct {
    char     key[PK_KEY];         /* NUL-terminated, NUL-padded */
    uint32_t kind;                /* PK_PARAM_* */
    union { uint32_t u; int32_t i; float f; } v;
} pk_param;

typedef struct {
    char     name[PK_NAME];       /* NUL-terminated, NUL-padded */
    uint32_t type;                /* PK_F32, PK_Q8, in a "cohere-asr" file PK_I32 or PK_BF16,
                                     in a "qwen3-asr" file PK_U32 */
    uint32_t ndim;                /* 1 or 2 */
    uint32_t dims[2];             /* rows, cols; cols is 1 when ndim is 1 */
    uint64_t offset;              /* from the start of the file, PK_ALIGN-aligned */
    uint64_t bytes;               /* 4 rows cols for f32, i32 and u32, rows cols for q8, 2 for bf16 */
    uint64_t reserved[2];         /* zero */
} pk_tensor;

_Static_assert(sizeof(pk_header) == 256, "pk_header is 256 bytes");
_Static_assert(sizeof(pk_param) == 40, "pk_param is 40 bytes");
_Static_assert(sizeof(pk_tensor) == 96, "pk_tensor is 96 bytes");

#endif /* PK_PKF_H */
