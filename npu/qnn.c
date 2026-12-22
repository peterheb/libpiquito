/* npu/qnn.h through QNN's C API. The graph is core/encoder.c's arithmetic
 * written as QNN ops, with the HTP's layout: the subsampling's images
 * [1][time][frequency][channels], as encoder.c's rows already are, and
 * then the stream [T][d_model]. Each matrix is a FullyConnected op on the
 * model's own int8 weights, a scale an output row as the .pkf has them,
 * the rows unpacked from the file's panels (the NPU takes its activations
 * in fp16 against them); everything else a float tensor, which the HTP
 * holds and computes in fp16.
 *
 * The HTP runs fixed shapes, so the graph takes one length, padded with
 * zeros, and four masks for the input's true length (made in
 * pk_qnn_encode): as tools/ane/encoder.py does for the Neural Engine, the
 * subsampling zeroes the frames past each stage's end before the next
 * stage's convolution sees them, the attention gives the keys past the end
 * no weight, and the convolution module zeroes them before its depthwise
 * convolution, so every real frame is what the unpadded input gives (up
 * to fp16). And as there:
 *
 *  - the residual stream is carried divided by PK_QNN_SCALE, which fp16
 *    holds where the stream's own size (about 300 inside a layer, squared
 *    in a norm's variance) it may not: each block's last matrix and each
 *    layer's output norm scaled to match, and each norm's epsilon by the
 *    scale's square, which leaves every norm's output what it was;
 *  - the attention's position term is the query turned rather than the
 *    scores shifted: in each (sin, cos) pair of frequency w, the encoding
 *    of position i - j is that of j turned through i w, so
 *        (q_i + v) . W_pos pe(i - j) = qr_i . pe(j)
 *    with qr_i = R(i)^T W_pos^T (q_i + v) (tools/ane/encoder.py's
 *    docstring has the algebra), and pe(j) less its mean over j, which the
 *    softmax doesn't see and fp16 holds nearer. Here a head at a time: one
 *    product of the head's q_i + v with W_pos^T and with it again with each
 *    (sin, cos) pair of columns swapped, [T][2 d_model]; the turn's tables
 *    multiplied in; one product with pe twice over, which adds the halves
 *    as it goes. For the eight heads together, as the Neural Engine has
 *    it, the same arithmetic took half the NPU's time, and so a head at a
 *    time saves a third of it (tools/qnn/CLIMB.md, 2026-11-02);
 *  - the attention's 1/sqrt(dk) is folded into K's scales and into pe.
 */
#include <assert.h>              /* the HTP headers' static_assert */
#ifdef _WIN32
#include <wchar.h>
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpGraph.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnInterface.h"
#include "QnnOpDef.h"

#include "env.h"
#include "gigaam.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "qnn.h"
#include "vmath.h"

#define PK_QNN_SCALE 8.0f        /* tools/ane/encoder.py's --scale: a power of two, exact */
#define PK_QNN_FRAMES 3072       /* 30.72 s */
#define PK_QNN_CO_FF_SCALE 16.0f /* SwiGLU up / 16, down * 16: prevents fp16 overflow */
#define PK_QNN_CO_QK_SCALE 32.0f /* att.q/k * 32 before QK-RMSNorm: avoids fp16 subnormals */
#define PK_QNN_MAX_OUT 3         /* x, plus hc and hb alignment taps for Cohere */
#define PK_QNN_MAX_IO  (5 + PK_QNN_MAX_OUT)

typedef Qnn_ErrorHandle_t (*get_providers_fn)(const QnnInterface_t ***, uint32_t *);

struct pk_qnn {
    /* One call at a time on the graph and its buffers (in, out, buf, x)
     * and its clock vote: GigaAM's run sends chunk i + 1's call from a
     * thread of its own (asr.c, ga_qnn_chunks) while chunk i's retries
     * encode on this thread (pk_retry_run), and two calls at once would
     * write each other's inputs and read each other's frames. A retry
     * waits here for the call out, as Cohere's joins its pool. */
    pthread_mutex_t run;
    void *lib;
    QNN_INTERFACE_VER_TYPE q;
    Qnn_LogHandle_t log;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
    Qnn_ContextHandle_t context;
    Qnn_GraphHandle_t graph;
    uint32_t n_mels, d, T0, T1, T2, T3;
    uint32_t layers;             /* the encoder's layers it runs: all, but for checking */
    uint32_t n_out;              /* 1 (Parakeet / no align) or 3 (Cohere with align taps) */
    int is_cohere;               /* 1 for Cohere Transcribe 2, 0 for Parakeet */
    int is_gigaam;               /* 1 for GigaAM Multilingual v2 (make_gigaam_graph) */
    uint32_t n_cond;             /* GigaAM's language input's length (pk_gigaam_cond_len) */
    int other;                   /* compiled for another chip (PIQUITO_QNN_TARGET): kept, not run */
    char chip[32];               /* the NPU its graph is for, in PIQUITO_QNN_TARGET's words; "" where QNN names none */
    Qnn_Tensor_t in[5], out[PK_QNN_MAX_OUT]; /* mel, masks, keys' bias; x[, hc, hb] */
    float *buf[5], *x[PK_QNN_MAX_OUT];       /* their data */
    QnnHtpDevice_PerfInfrastructure_t *perf; /* the HTP's clocks, voted for (vote) */
    uint32_t power;              /* the vote's power config, 0 for none */
    char names[PK_QNN_MAX_IO][16];           /* in's and out's names and shapes, their own */
    uint32_t dims[PK_QNN_MAX_IO][4];
};

/* in[0..4] then out[0..n_out-1]: the graph's inputs and outputs */
static Qnn_Tensor_t *io(pk_qnn *e, int k) { return k < 5 ? &e->in[k] : &e->out[k - 5]; }
static uint32_t io_count(const pk_qnn *e) { return 5u + e->n_out; }

/* io(e, k)'s rank, and its shape into d, the dims past the rank zero: the
 * features [1][T0][n_mels][1], padded with zeros; the subsampling's two
 * masks, [1][T1][1][1] and [1][T2][1][1]; the convolution module's
 * [T3][1]; the keys' bias [1][1][T3]; and out[0..n_out-1], [T3][d_model].
 * GigaAM's (make_gigaam_graph): the features; their mask [1][T0][1][1];
 * the second convolution's [1][T1][1][1]; the 40 ms frames' [T2][1]; the
 * language [1][n_cond]; and out, [T2][d_model]. make_graph makes the
 * inputs so, pk_qnn_open's buffers are these sizes, and a compiled graph's
 * file is held to them (check_head) */
static uint32_t io_shape(const pk_qnn *e, int k, uint32_t d[4]) {
    if (e->is_gigaam) {
        const uint32_t g[6][4] = {
            { 1, e->T0, e->n_mels, 1 }, { 1, e->T0, 1, 1 }, { 1, e->T1, 1, 1 },
            { e->T2, 1, 0, 0 },         { 1, e->n_cond, 0, 0 }, { e->T2, e->d, 0, 0 },
        };
        static const uint32_t grank[6] = { 4, 4, 4, 2, 2, 2 };
        const int gi = k < 5 ? k : 5;
        memcpy(d, g[gi], sizeof g[gi]);
        return grank[gi];
    }
    const uint32_t s[6][4] = {
        { 1, e->T0, e->n_mels, 1 }, { 1, e->T1, 1, 1 }, { 1, e->T2, 1, 1 },
        { e->T3, 1, 0, 0 },         { 1, 1, e->T3, 0 }, { e->T3, e->d, 0, 0 },
    };
    static const uint32_t rank[6] = { 4, 4, 4, 2, 3, 2 };
    const int idx = k < 5 ? k : 5;
    memcpy(d, s[idx], sizeof s[idx]);
    return rank[idx];
}

/* e's lengths for model m, taking frames feature frames (0, PK_QNN_FRAMES),
 * and its layers, every one */
static void lengths(pk_qnn *e, const pk_model *m, uint32_t frames) {
    e->n_mels = m->n_mels;
    e->d = m->d_model;
    e->T0 = frames ? frames : PK_QNN_FRAMES;
    e->T1 = (e->T0 + 1) / 2, e->T2 = (e->T1 + 1) / 2, e->T3 = (e->T2 + 1) / 2;
    e->layers = m->n_layers;
    e->is_cohere = m->co != NULL;
    e->is_gigaam = m->ga != NULL;
    e->n_cond = e->is_gigaam ? pk_gigaam_cond_len(m) : 0;
    e->n_out = (e->is_cohere && m->co->has_align) ? 3u : 1u;
}

/* the inputs' and outputs' names and shapes copied into e, from the
 * builder's memory, which goes when the graph is compiled */
static void own_io(pk_qnn *e) {
    const int n = (int)io_count(e);
    for (int k = 0; k < n; k++) {
        Qnn_Tensor_t *t = io(e, k);
        snprintf(e->names[k], sizeof e->names[k], "%s", t->v1.name ? t->v1.name : "");
        memcpy(e->dims[k], t->v1.dimensions, t->v1.rank * sizeof(uint32_t));
        t->v1.name = e->names[k];
        t->v1.dimensions = e->dims[k];
    }
}

/* ------------------------------------------------------------ logging --- */

/* QNN's messages: its errors since the call err reports on, joined, kept
 * for err - the first is often the cause and the last QNN's summary
 * ("Request feature arch with value 79 unsupported", then "Failed to
 * create context from binary", for a V79's graph on a V73) - and every
 * message at PIQUITO_QNN_LOG's level or below on stderr (1 errors, 2
 * warnings, 3 info, 4 verbose, 5 debug). A thread's own: two
 * transcribers' QNN calls, or the chip asked beside a transcription, each
 * keep theirs */
static _Thread_local char last_error[512];

static void log_cb(const char *fmt, QnnLog_Level_t level, uint64_t ts, va_list ap) {
    (void)ts;
    char line[512];
    vsnprintf(line, sizeof line, fmt, ap);
    if (level == QNN_LOG_LEVEL_ERROR) {
        size_t n = strlen(last_error), k = strcspn(line, "\n");
        if (n && n + 2 < sizeof last_error) {
            memcpy(last_error + n, "; ", 2);
            n += 2;
        }
        if (k > sizeof last_error - 1 - n)
            k = sizeof last_error - 1 - n;
        memcpy(last_error + n, line, k);
        last_error[n + k] = 0;
    }
    if ((int)level <= pk_env_int("PIQUITO_QNN_LOG", 0))
        fprintf(stderr, "qnn: %s%s", line, line[0] && line[strlen(line) - 1] == '\n' ? "" : "\n");
}

static int fail(char *err, size_t errlen, const char *what, Qnn_ErrorHandle_t e) {
    if (err && errlen)
        snprintf(err, errlen, "%s failed (QNN error %lu)%s%s", what, (unsigned long)(e & 0xffff),
                 last_error[0] ? ": " : "", last_error);
    return -1;
}

/* ---------------------------------------------------------- profiling --- */

/* PIQUITO_QNN_PROFILE=1: QNN's detailed profile of compiling the graph and
 * of each run, an event a line on stderr - "qnn-prof", its depth among the
 * events, its type, unit (1 us, 3 cycles), value and name - the ops named
 * for their block and type (op_name). (The HTP's own linting level crashed
 * the NPU's process on this graph: tools/qnn/CLIMB.md, 2026-11-02.)
 * PIQUITO_QNN_PROFILE=optrace: the same, and the compile writes the graph's
 * schematic, encoder_schematic.bin in the working directory, from which
 * Qualcomm's qnn-profile-viewer lays out a chunk's ops in time, the chunk
 * run with qnn-net-run's optrace (tools/qnn/CLIMB.md, 2026-11-03) */
static Qnn_ProfileHandle_t profile(const pk_qnn *e, int compile) {
    const int v = pk_env_int("PIQUITO_QNN_PROFILE", 0);       /* 1, or 2 for optrace (core/env.c) */
    Qnn_ProfileHandle_t p = NULL;
    if (v && e->q.profileCreate(e->backend, QNN_PROFILE_LEVEL_DETAILED, &p))
        p = NULL;
    if (p && compile && v == 2) {
        QnnProfile_Config_t c = QNN_PROFILE_CONFIG_INIT;
        c.option = QNN_PROFILE_CONFIG_OPTION_ENABLE_OPTRACE;
        c.enableOptrace = 1;
        const QnnProfile_Config_t *cl[] = { &c, NULL };
        if (!e->q.profileSetConfig || e->q.profileSetConfig(p, cl))
            fprintf(stderr, "qnn: this QNN writes no schematic\n");
    }
    return p;
}

static void print_events(const pk_qnn *e, const QnnProfile_EventId_t *ev, uint32_t n, int depth) {
    for (uint32_t i = 0; i < n; i++) {
        QnnProfile_EventData_t d = QNN_PROFILE_EVENT_DATA_INIT;
        const QnnProfile_EventId_t *sub = NULL;
        uint32_t nsub = 0;
        if (e->q.profileGetEventData(ev[i], &d))
            continue;
        fprintf(stderr, "qnn-prof %d %u %u %llu %s\n", depth, (unsigned)d.type, (unsigned)d.unit,
                (unsigned long long)d.value, d.identifier ? d.identifier : "");
        if (!e->q.profileGetSubEvents(ev[i], &sub, &nsub))
            print_events(e, sub, nsub, depth + 1);
    }
}

static void profile_done(const pk_qnn *e, Qnn_ProfileHandle_t p) {
    const QnnProfile_EventId_t *ev = NULL;
    uint32_t n = 0;
    if (!p)
        return;
    if (!e->q.profileGetEvents(p, &ev, &n))
        print_events(e, ev, n, 0);
    e->q.profileFree(p);
}

/* -------------------------------------------------------- the builder --- */

/* A tensor of the graph being made, and its shape */
typedef struct {
    Qnn_Tensor_t t;
    uint32_t rank, d[4];
} val;

/* What making the graph holds until QNN has compiled it: every name,
 * shape and array made here, freed together after */
typedef struct {
    pk_qnn *e;
    void **mem;
    size_t nmem, cap;
    uint32_t count;              /* tensors and ops made: their names */
    const char *block;           /* the block whose ops are being made, in their names */
    Qnn_ErrorHandle_t status;    /* the first failure, and its call */
    const char *failed;
} build;

static void *keep(build *b, size_t bytes) {
    if (b->nmem == b->cap) {
        size_t cap = b->cap ? 2 * b->cap : 256;
        void **mem = realloc(b->mem, cap * sizeof *mem);
        if (!mem) {
            if (!b->status)
                b->status = QNN_COMMON_ERROR_MEM_ALLOC, b->failed = "memory";
            return NULL;
        }
        b->mem = mem;
        b->cap = cap;
    }
    void *p = calloc(1, bytes ? bytes : 1);
    if (p)
        b->mem[b->nmem++] = p;
    else if (!b->status)
        b->status = QNN_COMMON_ERROR_MEM_ALLOC, b->failed = "memory";
    return p;
}

static void build_free(build *b) {
    for (size_t i = 0; i < b->nmem; i++)
        free(b->mem[i]);
    free(b->mem);
}

static char *name(build *b) {
    char *s = keep(b, 16);
    if (s)
        snprintf(s, 16, "t%u", b->count++);
    return s;
}

/* an op's name: its block, its type and a number, which QNN's profile
 * reports it by (PIQUITO_QNN_PROFILE) */
static char *op_name(build *b, const char *type) {
    char *s = keep(b, 48);
    if (s)
        snprintf(s, 48, "%s_%s_%u", b->block, type, b->count++);
    return s;
}

/* A tensor of type and data type dt, of rank and shape d; data its
 * contents for a static one, which must last until the graph is compiled */
static val tensor(build *b, Qnn_TensorType_t type, Qnn_DataType_t dt, uint32_t rank, const uint32_t *d,
                  const void *data, size_t bytes) {
    val v = { QNN_TENSOR_INIT, rank, { 0 } };
    memcpy(v.d, d, rank * sizeof *d);
    uint32_t *dims = keep(b, rank * sizeof *dims);
    char *nm = name(b);
    if (b->status)
        return v;
    memcpy(dims, d, rank * sizeof *dims);
    v.t.v1.name = nm;
    v.t.v1.type = type;
    v.t.v1.dataType = dt;
    v.t.v1.rank = rank;
    v.t.v1.dimensions = dims;
    v.t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    if (data) {
        v.t.v1.clientBuf.data = (void *)data;     /* QNN only reads it */
        v.t.v1.clientBuf.dataSize = (uint32_t)bytes;
    }
    Qnn_ErrorHandle_t e = b->e->q.tensorCreateGraphTensor(b->e->graph, &v.t);
    if (e && !b->status)
        b->status = e, b->failed = "tensorCreateGraphTensor";
    return v;
}

static size_t count(uint32_t rank, const uint32_t *d) {
    size_t n = 1;
    for (uint32_t i = 0; i < rank; i++)
        n *= d[i];
    return n;
}

/* an intermediate float tensor */
static val native(build *b, uint32_t rank, const uint32_t *d) {
    return tensor(b, QNN_TENSOR_TYPE_NATIVE, QNN_DATATYPE_FLOAT_32, rank, d, NULL, 0);
}

/* a float constant: data lasts until the graph is compiled (the model's
 * own, or kept) */
static val constant(build *b, uint32_t rank, const uint32_t *d, const float *data) {
    return tensor(b, QNN_TENSOR_TYPE_STATIC, QNN_DATATYPE_FLOAT_32, rank, d, data,
                  count(rank, d) * sizeof(float));
}

/* n floats of the model's, times k, as a constant of rank 1 */
static val scaled(build *b, const float *x, uint32_t n, float k) {
    float *c = keep(b, n * sizeof *c);
    if (c)
        for (uint32_t i = 0; i < n; i++)
            c[i] = x[i] * k;
    return constant(b, 1, &n, c ? c : x);
}

/* Element (r, k) of a model matrix: the .pkf keeps them in panels of 16
 * rows, 4 inputs of each row together (core/pkf.h, PK_Q8), the shape
 * SDOT multiplies; QNN takes them a row at a time */
static int8_t q8_at(const pk_q8 *w, uint32_t r, uint32_t k) {
    return w->q[((size_t)(r / PK_QR) * (w->cols / PK_QG) + k / PK_QG) * (PK_QR * PK_QG) +
                (r % PK_QR) * PK_QG + k % PK_QG];
}

/* rows [r0, r0 + n) of a model matrix as int8 weights [n][cols], row-major,
 * row r's scale its own times k */
static val weights(build *b, const pk_q8 *w, uint32_t r0, uint32_t n, float k) {
    val v = { QNN_TENSOR_INIT, 2, { n, w->cols } };
    uint32_t *dims = keep(b, 2 * sizeof *dims);
    Qnn_ScaleOffset_t *so = keep(b, n * sizeof *so);
    int8_t *q = keep(b, (size_t)n * w->cols);
    char *nm = name(b);
    if (b->status)
        return v;
    dims[0] = n;
    dims[1] = w->cols;
    for (uint32_t i = 0; i < n; i++) {
        so[i] = (Qnn_ScaleOffset_t){ w->s[r0 + i] * k, 0 };
        for (uint32_t c = 0; c < w->cols; c++)
            q[(size_t)i * w->cols + c] = q8_at(w, r0 + i, c);
    }
    v.t.v1.name = nm;
    v.t.v1.type = QNN_TENSOR_TYPE_STATIC;
    v.t.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
    v.t.v1.rank = 2;
    v.t.v1.dimensions = dims;
    v.t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    v.t.v1.clientBuf.data = q;
    v.t.v1.clientBuf.dataSize = n * w->cols;
    v.t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    v.t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.axis = 0;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets = n;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.scaleOffset = so;
    Qnn_ErrorHandle_t e = b->e->q.tensorCreateGraphTensor(b->e->graph, &v.t);
    if (e && !b->status)
        b->status = e, b->failed = "tensorCreateGraphTensor (int8 weights)";
    return v;
}

static Qnn_Param_t scalar_bool(const char *nm, int v) {
    Qnn_Param_t p = { .paramType = QNN_PARAMTYPE_SCALAR, .name = nm };
    p.scalarParam.dataType = QNN_DATATYPE_BOOL_8;
    p.scalarParam.bool8Value = (uint8_t)(v != 0);
    return p;
}

static Qnn_Param_t scalar_f32(const char *nm, float v) {
    Qnn_Param_t p = { .paramType = QNN_PARAMTYPE_SCALAR, .name = nm };
    p.scalarParam.dataType = QNN_DATATYPE_FLOAT_32;
    p.scalarParam.floatValue = v;
    return p;
}

/* a parameter of 32-bit integers of type dt in the shape d of the given
 * rank */
static Qnn_Param_t int_param(build *b, const char *nm, Qnn_DataType_t dt, uint32_t rank, const uint32_t *d,
                             const void *v) {
    const size_t n = count(rank, d);
    uint32_t *c = keep(b, n * sizeof *c);
    if (c)
        memcpy(c, v, n * sizeof *c);
    val t = tensor(b, QNN_TENSOR_TYPE_STATIC, dt, rank, d, c, n * sizeof *c);
    Qnn_Param_t p = { .paramType = QNN_PARAMTYPE_TENSOR, .name = nm };
    p.tensorParam = t.t;
    return p;
}

static Qnn_Param_t ints(build *b, const char *nm, uint32_t rank, const uint32_t *d, const uint32_t *v) {
    return int_param(b, nm, QNN_DATATYPE_UINT_32, rank, d, v);
}

static Qnn_Param_t scalar_u32(const char *nm, uint32_t v) {
    Qnn_Param_t p = { .paramType = QNN_PARAMTYPE_SCALAR, .name = nm };
    p.scalarParam.dataType = QNN_DATATYPE_UINT_32;
    p.scalarParam.uint32Value = v;
    return p;
}

/* an op of QNN's own package on the inputs, into out */
static void node(build *b, const char *type, const val *in, uint32_t nin, const val *out,
                 Qnn_Param_t *par, uint32_t npar) {
    Qnn_Tensor_t ins[16], outs[1] = { out->t };
    for (uint32_t i = 0; i < nin; i++)
        ins[i] = in[i].t;
    char *nm = op_name(b, type);
    if (b->status)
        return;
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    op.v1.name = nm;
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = type;
    op.v1.numOfParams = npar;
    op.v1.params = par;
    op.v1.numOfInputs = nin;
    op.v1.inputTensors = ins;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = outs;
    Qnn_ErrorHandle_t e = b->e->q.graphAddNode(b->e->graph, op);
    if (e && !b->status)
        b->status = e, b->failed = type;
}

/* ------------------------------------------------------------- the ops --- */

/* Each op adds its node as it is called, and it and its tensors are named
 * by how many came before (build's count): the graph is the order of the
 * calls, and QNN compiles another order to another binary. C leaves the
 * order of a call's arguments, and of an initializer's elements, to the
 * compiler - gcc 15 evaluated make_graph's arguments last first, clang 21
 * first first - so no call here takes more than one argument that adds to
 * the graph: the others are made before it, in the order the code reads,
 * and a gcc build and a clang build compile the same binary
 * (tools/qnn/CLIMB.md, 2026-11-03). */

/* x [..][in] W^T, plus bias where there is one: [..][rows] */
static val fc(build *b, val x, const pk_q8 *w, uint32_t r0, uint32_t rows, float k, const val *bias) {
    val in[3] = { x, weights(b, w, r0, rows, k) };
    if (bias)
        in[2] = *bias;
    uint32_t d[2] = { (uint32_t)(count(x.rank, x.d) / w->cols), rows };
    val y = native(b, 2, d);
    node(b, QNN_OP_FULLY_CONNECTED, in, bias ? 3 : 2, &y, NULL, 0);
    return y;
}

/* x [..][in] W^T for a float constant W [out][in]: [..][out] */
static val fc_const(build *b, val x, val w) {
    const uint32_t d[2] = { (uint32_t)(count(x.rank, x.d) / w.d[1]), w.d[0] };
    val y = native(b, 2, d);
    val in[2] = { x, w };
    node(b, QNN_OP_FULLY_CONNECTED, in, 2, &y, NULL, 0);
    return y;
}

/* an element-wise op of two, broadcast to the first's shape */
static val binary(build *b, const char *type, val x, val y) {
    val z = native(b, x.rank, x.d);
    val in[2] = { x, y };
    node(b, type, in, 2, &z, NULL, 0);
    return z;
}

static val add(build *b, val x, val y) { return binary(b, QNN_OP_ELEMENT_WISE_ADD, x, y); }
static val mul(build *b, val x, val y) { return binary(b, QNN_OP_ELEMENT_WISE_MULTIPLY, x, y); }

static val sigmoid(build *b, val x) {
    val y = native(b, x.rank, x.d);
    node(b, QNN_OP_SIGMOID, &x, 1, &y, NULL, 0);
    return y;
}

static val silu(build *b, val x) { return mul(b, x, sigmoid(b, x)); }

static val relu(build *b, val x) {
    val y = native(b, x.rank, x.d);
    node(b, QNN_OP_RELU, &x, 1, &y, NULL, 0);
    return y;
}

static val reshape(build *b, val x, uint32_t rank, const uint32_t *d) {
    val y = native(b, rank, d);
    node(b, QNN_OP_RESHAPE, &x, 1, &y, NULL, 0);
    return y;
}

/* rank 3, axes 0 and 1 swapped */
static val swap01(build *b, val x) {
    const uint32_t d[3] = { x.d[1], x.d[0], x.d[2] }, perm[3] = { 1, 0, 2 }, n = 3;
    val y = native(b, 3, d);
    Qnn_Param_t p = ints(b, QNN_OP_TRANSPOSE_PARAM_PERM, 1, &n, perm);
    node(b, QNN_OP_TRANSPOSE, &x, 1, &y, &p, 1);
    return y;
}

/* x [T][D] as [H][T][dk] */
static val heads(build *b, val x, uint32_t H) {
    const uint32_t d[3] = { x.d[0], H, x.d[1] / H };
    return swap01(b, reshape(b, x, 3, d));
}

/* and back */
static val unheads(build *b, val x) {
    val t = swap01(b, x);
    const uint32_t d[2] = { t.d[0], t.d[1] * t.d[2] };
    return reshape(b, t, 2, d);
}

/* x [lo[0], hi[0]) [lo[1], hi[1]) .. on each of its axes */
static val slice(build *b, val x, const uint32_t *lo, const uint32_t *hi) {
    uint32_t d[4], dr[2] = { x.rank, 3 };
    int32_t r[12];
    for (uint32_t i = 0; i < x.rank; i++) {
        d[i] = hi[i] - lo[i];
        r[3 * i] = (int32_t)lo[i], r[3 * i + 1] = (int32_t)hi[i], r[3 * i + 2] = 1;
    }
    val y = native(b, x.rank, d);
    Qnn_Param_t p = int_param(b, QNN_OP_STRIDED_SLICE_PARAM_RANGES, QNN_DATATYPE_INT_32, 2, dr, r);
    node(b, QNN_OP_STRIDED_SLICE, &x, 1, &y, &p, 1);
    return y;
}

/* n tensors of one shape but on axis, end to end along it */
static val concat(build *b, const val *x, uint32_t n, uint32_t axis) {
    uint32_t d[4];
    memcpy(d, x[0].d, sizeof d);
    d[axis] = 0;
    for (uint32_t i = 0; i < n; i++)
        d[axis] += x[i].d[axis];
    val y = native(b, x[0].rank, d);
    Qnn_Param_t p = scalar_u32(QNN_OP_CONCAT_PARAM_AXIS, axis);
    node(b, QNN_OP_CONCAT, x, n, &y, &p, 1);
    return y;
}

/* x [..][m][k] times y [..][k][n], or y [..][n][k] with ty: [..][m][n] */
static val matmul(build *b, val x, val y, int ty) {
    val z = { QNN_TENSOR_INIT, x.rank, { 0 } };
    memcpy(z.d, x.d, sizeof z.d);
    z.d[x.rank - 1] = ty ? y.d[y.rank - 2] : y.d[y.rank - 1];
    z = native(b, z.rank, z.d);
    Qnn_Param_t p[2] = { scalar_bool(QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN0, 0),
                         scalar_bool(QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1, ty) };
    val in[2] = { x, y };
    node(b, QNN_OP_MAT_MUL, in, 2, &z, p, 2);
    return z;
}

static val softmax(build *b, val x) {
    val y = native(b, x.rank, x.d);
    node(b, QNN_OP_SOFTMAX, &x, 1, &y, NULL, 0);
    return y;
}

/* over the last axis of x [T][D]: gamma and beta the model's times k, into
 * a tensor of type (the graph's output, for the last) */
static val norm(build *b, val x, const float *w, const float *bb, float k, float eps, Qnn_TensorType_t type) {
    const uint32_t D = x.d[x.rank - 1], axis = x.rank - 1, one = 1;
    val gamma = scaled(b, w, D, k);
    val beta = scaled(b, bb, D, k);
    val in[3] = { x, gamma, beta };
    val y = tensor(b, type, QNN_DATATYPE_FLOAT_32, x.rank, x.d, NULL, 0);
    Qnn_Param_t p[2] = { scalar_f32(QNN_OP_LAYER_NORM_PARAM_EPSILON, eps),
                         ints(b, QNN_OP_LAYER_NORM_PARAM_AXES, 1, &one, &axis) };
    node(b, QNN_OP_LAYER_NORM, in, 3, &y, p, 2);
    return y;
}

/* RMSNorm over the last axis of x using native QNN_OP_RMS_NORM; gamma is w * k. */
static val rms_norm(build *b, val x, const float *w, float k, float eps, Qnn_TensorType_t type) {
    const uint32_t D = x.d[x.rank - 1], axis = x.rank - 1, one = 1;
    val gamma = scaled(b, w, D, k);
    val in[2] = { x, gamma };
    val y = tensor(b, type, QNN_DATATYPE_FLOAT_32, x.rank, x.d, NULL, 0);
    Qnn_Param_t p[2] = { scalar_f32(QNN_OP_RMS_NORM_PARAM_EPSILON, eps),
                         ints(b, QNN_OP_RMS_NORM_PARAM_AXES, 1, &one, &axis) };
    node(b, QNN_OP_RMS_NORM, in, 2, &y, p, 2);
    return y;
}

/* A convolution over [1][H][W][C]: filter [kh][kw][1 or C][Co] and bias,
 * stride s both ways, padding ph before and after along H and pw along W,
 * depthwise or not */
static val conv(build *b, val x, val filt, val bias, uint32_t s, uint32_t ph, uint32_t pw, int depthwise) {
    const uint32_t kh = filt.d[0], kw = filt.d[1];
    const uint32_t d[4] = { 1, (x.d[1] + 2 * ph - kh) / s + 1, (x.d[2] + 2 * pw - kw) / s + 1, filt.d[3] };
    val y = native(b, 4, d);
    const uint32_t two = 2, two2[2] = { 2, 2 }, stride[2] = { s, s }, pad[4] = { ph, ph, pw, pw };
    Qnn_Param_t p[2];
    p[0] = ints(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D_PARAM_STRIDE : QNN_OP_CONV_2D_PARAM_STRIDE, 1, &two, stride);
    p[1] = ints(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D_PARAM_PAD_AMOUNT : QNN_OP_CONV_2D_PARAM_PAD_AMOUNT, 2, two2,
                pad);
    val in[3] = { x, filt, bias };
    node(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D : QNN_OP_CONV_2D, in, 3, &y, p, 2);
    return y;
}

/* reference's 3x3 taps, [C][9] at 3 * (time offset) + (frequency
 * offset), as a filter [3 time][3 frequency][1][C] */
static val taps3(build *b, const float *w, uint32_t C) {
    float *f = keep(b, 9 * (size_t)C * sizeof *f);
    if (f)
        for (uint32_t c = 0; c < C; c++)
            for (uint32_t k = 0; k < 9; k++)
                f[(size_t)k * C + c] = w[(size_t)c * 9 + k];
    const uint32_t d[4] = { 3, 3, 1, C };
    return constant(b, 4, d, f ? f : w);
}

/* the subsampling's 3x3 convolution of C channels, stride 2, padded 1:
 * reference's taps w and bias wb */
static val conv3(build *b, val x, const float *w, const float *wb, uint32_t C, int depthwise) {
    val filt = taps3(b, w, C), bias = constant(b, 1, &C, wb);
    return conv(b, x, filt, bias, 2, 1, 1, depthwise);
}

/* ------------------------------------------------------------- the graph --- */

typedef struct {
    val cs, pe;                  /* the turn's tables, [T3][2 D] each */
    val m3, kbias;               /* [T3][1], [1][1][T3] */
    float s, eps;                /* the stream's scale, and the norms' epsilon for it */
} common;

/* x + ff(LN x): up, SiLU, down (its 0.5 in down's weights) */
static val ff(build *b, const common *c, val x, const float *nw, const float *nb, const pk_q8 *up,
              const pk_q8 *down) {
    val h = fc(b, norm(b, x, nw, nb, 1, c->eps, QNN_TENSOR_TYPE_NATIVE), up, 0, up->rows, 1, NULL);
    return add(b, x, fc(b, silu(b, h), down, 0, down->rows, c->s, NULL));
}

/* The turn's first product for head h, as the weights of a matrix [2 D][dk]:
 * row e of W_pos^T's head h, the model's matrix as floats, and below them
 * the same rows with each (sin, cos) pair of columns swapped */
static val pos_turn(build *b, const pk_q8 *w, uint32_t h, uint32_t dk) {
    const uint32_t D = w->cols;
    float *f = keep(b, (size_t)2 * D * dk * sizeof *f);
    if (f)
        for (uint32_t e = 0; e < 2 * D; e++)
            for (uint32_t k = 0; k < dk; k++) {
                const uint32_t r = h * dk + k;
                f[(size_t)e * dk + k] = q8_at(w, r, e < D ? e : (e - D) ^ 1) * w->s[r];
            }
    const uint32_t d[2] = { 2 * D, dk };
    return constant(b, 2, d, f);
}

static val layer(build *b, const pk_model *m, const common *c, const pk_layer *L, val x, int last) {
    const uint32_t D = m->d_model, H = m->n_heads, dk = D / H, T = x.d[0], K = m->conv_kernel;
    const float sk = 1.0f / sqrtf((float)dk);

    b->block = "ff1";
    x = ff(b, c, x, L->ff1_nw, L->ff1_nb, &L->ff1_up, &L->ff1_down);

    /* attention with relative positions */
    b->block = "att";
    val n = norm(b, x, L->att_nw, L->att_nb, 1, c->eps, QNN_TENSOR_TYPE_NATIVE);
    val Q = fc(b, n, &L->q, 0, D, 1, NULL);
    val Kh = heads(b, fc(b, n, &L->k, 0, D, sk, NULL), H);       /* 1/sqrt(dk) in K */
    val Vh = heads(b, fc(b, n, &L->v, 0, D, 1, NULL), H);
    val qu = heads(b, add(b, Q, constant(b, 1, &D, L->bias_u)), H);
    val qv = add(b, Q, constant(b, 1, &D, L->bias_v));
    val ac = matmul(b, qu, Kh, 1);                                 /* [H][T][T] */
    b->block = "pos";
    val bdh[16];
    for (uint32_t h = 0; h < H; h++) {
        /* head h's columns of q + v, turned (two products with W_pos as
         * one, then the tables) and multiplied by pe */
        const uint32_t lo[2] = { 0, h * dk }, hi[2] = { T, (h + 1) * dk }, d3[3] = { 1, T, T };
        val qh = slice(b, qv, lo, hi), turn = pos_turn(b, &L->pos, h, dk);
        val u = fc_const(b, qh, turn);                                              /* [T][2D] */
        bdh[h] = reshape(b, fc_const(b, mul(b, u, c->cs), c->pe), 3, d3);           /* [1][T][T] */
    }
    val bd = concat(b, bdh, H, 0);                                 /* 1/sqrt(dk) in pe */
    b->block = "att";
    val p = softmax(b, add(b, add(b, ac, bd), c->kbias));
    val o = unheads(b, matmul(b, p, Vh, 0));                       /* [T][D] */
    x = add(b, x, fc(b, o, &L->o, 0, D, c->s, NULL));

    /* convolution module: GLU, the padding zeroed, depthwise K, SiLU. The
     * depthwise runs along the width, time there, [1][1][T][D]: along the
     * height, [1][T][1][D], a width of 1, the SM8650 took 1.96 M cycles a
     * layer for the SiLU after it to 0.41 this way, 0.77 for the depthwise
     * to 0.60 and 0.25 for the reshape into it to none, and a chunk 5.5 ms
     * longer, the SM8750's 7.0 and the X1E80100's 6.4 (tools/qnn/CLIMB.md,
     * 2026-11-03, at compile()'s P point) */
    b->block = "conv";
    n = norm(b, x, L->conv_nw, L->conv_nb, 1, c->eps, QNN_TENSOR_TYPE_NATIVE);
    val lin = fc(b, n, &L->pw1, 0, D, 1, NULL), gate = sigmoid(b, fc(b, n, &L->pw1, D, D, 1, NULL));
    val g = mul(b, mul(b, lin, gate), c->m3);
    const uint32_t d4[4] = { 1, 1, T, D }, d2[2] = { T, D }, fd[4] = { 1, K, 1, D };
    float *f = keep(b, (size_t)K * D * sizeof *f);
    if (f)
        for (uint32_t ch = 0; ch < D; ch++)
            for (uint32_t j = 0; j < K; j++)
                f[(size_t)j * D + ch] = L->dw[(size_t)ch * K + j];
    val g4 = reshape(b, g, 4, d4), filt = constant(b, 4, fd, f), bias = constant(b, 1, &D, L->dw_b);
    g = conv(b, g4, filt, bias, 1, 0, K / 2, 1);
    g = reshape(b, silu(b, g), 2, d2);
    x = add(b, x, fc(b, g, &L->pw2, 0, D, c->s, NULL));

    b->block = "ff2";
    x = ff(b, c, x, L->ff2_nw, L->ff2_nb, &L->ff2_up, &L->ff2_down);
    /* the last layer's norm unscaled: the encoder's own output */
    b->block = "out";
    return norm(b, x, L->out_nw, L->out_nb, last ? 1 : c->s, c->eps,
                last ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_NATIVE);
}

/* The turn's tables for positions 0..T-1, [T][2 D] each, in double,
 * rounded once: (-cos, cos) of j w for each pair of frequency w, then
 * (sin, sin); pe(j) less its mean over j, times 1/sqrt(dk), twice */
static void tables(const pk_model *m, uint32_t T, float *cs, float *pe) {
    const uint32_t D = m->d_model;
    const double sk = 1.0 / sqrt((double)(D / m->n_heads));
    for (uint32_t e = 0; e < D; e++) {
        const double w = m->pos_freq[e / 2];
        double mean = 0;
        for (uint32_t j = 0; j < T; j++)
            mean += (e % 2 ? cos(j * w) : sin(j * w)) / T;
        for (uint32_t j = 0; j < T; j++) {
            const size_t r = (size_t)j * 2 * D;
            pe[r + e] = pe[r + D + e] = (float)(((e % 2 ? cos(j * w) : sin(j * w)) - mean) * sk);
            cs[r + e] = (float)(e % 2 ? cos(j * w) : -cos(j * w));
            cs[r + D + e] = (float)sin(j * w);
        }
    }
}

static int make_graph(pk_qnn *e, const pk_model *m, char *err, size_t errlen) {
    build b = { e, NULL, 0, 0, 0, "sub", 0, NULL };
    const uint32_t F0 = m->n_mels, C = m->sub_channels, D = m->d_model;
    const uint32_t F1 = (F0 + 1) / 2, F2 = (F1 + 1) / 2, F3 = (F2 + 1) / 2;
    const uint32_t T2 = e->T2, T3 = e->T3;
    const float scale = (m->kda && m->kda->xscaling) ? 16.0f : PK_QNN_SCALE;
    common c;
    c.s = 1.0f / scale;
    c.eps = m->ln_eps * c.s * c.s;

    /* the inputs: the features, padded with zeros; the masks (io_shape) */
    val inputs[5];
    for (int k = 0; k < 5; k++) {
        uint32_t d[4];
        const uint32_t r = io_shape(e, k, d);
        inputs[k] = tensor(&b, QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32, r, d, NULL, 0);
        e->in[k] = inputs[k].t;
    }
    val mel = inputs[0], m1 = inputs[1], m2 = inputs[2];
    c.m3 = inputs[3], c.kbias = inputs[4];

    /* subsampling: [1][time][frequency][C] at each stage */
    val x = relu(&b, conv3(&b, mel, m->conv0_w, m->conv0_b, C, 0));
    x = mul(&b, x, m1);
    x = conv3(&b, x, m->dw1_w, m->dw1_b, C, 1);
    val pw1_b = constant(&b, 1, &C, m->pw1_b), pw2_b = constant(&b, 1, &C, m->pw2_b);
    const uint32_t d2[4] = { 1, T2, F2, C }, d3[4] = { 1, T3, F3, C }, flat[2] = { T3, F3 * C };
    x = mul(&b, reshape(&b, relu(&b, fc(&b, x, &m->sub_pw1, 0, C, 1, &pw1_b)), 4, d2), m2);
    x = conv3(&b, x, m->dw2_w, m->dw2_b, C, 1);
    x = reshape(&b, relu(&b, fc(&b, x, &m->sub_pw2, 0, C, 1, &pw2_b)), 4, d3);
    /* row t is frame t's [F3][C], sub.out's input order (encoder.c's s5).
     * The frames past the end are left as they come, not zeroed: a frame
     * of zeros has no variance, and its layer norm, with the scaled
     * epsilon (1.6e-7) below what fp16 holds, is 0 / 0, which every
     * query's attention then takes in. */
    val out_b = scaled(&b, m->out_b, D, c.s);
    x = fc(&b, reshape(&b, x, 2, flat), &m->sub_out, 0, D, c.s, &out_b);

    const uint32_t dt[2] = { T3, 2 * D };
    float *cs = keep(&b, (size_t)T3 * 2 * D * sizeof *cs), *pe = keep(&b, (size_t)T3 * 2 * D * sizeof *pe);
    if (cs && pe)
        tables(m, T3, cs, pe);
    c.cs = constant(&b, 2, dt, cs);
    c.pe = constant(&b, 2, dt, pe);

    for (uint32_t i = 0; i < e->layers && !b.status; i++)
        x = layer(&b, m, &c, &m->layers[i], x, i + 1 == m->n_layers);
    if (e->layers < m->n_layers) {
        /* the stream after fewer layers, for checking (PIQUITO_QNN_LAYERS),
         * unscaled into the output */
        float *k = keep(&b, sizeof *k);
        if (k)
            *k = scale;
        const uint32_t one = 1;
        b.block = "out";
        val y = tensor(&b, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32, x.rank, x.d, NULL, 0);
        val in[2] = { x, constant(&b, 1, &one, k) };
        node(&b, QNN_OP_ELEMENT_WISE_MULTIPLY, in, 2, &y, NULL, 0);
        x = y;
    }
    e->out[0] = x.t;

    int rc = 0;
    if (b.status)
        rc = fail(err, errlen, b.failed, b.status);
    else {
        Qnn_ProfileHandle_t prof = profile(e, 1);
        Qnn_ErrorHandle_t s = e->q.graphFinalize(e->graph, prof, NULL);
        profile_done(e, prof);
        if (s)
            rc = fail(err, errlen, "graphFinalize", s);
        else
            own_io(e);
    }
    build_free(&b);
    return rc;
}

/* ----------------------------------------------------- Cohere the graph --- */

typedef struct {
    val rc, rs;                  /* tiled full-width RoPE tables: [H][T3][dk] */
    val m3, kbias;               /* [T3][1], [1][1][T3] */
    float scale, s, eps, qk_eps; /* residual stream scale, 1/scale, rms epsilons */
} co_common;

static int co_mat_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s;
}

static val co_fc(build *b, val x, const pk_mat *mat, uint32_t r0, uint32_t rows, float k,
                 const float *bias_ptr, float bk) {
    val bv;
    const val *bp = NULL;
    if (bias_ptr) {
        bv = scaled(b, bias_ptr, rows, bk);
        bp = &bv;
    }
    return fc(b, x, &mat->q, r0, rows, k, bp);
}

/* Subsampling pointwise 1x1 conv as FP16 Conv2d so subsampling stays in 4D
 * NHWC crouton layout and fuses Conv2d + SiLU on HTP (tools/qnn/CLIMB.md). */
static val co_conv1x1(build *b, val x, const pk_mat *mat, const float *bias_ptr) {
    const uint32_t Co = mat->q.rows, Ci = mat->q.cols;
    const uint32_t fd[4] = { 1, 1, Ci, Co };
    float *f = keep(b, (size_t)Ci * Co * sizeof *f);
    if (f)
        for (uint32_t r = 0; r < Co; r++)
            for (uint32_t c = 0; c < Ci; c++)
                f[(size_t)c * Co + r] = q8_at(&mat->q, r, c) * mat->q.s[r];
    val filt = constant(b, 4, fd, f);
    val bias = constant(b, 1, &Co, bias_ptr);
    return conv(b, x, filt, bias, 1, 0, 0, 0);
}

static val co_unscale_out(build *b, val x, float scale) {
    float *k = keep(b, sizeof *k);
    if (k)
        *k = scale;
    const uint32_t one = 1;
    val sc = constant(b, 1, &one, k);
    val y = tensor(b, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32, x.rank, x.d, NULL, 0);
    val in[2] = { x, sc };
    node(b, QNN_OP_ELEMENT_WISE_MULTIPLY, in, 2, &y, NULL, 0);
    return y;
}

/* Full-width RoPE on [H][T][dk]: x * [cos|cos] + [x1|x0] * [-sin|+sin] with
 * [H][T][dk] pre-tiled tables. Halves multiplies, removes ElementWiseSubtract,
 * avoids head broadcasts, and keeps all mul/add on 32-aligned dk. */
static val co_rope_full(build *b, val x, val rc, val rs) {
    const uint32_t H = x.d[0], T = x.d[1], dk = x.d[2], half = dk / 2;
    const uint32_t lo0[3] = { 0, 0, 0 }, hi0[3] = { H, T, half };
    const uint32_t lo1[3] = { 0, 0, half }, hi1[3] = { H, T, dk };
    val x0 = slice(b, x, lo0, hi0);
    val x1 = slice(b, x, lo1, hi1);
    val swap_in[2] = { x1, x0 };
    val xswap = concat(b, swap_in, 2, 2);
    val a = mul(b, x, rc);
    val s = mul(b, xswap, rs);
    return add(b, a, s);
}

static val co_ff(build *b, const co_common *c, val x, const pk_co_ff *f, uint32_t D, uint32_t F) {
    val n = rms_norm(b, x, f->norm, 1.0f, c->eps, QNN_TENSOR_TYPE_NATIVE);
    val g0 = co_fc(b, n, &f->gate, 0, F, 1.0f, f->gate_b, 1.0f);
    val g = silu(b, g0);
    val u = co_fc(b, n, &f->up, 0, F, 1.0f / PK_QNN_CO_FF_SCALE, f->up_b, 1.0f / PK_QNN_CO_FF_SCALE);
    val gu = mul(b, g, u);
    val d = co_fc(b, gu, &f->down, 0, D, PK_QNN_CO_FF_SCALE * c->s, f->down_b, c->s);
    return add(b, x, d);
}

static val co_layer(build *b, const pk_model *m, const co_common *c, const pk_co_enc *L, val x) {
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = D / H;
    const uint32_t T = x.d[0], K = m->conv_kernel;
    const float sk = 1.0f / sqrtf((float)dk);

    b->block = "ff1";
    x = co_ff(b, c, x, &L->ff1, D, F);

    b->block = "att";
    val n = rms_norm(b, x, L->att_n, 1.0f, c->eps, QNN_TENSOR_TYPE_NATIVE);
    val Q0 = co_fc(b, n, &L->q, 0, D, PK_QNN_CO_QK_SCALE, NULL, 1.0f);
    val K0 = co_fc(b, n, &L->k, 0, D, PK_QNN_CO_QK_SCALE, NULL, 1.0f);
    val V0 = co_fc(b, n, &L->v, 0, D, 1.0f, NULL, 1.0f);
    val Vh = heads(b, V0, H);
    val Qh = heads(b, Q0, H);
    val Kh = heads(b, K0, H);
    Qh = rms_norm(b, Qh, L->qn, 1.0f, c->qk_eps, QNN_TENSOR_TYPE_NATIVE);
    Qh = co_rope_full(b, Qh, c->rc, c->rs);
    Kh = rms_norm(b, Kh, L->kn, sk, c->qk_eps, QNN_TENSOR_TYPE_NATIVE);
    Kh = co_rope_full(b, Kh, c->rc, c->rs);
    val sc = matmul(b, Qh, Kh, 1);
    val scb = add(b, sc, c->kbias);
    val p = softmax(b, scb);
    val pv = matmul(b, p, Vh, 0);
    val o = unheads(b, pv);
    val op = co_fc(b, o, &L->o, 0, D, c->s, L->o_b, c->s);
    x = add(b, x, op);

    b->block = "conv";
    n = rms_norm(b, x, L->conv_n, 1.0f, c->eps, QNN_TENSOR_TYPE_NATIVE);
    val lin = co_fc(b, n, &L->pw1, 0, D, 1.0f, L->pw1_b, 1.0f);
    val g0 = co_fc(b, n, &L->pw1, D, D, 1.0f, L->pw1_b ? L->pw1_b + D : NULL, 1.0f);
    val gate = sigmoid(b, g0);
    val lg = mul(b, lin, gate);
    val g = mul(b, lg, c->m3);
    const uint32_t d4[4] = { 1, 1, T, D }, d2[2] = { T, D }, fd[4] = { 1, K, 1, D };
    float *f = keep(b, (size_t)K * D * sizeof *f);
    if (f)
        for (uint32_t ch = 0; ch < D; ch++)
            for (uint32_t j = 0; j < K; j++)
                f[(size_t)j * D + ch] = L->dw[(size_t)ch * K + j];
    val g4 = reshape(b, g, 4, d4);
    val filt = constant(b, 4, fd, f);
    val bias = constant(b, 1, &D, L->dw_b);
    g = conv(b, g4, filt, bias, 1, 0, K / 2, 1);
    g = silu(b, g);
    g = reshape(b, g, 2, d2);
    val cp = co_fc(b, g, &L->pw2, 0, D, c->s, L->pw2_b, c->s);
    x = add(b, x, cp);

    b->block = "ff2";
    return co_ff(b, c, x, &L->ff2, D, F);
}

static int make_cohere_graph(pk_qnn *e, const pk_model *m, char *err, size_t errlen) {
    const pk_coherew *w = m->co;
    if (!co_mat_ok(&w->sub_pw1) || !co_mat_ok(&w->sub_pw2) || !co_mat_ok(&w->sub_out)) {
        snprintf(err, errlen, "Cohere QNN expects int8 encoder matrices");
        return -1;
    }
    for (uint32_t i = 0; i < e->layers; i++) {
        const pk_co_enc *L = &w->el[i];
        if (!co_mat_ok(&L->ff1.gate) || !co_mat_ok(&L->ff1.up) || !co_mat_ok(&L->ff1.down)
            || !co_mat_ok(&L->q) || !co_mat_ok(&L->k) || !co_mat_ok(&L->v) || !co_mat_ok(&L->o)
            || !co_mat_ok(&L->pw1) || !co_mat_ok(&L->pw2)
            || !co_mat_ok(&L->ff2.gate) || !co_mat_ok(&L->ff2.up) || !co_mat_ok(&L->ff2.down)) {
            snprintf(err, errlen, "Cohere QNN expects int8 encoder matrices (layer %u)", i);
            return -1;
        }
    }

    build b = { e, NULL, 0, 0, 0, "sub", 0, NULL };
    const uint32_t F0 = m->n_mels, C = m->sub_channels, D = m->d_model;
    const uint32_t H = m->n_heads, dk = D / H, half = dk / 2;
    const uint32_t F1 = (F0 + 1) / 2, F2 = (F1 + 1) / 2, F3 = (F2 + 1) / 2;
    const uint32_t T3 = e->T3;

    co_common c;
    c.scale = m->n_layers > 24 ? 8.0f : 4.0f;
    c.s = 1.0f / c.scale;
    c.eps = w->rms_eps * c.s * c.s;
    c.qk_eps = w->rms_eps * PK_QNN_CO_QK_SCALE * PK_QNN_CO_QK_SCALE;

    val inputs[5];
    for (int k = 0; k < 5; k++) {
        uint32_t d[4];
        const uint32_t r = io_shape(e, k, d);
        inputs[k] = tensor(&b, QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32, r, d, NULL, 0);
        e->in[k] = inputs[k].t;
    }
    val mel = inputs[0], m1 = inputs[1], m2 = inputs[2];
    c.m3 = inputs[3], c.kbias = inputs[4];

    /* subsampling: conv0 + SiLU -> *m1 -> dw1 -> 1x1 conv pw1 + SiLU -> *m2 ->
     * dw2 -> 1x1 conv pw2 + SiLU -> sub_out */
    val x = conv3(&b, mel, w->conv0_w, w->conv0_b, C, 0);
    x = silu(&b, x);
    x = mul(&b, x, m1);
    x = conv3(&b, x, w->dw1_w, w->dw1_b, C, 1);
    x = co_conv1x1(&b, x, &w->sub_pw1, w->pw1_b);
    x = silu(&b, x);
    x = mul(&b, x, m2);
    x = conv3(&b, x, w->dw2_w, w->dw2_b, C, 1);
    x = co_conv1x1(&b, x, &w->sub_pw2, w->pw2_b);
    x = silu(&b, x);
    const uint32_t flat[2] = { T3, F3 * C };
    x = reshape(&b, x, 2, flat);
    x = co_fc(&b, x, &w->sub_out, 0, D, c.s, w->out_b, c.s);

    /* Full-width pre-tiled [H][T3][dk] RoPE tables via vmath pk_sincosf */
    const uint32_t dr[3] = { H, T3, dk };
    float *rc = keep(&b, (size_t)H * T3 * dk * sizeof *rc);
    float *rs = keep(&b, (size_t)H * T3 * dk * sizeof *rs);
    if (rc && rs) {
        for (uint32_t t = 0; t < T3; t++) {
            for (uint32_t i = 0; i < half; i++) {
                float sv, cv;
                pk_sincosf((float)t * w->rope[i], &sv, &cv);
                for (uint32_t h = 0; h < H; h++) {
                    const size_t base = ((size_t)h * T3 + t) * dk;
                    rc[base + i] = cv;
                    rc[base + half + i] = cv;
                    rs[base + i] = -sv;
                    rs[base + half + i] = sv;
                }
            }
        }
    }
    c.rc = constant(&b, 3, dr, rc);
    c.rs = constant(&b, 3, dr, rs);

    val hc_out = { QNN_TENSOR_INIT, 0, { 0 } };
    val hb_out = { QNN_TENSOR_INIT, 0, { 0 } };
    for (uint32_t i = 0; i < e->layers && !b.status; i++) {
        x = co_layer(&b, m, &c, &w->el[i], x);
        if (e->n_out == 3 && i == w->al.ctc_layer) {
            b.block = "tap_hc";
            hc_out = co_unscale_out(&b, x, c.scale);
        }
        if (e->n_out == 3 && i == w->al.boundary_layer) {
            b.block = "tap_hb";
            hb_out = co_unscale_out(&b, x, c.scale);
        }
    }
    b.block = "out";
    if (e->layers == m->n_layers)
        x = rms_norm(&b, x, w->enc_norm, 1.0f, c.eps, QNN_TENSOR_TYPE_APP_READ);
    else
        x = co_unscale_out(&b, x, c.scale);
    e->out[0] = x.t;
    if (e->n_out == 3) {
        e->out[1] = hc_out.t;
        e->out[2] = hb_out.t;
    }

    int rc_code = 0;
    if (b.status)
        rc_code = fail(err, errlen, b.failed, b.status);
    else {
        Qnn_ProfileHandle_t prof = profile(e, 1);
        Qnn_ErrorHandle_t s = e->q.graphFinalize(e->graph, prof, NULL);
        profile_done(e, prof);
        if (s)
            rc_code = fail(err, errlen, "graphFinalize", s);
        else
            own_io(e);
    }
    build_free(&b);
    return rc_code;
}

/* ----------------------------------------------------- GigaAM the graph --- */

/* GigaAM Multilingual v2's encoder (core/gigaam.c's ga_frontend and
 * ga_encode), as tools/ane/gigaam_encoder.py writes it for the Neural
 * Engine and with its exact rewrites, in the HTP's layout: the frontend's
 * images [1][time][frequency][channels], then the stream [T][channels].
 * Every matrix is a FullyConnected op on the .pkf's own int8 weights, a
 * scale an output row; the frontend's 3x3 convolutions, the depthwise ones
 * and the vectors are float, as the .pkf keeps them.
 *
 * Its inputs (io_shape): the features [1][T0][n_mels][1], padded with
 * zeros; their mask [1][T0][1][1] and the second convolution's [1][T1][1][1],
 * which zero those convolutions' outputs past the recording, as
 * core/gigaam.c's convolutions see nothing there; the 40 ms frames' mask
 * [T2][1], from which the graph takes the 80 ms frames' (every other), the
 * keys' bias (-10000 past the end), and the convolution module's weights
 * for its mean over the valid frames; and the language, "cond" [1][N]:
 * each FiLM layer's gamma and beta and the late fusion's bias, the vectors
 * core/gigaam.c computes in float32 for a language (pk_gigaam_cond), so
 * that one graph serves `auto` and every tag. The output is the encoder's
 * frames [T2][d_model].
 *
 * The rewrites, each the same function (gigaam_encoder.py's docstring):
 *  - SwishR and SwishL, u sigmoid(u) - a x + b with u = alpha x - beta:
 *    alpha and beta folded into the matrix before them, so the graph
 *    computes u (sigmoid(u) - a / alpha), and b - a beta / alpha into the
 *    next matrix's bias (its rows' sums times it), or added where no
 *    matrix follows;
 *  - RoPE's interleaved pairs: q's and k's rows of att.qk in the order
 *    (even components, then odd) within each head, so that the rotation is
 *    of two halves, the scores being the same under one permutation of
 *    both; and the scores' 1/sqrt(64) in q's rows, a power of two;
 *  - the layer's RMSNorm(res + 0.25 (x - res)) as RMSNorm(3 res + x), its
 *    epsilon times 16;
 *  - the 80 ms stack's frame pairs: [T2][D] read as [T2/2][2 D], so that
 *    its down projection is one FullyConnected and its up projection one
 *    and a reshape back, with no transpose in this layout;
 *  - the convolution module's mean over the valid frames as a product
 *    with the mask over its sum, [1][T] [T][D]: the sum of a 27 s
 *    recording's frames reaches 8,929 (tools/ane/CLIMB.md, 2026-12-19),
 *    where fp16's steps are 8, and the weights here sum to 1.
 * Every sigmoid is (1 + tanh(x / 2)) / 2, the halves in the matrices
 * around it: the HTP's own sigmoid is off by a bias that the
 * feed-forwards' 3,840 to 4,096 hidden units add up, as Core ML's is, and
 * its tanh is not; y / (1 + exp(-x)), the Neural Engine's form, costs a
 * quarter more (270 ms a call against 217 on the S24; tools/qnn/CLIMB.md,
 * 2026-12-19). PIQUITO_QNN_SIGMOID=exp and =native
 * build the others, for measuring. */

typedef struct {
    val m40, m80;                /* the frames' masks, [T2][1] and [T3][1] */
    val kb40, kb80;              /* the keys' bias, [1][1][T] */
    val mw40, mw80;              /* the mean's weights, [1][T] */
    val rc40, rs40, rc80, rs80;  /* the rotation's tables, [H][T][dk] */
    val cond;                    /* [1][N] */
    uint32_t film_off[64];       /* each layer's gamma's place in cond, or UINT32_MAX */
    uint32_t fusion_off;         /* the fusion bias's */
    int form;                    /* GA_EXP, GA_NATIVE or GA_TANH (ga_form) */
} ga_common;

/* SwishR and SwishL (core/gigaam.c): u sigmoid(u) - a x + b, u = alpha x - beta */
static const float GA_SWISH_R[4] = { 0.683202862739563f, 0.31602001190185547f, 0.012898006476461887f,
                                     0.133248575988922f };
static const float GA_SWISH_L[4] = { 0.639521598815918f, 2.087040662765503f, 0.021007252857089043f,
                                     0.2303316444158554f };

typedef struct {
    float alpha, beta, c1, c0;   /* u = alpha x - beta; swish(x) = u (sigmoid(u) - c1) + c0 */
} ga_swish;

static ga_swish ga_fold(const float k[4]) {
    const double alpha = k[0], beta = k[1], a = k[2], bb = k[3];
    return (ga_swish){ (float)alpha, (float)beta, (float)(a / alpha), (float)(bb - a * beta / alpha) };
}

/* How the graph computes a sigmoid (PIQUITO_QNN_SIGMOID): (1 + tanh(x / 2))
 * / 2 (tanh, the default); y / (1 + exp(-x)) (exp); or the HTP's own
 * (native). Each takes its input from the matrix before it scaled by
 * ga_pre's factor, so that the half or the -1 costs no op of its own. */
enum { GA_EXP, GA_NATIVE, GA_TANH };

static int ga_form(void) {
    const char *s = getenv("PIQUITO_QNN_SIGMOID");
    return !s || !*s || !strcmp(s, "tanh") ? GA_TANH : !strcmp(s, "exp") ? GA_EXP : !strcmp(s, "native") ? GA_NATIVE : -1;
}

/* the form's word in a graph's key: none for the default's */
static const char *ga_form_name(int f) { return f == GA_NATIVE ? " native" : f == GA_EXP ? " exp" : ""; }

/* what a gate's or a swish's input is made times: -x for exp, x/2 for tanh */
static float ga_pre(const ga_common *c) { return c->form == GA_EXP ? -1.0f : c->form == GA_TANH ? 0.5f : 1.0f; }

/* what ga_gate's output is of y sigmoid(g): twice it for tanh, which the
 * matrix after it takes back */
static float ga_gate_out(const ga_common *c) { return c->form == GA_TANH ? 2.0f : 1.0f; }

/* a constant of one float */
static val num(build *b, float v) {
    float *k = keep(b, sizeof *k);
    if (k)
        *k = v;
    const uint32_t one = 1;
    return constant(b, 1, &one, k);
}

/* n floats of the graph's own, kept until it is compiled */
static float *floats(build *b, size_t n) { return keep(b, n * sizeof(float)); }

static val sub(build *b, val x, val y) { return binary(b, QNN_OP_ELEMENT_WISE_SUBTRACT, x, y); }
static val divide(build *b, val x, val y) { return binary(b, QNN_OP_ELEMENT_WISE_DIVIDE, x, y); }

static val expo(build *b, val x) {
    val y = native(b, x.rank, x.d);
    node(b, QNN_OP_ELEMENT_WISE_EXP, &x, 1, &y, NULL, 0);
    return y;
}

static val tanh_op(build *b, val x) {
    val y = native(b, x.rank, x.d);
    node(b, QNN_OP_TANH, &x, 1, &y, NULL, 0);
    return y;
}

/* 1 + exp(t) */
static val ga_denom(build *b, val t) {
    val e = expo(b, t);
    val one = num(b, 1.0f);
    return add(b, e, one);
}

/* y sigmoid(g) times ga_gate_out, p being g times ga_pre: y / (1 + exp(p)),
 * y sigmoid(p), or y + y tanh(p) */
static val ga_gate(build *b, const ga_common *c, val y, val p) {
    if (c->form == GA_EXP)
        return divide(b, y, ga_denom(b, p));
    if (c->form == GA_TANH) {
        val yt = mul(b, y, tanh_op(b, p));
        return add(b, y, yt);
    }
    return mul(b, y, sigmoid(b, p));
}

/* u (sigmoid(u) - c1), the folded swish less its constant, p being u times
 * ga_pre: with t = -u, c1 t - t / (1 + exp(t)); with h = u / 2,
 * h (1 - 2 c1 + tanh(h)); or u (sigmoid(u) - c1) */
static val ga_swish_u(build *b, const ga_common *c, val p, float c1) {
    if (c->form == GA_EXP) {
        val q = divide(b, p, ga_denom(b, p));
        val k = num(b, c1);
        val ct = mul(b, p, k);
        return sub(b, ct, q);
    }
    if (c->form == GA_TANH) {
        val th = tanh_op(b, p);
        val k = num(b, 1.0f - 2.0f * c1);
        return mul(b, p, add(b, th, k));
    }
    val sg = sigmoid(b, p);
    val k = num(b, c1);
    return mul(b, p, sub(b, sg, k));
}

/* x times one float */
static val ga_scale(build *b, val x, float k) {
    val kv = num(b, k);
    return mul(b, x, kv);
}

/* rows of a model matrix as int8 weights [n][cols]: rows[i] where rows is
 * given, else r0 + i; row i's scale its own times k[i] (k NULL: kk) */
static val weights_rows(build *b, const pk_q8 *w, const uint32_t *rows, uint32_t r0, uint32_t n, const float *k,
                        float kk) {
    val v = { QNN_TENSOR_INIT, 2, { n, w->cols } };
    uint32_t *dims = keep(b, 2 * sizeof *dims);
    Qnn_ScaleOffset_t *so = keep(b, n * sizeof *so);
    int8_t *q = keep(b, (size_t)n * w->cols);
    char *nm = name(b);
    if (b->status)
        return v;
    dims[0] = n;
    dims[1] = w->cols;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t r = rows ? rows[i] : r0 + i;
        so[i] = (Qnn_ScaleOffset_t){ w->s[r] * (k ? k[i] : kk), 0 };
        for (uint32_t col = 0; col < w->cols; col++)
            q[(size_t)i * w->cols + col] = q8_at(w, r, col);
    }
    v.t.v1.name = nm;
    v.t.v1.type = QNN_TENSOR_TYPE_STATIC;
    v.t.v1.dataType = QNN_DATATYPE_SFIXED_POINT_8;
    v.t.v1.rank = 2;
    v.t.v1.dimensions = dims;
    v.t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    v.t.v1.clientBuf.data = q;
    v.t.v1.clientBuf.dataSize = n * w->cols;
    v.t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    v.t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.axis = 0;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.numScaleOffsets = n;
    v.t.v1.quantizeParams.axisScaleOffsetEncoding.scaleOffset = so;
    Qnn_ErrorHandle_t e = b->e->q.tensorCreateGraphTensor(b->e->graph, &v.t);
    if (e && !b->status)
        b->status = e, b->failed = "tensorCreateGraphTensor (int8 weights)";
    return v;
}

/* x [..][cols] times rows of matrix mt (as weights_rows picks them and
 * scales them), plus bias [n] (the graph's floats, or NULL): [..][n] */
static val ga_fc(build *b, val x, const pk_mat *mt, const uint32_t *rows, uint32_t r0, uint32_t n, const float *k,
                 float kk, const float *bias) {
    val in[3];
    in[0] = x;
    in[1] = weights_rows(b, &mt->q, rows, r0, n, k, kk);
    if (bias)
        in[2] = constant(b, 1, &n, bias);
    const uint32_t d[2] = { (uint32_t)(count(x.rank, x.d) / mt->q.cols), n };
    val y = native(b, 2, d);
    node(b, QNN_OP_FULLY_CONNECTED, in, bias ? 3 : 2, &y, NULL, 0);
    return y;
}

/* rows [r0, r0 + n) of a model vector times k, plus add (NULL for none),
 * as the graph's floats */
static float *ga_bias(build *b, const float *v, uint32_t r0, uint32_t n, float k, float add_k, const float *add) {
    float *f = floats(b, n);
    if (f)
        for (uint32_t i = 0; i < n; i++)
            f[i] = (v ? v[r0 + i] * k : 0.0f) + (add ? add_k * add[i] : 0.0f);
    return f;
}

/* each row's sum of matrix mt as the graph has it, its int8 values times
 * their scale: what a constant c0 added to every input adds to its row */
static float *ga_rowsums(build *b, const pk_mat *mt) {
    float *f = floats(b, mt->q.rows);
    if (f)
        for (uint32_t r = 0; r < mt->q.rows; r++) {
            int64_t s = 0;
            for (uint32_t col = 0; col < mt->q.cols; col++)
                s += q8_at(&mt->q, r, col);
            f[r] = (float)((double)s * mt->q.s[r]);
        }
    return f;
}

/* A convolution over [1][H][W][C] with its padding before and after on
 * each axis: filter [kh][kw][Cin or 1][Co], stride s both ways */
static val conv_pad(build *b, val x, val filt, val bias, uint32_t s, uint32_t h0, uint32_t h1, uint32_t w0,
                    uint32_t w1, int depthwise) {
    const uint32_t kh = filt.d[0], kw = filt.d[1];
    const uint32_t d[4] = { 1, (x.d[1] + h0 + h1 - kh) / s + 1, (x.d[2] + w0 + w1 - kw) / s + 1, filt.d[3] };
    val y = native(b, 4, d);
    const uint32_t two = 2, two2[2] = { 2, 2 }, stride[2] = { s, s }, pad[4] = { h0, h1, w0, w1 };
    Qnn_Param_t p[2];
    p[0] = ints(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D_PARAM_STRIDE : QNN_OP_CONV_2D_PARAM_STRIDE, 1, &two, stride);
    p[1] = ints(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D_PARAM_PAD_AMOUNT : QNN_OP_CONV_2D_PARAM_PAD_AMOUNT, 2, two2,
                pad);
    val in[3] = { x, filt, bias };
    node(b, depthwise ? QNN_OP_DEPTH_WISE_CONV_2D : QNN_OP_CONV_2D, in, 3, &y, p, 2);
    return y;
}

/* x [lo, hi) of its axis 0, every step-th, and the whole of its others */
static val every(build *b, val x, uint32_t step) {
    uint32_t d[4], dr[2] = { x.rank, 3 };
    int32_t r[12];
    for (uint32_t i = 0; i < x.rank; i++) {
        d[i] = x.d[i];
        r[3 * i] = 0, r[3 * i + 1] = (int32_t)x.d[i], r[3 * i + 2] = 1;
    }
    d[0] = (x.d[0] + step - 1) / step;
    r[2] = (int32_t)step;
    val y = native(b, x.rank, d);
    Qnn_Param_t p = int_param(b, QNN_OP_STRIDED_SLICE_PARAM_RANGES, QNN_DATATYPE_INT_32, 2, dr, r);
    node(b, QNN_OP_STRIDED_SLICE, &x, 1, &y, &p, 1);
    return y;
}

/* Element (r, k) of a float32 matrix [rows][cols] kept in panels of 16
 * rows (core/model.c's f32t for GigaAM's fe.c2.w and fe.c3.w, the shape
 * pk_k_gemm_f32 takes) */
static float panel_at(const float *w, uint32_t cols, uint32_t r, uint32_t k) {
    return w[((size_t)(r / 16) * cols + k) * 16 + r % 16];
}

/* A frontend convolution, 3x3 over [1][time][frequency][Cin] to Co
 * channels: taps w (panels, or for Cin 1 rows [Co][9]) at (3 dt + df) Cin
 * + ic, as core/gigaam.c's im2col takes them, and bias wb, both times k
 * and the bias less kb (the swish's alpha and beta, and ga_pre, folded
 * in) */
static val ga_conv3(build *b, val x, const float *w, const float *wb, uint32_t Cin, uint32_t Co, float k, float kb,
                    uint32_t s, uint32_t t0, uint32_t t1, uint32_t f0, uint32_t f1) {
    const uint32_t K = 9 * Cin;
    float *f = floats(b, (size_t)K * Co), *bias = floats(b, Co);
    if (f && bias) {
        for (uint32_t o = 0; o < Co; o++) {
            for (uint32_t dt = 0; dt < 3; dt++)
                for (uint32_t df = 0; df < 3; df++)
                    for (uint32_t ic = 0; ic < Cin; ic++) {
                        const uint32_t col = (3 * dt + df) * Cin + ic;
                        const float v = Cin == 1 ? w[(size_t)o * 9 + col] : panel_at(w, K, o, col);
                        f[(((size_t)dt * 3 + df) * Cin + ic) * Co + o] = v * k;
                    }
            bias[o] = wb[o] * k - kb;
        }
    }
    const uint32_t fd[4] = { 3, 3, Cin, Co };
    val filt = constant(b, 4, fd, f);
    val bv = constant(b, 1, &Co, bias);
    return conv_pad(b, x, filt, bv, s, t0, t1, f0, f1, 0);
}

/* The frontend: three causal-in-time convolutions with SwishR, the first
 * two's outputs zeroed past the recording, a ConvNeXt block (a 3x3
 * depthwise convolution, a SwishL feed-forward, the residual) and the
 * projection of each frame's [F3][C3] to d_model */
static val ga_frontend(build *b, const pk_model *m, const ga_common *c, val mel, val m0, val m1) {
    const pk_gigaamw *w = m->ga;
    const ga_swish R = ga_fold(GA_SWISH_R), L = ga_fold(GA_SWISH_L);
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, D = m->d_model;
    const float pk = ga_pre(c);
    b->block = "fe";
    val x = ga_conv3(b, mel, w->fe_c1_w, w->fe_c1_b, 1, C1, R.alpha * pk, R.beta * pk, 1, 2, 0, 1, 1);
    x = ga_swish_u(b, c, x, R.c1);
    val c0 = num(b, R.c0);
    x = add(b, x, c0);
    x = mul(b, x, m0);
    x = ga_conv3(b, x, w->fe_c2_w, w->fe_c2_b, C1, C2, R.alpha * pk, R.beta * pk, 2, 1, 1, 0, 0);
    x = ga_swish_u(b, c, x, R.c1);
    c0 = num(b, R.c0);
    x = add(b, x, c0);
    x = mul(b, x, m1);
    x = ga_conv3(b, x, w->fe_c3_w, w->fe_c3_b, C2, C3, R.alpha * pk, R.beta * pk, 2, 1, 1, 0, 0);
    x = ga_swish_u(b, c, x, R.c1);
    c0 = num(b, R.c0);
    x = add(b, x, c0);
    const val r = x;
    const uint32_t T2 = x.d[1], F3 = x.d[2];

    /* the depthwise 3x3, causal in time: taps [C3][9] at 3 dt + df */
    float *f = floats(b, 9 * (size_t)C3);
    if (f)
        for (uint32_t ch = 0; ch < C3; ch++)
            for (uint32_t k = 0; k < 9; k++)
                f[(size_t)k * C3 + ch] = w->fe_dw_w[(size_t)ch * 9 + k];
    const uint32_t fd[4] = { 3, 3, 1, C3 };
    val filt = constant(b, 4, fd, f);
    val dwb = constant(b, 1, &C3, w->fe_dw_b);
    val y = conv_pad(b, x, filt, dwb, 1, 2, 0, 1, 1, 1);
    const float *b1 = ga_bias(b, w->fe_pw1_b, 0, 3 * C3, L.alpha, 0, NULL);
    float *b1m = floats(b, 3 * (size_t)C3);
    if (b1 && b1m)
        for (uint32_t i = 0; i < 3 * C3; i++)
            b1m[i] = (b1[i] - L.beta) * pk;
    y = ga_fc(b, y, &w->fe_pw1, NULL, 0, 3 * C3, NULL, L.alpha * pk, b1m);
    y = ga_swish_u(b, c, y, L.c1);
    const float *b2 = ga_bias(b, w->fe_pw2_b, 0, C3, 1.0f, L.c0, ga_rowsums(b, &w->fe_pw2));
    y = ga_fc(b, y, &w->fe_pw2, NULL, 0, C3, NULL, 1.0f, b2);
    const uint32_t d4[4] = { 1, T2, F3, C3 };
    y = reshape(b, y, 4, d4);
    x = add(b, r, y);
    /* row t is frame t's [F3][C3], fe.out's input order (f C3 + c) */
    const uint32_t flat[2] = { T2, F3 * C3 };
    x = reshape(b, x, 2, flat);
    return ga_fc(b, x, &w->fe_out, NULL, 0, D, NULL, 1.0f, w->fe_out_b);
}

/* x + dn(swishR(up x)), alpha and beta in up, c0 in dn's bias */
static val ga_ff(build *b, const ga_common *c, val x, const pk_mat *up, const float *up_b, const pk_mat *dn,
                 const float *dn_b) {
    const ga_swish R = ga_fold(GA_SWISH_R);
    const uint32_t F = up->q.rows, Ds = dn->q.rows;
    const float pk = ga_pre(c);
    float *bu = floats(b, F);
    if (bu)
        for (uint32_t i = 0; i < F; i++)
            bu[i] = (up_b[i] * R.alpha - R.beta) * pk;
    val u = ga_fc(b, x, up, NULL, 0, F, NULL, R.alpha * pk, bu);
    val h = ga_swish_u(b, c, u, R.c1);
    const float *bd = ga_bias(b, dn_b, 0, Ds, 1.0f, R.c0, ga_rowsums(b, dn));
    return add(b, x, ga_fc(b, h, dn, NULL, 0, Ds, NULL, 1.0f, bd));
}

/* RMSNorm over the last axis, a weight vector w times k (or, w NULL, k
 * alone), into a tensor of type */
static val ga_rms(build *b, val x, const float *w, float k, float eps, Qnn_TensorType_t type) {
    const uint32_t D = x.d[x.rank - 1];
    float *g = floats(b, D);
    if (g)
        for (uint32_t i = 0; i < D; i++)
            g[i] = (w ? w[i] : 1.0f) * k;
    return rms_norm(b, x, g ? g : w, 1.0f, eps, type);
}

/* One Zapformer layer, the global layer g of its stack's s: x the stream
 * [Ts][Ds], bypass the stack's sum of its layers' outputs */
static val ga_layer(build *b, const pk_model *m, const ga_common *c, uint32_t s, uint32_t g, val x, val *bypass,
                    uint32_t j) {
    const pk_gigaamw *w = m->ga;
    const pk_ga_stack *st = &w->stacks[s];
    const pk_ga_layer *L = &w->layers[g];
    const uint32_t Ds = st->dim, H = st->heads, dk = w->q_dim, K = st->kernel, Ts = x.d[0];
    const int at40 = st->ds == 1;
    const val mask = at40 ? c->m40 : c->m80, kbias = at40 ? c->kb40 : c->kb80, mw = at40 ? c->mw40 : c->mw80;
    const val rc = at40 ? c->rc40 : c->rc80, rs = at40 ? c->rs40 : c->rs80;
    const ga_swish R = ga_fold(GA_SWISH_R);
    const val lres = x;

    b->block = "ff1";
    x = ga_ff(b, c, x, &L->ff1_up, L->ff1_up_b, &L->ff1_dn, L->ff1_dn_b);

    /* attention: q and k from RMSNorm(the layer's input), v and the gates
     * from x after ff1 */
    b->block = "att";
    val n = ga_rms(b, lres, L->att_n, 1.0f, w->rms_eps, QNN_TENSOR_TYPE_NATIVE);
    uint32_t *order = keep(b, 2 * (size_t)Ds * sizeof *order);
    if (!order)
        return x;
    for (uint32_t h = 0; h < H; h++)
        for (uint32_t i = 0; i < dk; i++) {
            const uint32_t r = h * dk + (i < dk / 2 ? 2 * i : 2 * (i - dk / 2) + 1);
            order[h * dk + i] = r;
            order[Ds + h * dk + i] = Ds + r;
        }
    const float qs = 1.0f / sqrtf((float)dk);
    float *bq = floats(b, Ds), *bk = floats(b, Ds);
    if (bq && bk)
        for (uint32_t i = 0; i < Ds; i++) {
            bq[i] = L->att_qk_b[order[i]] * qs;
            bk[i] = L->att_qk_b[order[Ds + i]];
        }
    val Q = ga_fc(b, n, &L->att_qk, order, 0, Ds, NULL, qs, bq);
    val Kt = ga_fc(b, n, &L->att_qk, order + Ds, 0, Ds, NULL, 1.0f, bk);
    /* the gates' inputs times ga_pre; their outputs ga_gate_out times
     * what they gate, which att.o and the swish after the convolution
     * take back */
    const float pk = ga_pre(c), go_k = 1.0f / ga_gate_out(c);
    val v = ga_fc(b, x, &L->att_vg, NULL, 0, Ds, NULL, 1.0f, L->att_vg_b);
    val gi = ga_fc(b, x, &L->att_vg, NULL, Ds, Ds, NULL, pk, ga_bias(b, L->att_vg_b, Ds, Ds, pk, 0, NULL));
    val go = ga_fc(b, x, &L->att_vg, NULL, 2 * Ds, Ds, NULL, pk, ga_bias(b, L->att_vg_b, 2 * Ds, Ds, pk, 0, NULL));
    v = ga_gate(b, c, v, gi);
    val Qh = heads(b, Q, H);
    Qh = co_rope_full(b, Qh, rc, rs);
    val Kh = heads(b, Kt, H);
    Kh = co_rope_full(b, Kh, rc, rs);
    val Vh = heads(b, v, H);
    val sc = matmul(b, Qh, Kh, 1);
    sc = add(b, sc, kbias);
    val p = softmax(b, sc);
    val o = unheads(b, matmul(b, p, Vh, 0));
    o = ga_gate(b, c, o, go);
    x = add(b, x, ga_fc(b, o, &L->att_o, NULL, 0, Ds, NULL, go_k * go_k, L->att_o_b));

    /* the convolution module: the valid frames' mean, a depthwise
     * convolution over them, the gate, SwishR */
    b->block = "conv";
    val xc = ga_fc(b, x, &L->conv_in, NULL, 0, Ds, NULL, 1.0f, L->conv_in_b);
    val gc = ga_fc(b, x, &L->conv_in, NULL, Ds, Ds, NULL, pk, ga_bias(b, L->conv_in_b, Ds, Ds, pk, 0, NULL));
    xc = mul(b, xc, mask);
    val mean = matmul(b, mw, xc, 0);                     /* [1][Ds] */
    val wm = constant(b, 1, &Ds, L->conv_wm);
    mean = mul(b, mean, wm);
    float *f = floats(b, (size_t)K * Ds);
    if (f)
        for (uint32_t ch = 0; ch < Ds; ch++)
            for (uint32_t k = 0; k < K; k++)
                f[(size_t)k * Ds + ch] = L->conv_dw[(size_t)ch * K + k];
    const uint32_t d4[4] = { 1, 1, Ts, Ds }, d2[2] = { Ts, Ds }, fd[4] = { 1, K, 1, Ds };
    val x4 = reshape(b, xc, 4, d4);
    val filt = constant(b, 4, fd, f);
    val dwb = constant(b, 1, &Ds, L->conv_dw_b);
    val y = reshape(b, conv_pad(b, x4, filt, dwb, 1, 0, 0, K / 2, K / 2, 1), 2, d2);
    y = add(b, y, mean);
    y = ga_gate(b, c, y, gc);
    /* SwishR's u = alpha y - beta, times ga_pre */
    y = ga_scale(b, y, R.alpha * go_k * pk);
    val beta = num(b, R.beta * pk);
    y = sub(b, y, beta);
    y = ga_swish_u(b, c, y, R.c1);
    const float *bo = ga_bias(b, L->conv_out_b, 0, Ds, 1.0f, R.c0, ga_rowsums(b, &L->conv_out));
    x = add(b, x, ga_fc(b, y, &L->conv_out, NULL, 0, Ds, NULL, 1.0f, bo));

    b->block = "ff2";
    x = ga_ff(b, c, x, &L->ff2_up, L->ff2_up_b, &L->ff2_dn, L->ff2_dn_b);

    /* RMSNorm(res + 0.25 (x - res)) = RMSNorm(3 res + x), epsilon x 16 */
    b->block = "norm";
    val r3 = ga_scale(b, lres, 3.0f);
    x = ga_rms(b, add(b, r3, x), L->norm, 1.0f, 16.0f * w->rms_eps, QNN_TENSOR_TYPE_NATIVE);
    if (L->film_w && c->film_off[g] != UINT32_MAX) {
        /* x + x gamma + beta: 1 + gamma in fp16 would step by 2^-10, a
         * tenth of a typical gamma (tools/ane/CLIMB.md, 2026-12-19) */
        const uint32_t o0 = c->film_off[g];
        const uint32_t lo_g[2] = { 0, o0 }, hi_g[2] = { 1, o0 + Ds };
        const uint32_t lo_b[2] = { 0, o0 + Ds }, hi_b[2] = { 1, o0 + 2 * Ds };
        val gamma = slice(b, c->cond, lo_g, hi_g);
        val bt = slice(b, c->cond, lo_b, hi_b);
        val xg = mul(b, x, gamma);
        x = add(b, add(b, x, xg), bt);
    }
    val xs = ga_scale(b, x, st->res_scale[j + 1]);
    *bypass = add(b, *bypass, xs);
    return x;
}

/* the rotation's tables at Ts frames for H heads: [H][Ts][dk] of [cos|cos]
 * and [-sin|sin], angle t w[i] (core/vmath.h's pk_sincosf) */
static void ga_tables(build *b, const pk_gigaamw *w, uint32_t H, uint32_t Ts, val *rc, val *rs) {
    const uint32_t dk = w->q_dim, half = dk / 2, d[3] = { H, Ts, dk };
    float *c = floats(b, (size_t)H * Ts * dk), *s = floats(b, (size_t)H * Ts * dk);
    if (c && s)
        for (uint32_t t = 0; t < Ts; t++)
            for (uint32_t i = 0; i < half; i++) {
                float sv, cv;
                pk_sincosf((float)t * w->rope[i], &sv, &cv);
                for (uint32_t h = 0; h < H; h++) {
                    const size_t at = ((size_t)h * Ts + t) * dk;
                    c[at + i] = c[at + half + i] = cv;
                    s[at + i] = -sv;
                    s[at + half + i] = sv;
                }
            }
    *rc = constant(b, 3, d, c);
    *rs = constant(b, 3, d, s);
}

/* a mask [T][1]'s keys' bias [1][1][T], (m - 1) 10000, and the mean's
 * weights [1][T], m over its sum */
static void ga_mask_uses(build *b, val m, val *kbias, val *mw) {
    const uint32_t T = m.d[0], d3[3] = { 1, 1, T }, d2[2] = { 1, T };
    val k = ga_scale(b, reshape(b, m, 3, d3), 10000.0f);
    val off = num(b, -10000.0f);
    *kbias = add(b, k, off);
    val row = reshape(b, m, 2, d2);
    const uint32_t one = 1;
    const uint32_t dsum[2] = { 1, 1 };
    val sum = native(b, 2, dsum);
    Qnn_Param_t p[2] = { ints(b, QNN_OP_REDUCE_SUM_PARAM_AXES, 1, &one, &one),
                         scalar_bool(QNN_OP_REDUCE_SUM_PARAM_KEEP_DIMS, 1) };
    node(b, QNN_OP_REDUCE_SUM, &row, 1, &sum, p, 2);
    *mw = divide(b, row, sum);
}

/* One stack: its down projection (at 80 ms, of frame pairs), its layers,
 * and its up projection of their outputs' weighted sum added to its input */
static val ga_stack(build *b, const pk_model *m, const ga_common *c, uint32_t s, val x) {
    const pk_gigaamw *w = m->ga;
    const pk_ga_stack *st = &w->stacks[s];
    const uint32_t D = m->d_model, T2 = x.d[0];
    b->block = "proj";
    val sres = x, h;
    if (st->ds == 1)
        h = ga_fc(b, x, &st->proj, NULL, 0, st->dim, NULL, 1.0f, NULL);
    else {
        /* the stream past the recording zeroed, as ga_encode does before
         * the 80 ms stack; then frame pairs, proj's column j D + d frame 2t
         * + j's channel d */
        x = mul(b, x, c->m40);
        sres = x;
        const uint32_t pairs[2] = { T2 / 2, 2 * D };
        h = ga_fc(b, reshape(b, x, 2, pairs), &st->proj, NULL, 0, st->dim, NULL, 1.0f, NULL);
    }
    val bypass = ga_scale(b, h, st->res_scale[0]);
    x = ga_scale(b, h, st->in_scale[0]);
    for (uint32_t j = 0; j < st->layers && !b->status; j++)
        x = ga_layer(b, m, c, s, st->layer0 + j, x, &bypass, j);
    b->block = "proj";
    val y = ga_fc(b, bypass, &st->proj_t, NULL, 0, st->ds * D, NULL, 1.0f, NULL);
    if (st->ds == 2) {
        /* proj_t's row j D + d is frame 2t + j's channel d */
        const uint32_t frames[2] = { T2, D };
        y = reshape(b, y, 2, frames);
    }
    return add(b, sres, y);
}

/* Whether matrix mt, which the graph reads as int8 weights of one plane
 * (weights_rows, ga_rowsums), is that: a file converted with --f32 or
 * 2:class for the encoder holds it as float32 panels or two planes, whose
 * q matt leaves empty, and weights_rows would read its NULL scales and
 * ga_fc divide by its 0 columns. 0, or -1 with which (at, what) and why in
 * err. */
static int ga_mat_ok(const pk_mat *mt, const char *at, const char *what, char *err, size_t errlen) {
    if (co_mat_ok(mt))
        return 0;
    snprintf(err, errlen, "GigaAM's QNN graph takes int8 encoder matrices of one plane, and %s%s is %s", at, what,
             mt->f ? "float32" : mt->lo.q ? "two int8 planes" : "not in the file");
    return -1;
}

/* every matrix make_gigaam_graph reads, as ga_mat_ok has them */
static int ga_mats_ok(const pk_model *m, char *err, size_t errlen) {
    const pk_gigaamw *w = m->ga;
    char at[32];
    if (ga_mat_ok(&w->fe_pw1, "", "fe.pw1.w", err, errlen) || ga_mat_ok(&w->fe_pw2, "", "fe.pw2.w", err, errlen)
        || ga_mat_ok(&w->fe_out, "", "fe.out.w", err, errlen))
        return -1;
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        snprintf(at, sizeof at, "stack %u's ", s);
        if (ga_mat_ok(&st->proj, at, "proj", err, errlen) || ga_mat_ok(&st->proj_t, at, "proj_t", err, errlen))
            return -1;
        for (uint32_t g = st->layer0; g < st->layer0 + st->layers; g++) {
            const pk_ga_layer *L = &w->layers[g];
            snprintf(at, sizeof at, "layer %u's ", g);
            if (ga_mat_ok(&L->ff1_up, at, "ff1.up", err, errlen) || ga_mat_ok(&L->ff1_dn, at, "ff1.dn", err, errlen)
                || ga_mat_ok(&L->att_qk, at, "att.qk", err, errlen) || ga_mat_ok(&L->att_vg, at, "att.vg", err, errlen)
                || ga_mat_ok(&L->att_o, at, "att.o", err, errlen) || ga_mat_ok(&L->conv_in, at, "conv.in", err, errlen)
                || ga_mat_ok(&L->conv_out, at, "conv.out", err, errlen)
                || ga_mat_ok(&L->ff2_up, at, "ff2.up", err, errlen) || ga_mat_ok(&L->ff2_dn, at, "ff2.dn", err, errlen))
                return -1;
        }
    }
    if (w->fusion_hidden && w->n_langs
        && (ga_mat_ok(&w->fusion_w0_x, "", "fusion.w0_x", err, errlen)
            || ga_mat_ok(&w->fusion_w1, "", "fusion.w1", err, errlen)))
        return -1;
    return 0;
}

static int make_gigaam_graph(pk_qnn *e, const pk_model *m, char *err, size_t errlen) {
    const pk_gigaamw *w = m->ga;
    if (w->n_stacks > PK_GA_MAX_STACKS || m->n_layers > 64 || w->q_dim % 2 || w->max_ds > 2) {
        snprintf(err, errlen, "this GigaAM's encoder is not one the QNN graph is made for");
        return -1;
    }
    for (uint32_t s = 0; s < w->n_stacks; s++)
        if (w->stacks[s].ds != 1 && (w->stacks[s].ds != 2 || e->T2 % 2)) {
            snprintf(err, errlen, "GigaAM's stack %u: frames of %u steps", s, w->stacks[s].ds);
            return -1;
        }
    if (ga_mats_ok(m, err, errlen))
        return -1;
    build b = { e, NULL, 0, 0, 0, "in", 0, NULL };
    ga_common c;
    memset(&c, 0, sizeof c);
    c.form = ga_form();
    /* the language's vectors' places in cond: gigaam.c's fill_cond order */
    uint32_t at = 0;
    for (uint32_t g = 0; g < 64; g++)
        c.film_off[g] = UINT32_MAX;
    for (uint32_t s = 0; s < w->n_stacks; s++)
        for (uint32_t l = 0; l < w->stacks[s].layers; l++) {
            const uint32_t g = w->stacks[s].layer0 + l;
            if (!w->layers[g].film_w)
                continue;
            c.film_off[g] = at;
            at += 2 * w->stacks[s].dim;
        }
    c.fusion_off = at;

    val inputs[5];
    for (int k = 0; k < 5; k++) {
        uint32_t d[4];
        const uint32_t r = io_shape(e, k, d);
        inputs[k] = tensor(&b, QNN_TENSOR_TYPE_APP_WRITE, QNN_DATATYPE_FLOAT_32, r, d, NULL, 0);
        e->in[k] = inputs[k].t;
    }
    c.m40 = inputs[3];
    c.cond = inputs[4];
    c.m80 = every(&b, c.m40, 2);
    ga_mask_uses(&b, c.m40, &c.kb40, &c.mw40);
    ga_mask_uses(&b, c.m80, &c.kb80, &c.mw80);
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        if (st->ds == 1 && !c.rc40.rank)
            ga_tables(&b, w, st->heads, e->T2, &c.rc40, &c.rs40);
        if (st->ds == 2 && !c.rc80.rank)
            ga_tables(&b, w, st->heads, e->T2 / 2, &c.rc80, &c.rs80);
    }

    val x = ga_frontend(&b, m, &c, inputs[0], inputs[1], inputs[2]);
    for (uint32_t s = 0; s < w->n_stacks && !b.status; s++)
        x = ga_stack(&b, m, &c, s, x);

    /* the output norm (one weight), and the language late fusion */
    b.block = "out";
    const float scale = w->out_norm[0], oe = w->out_norm[1] * w->out_norm[1];
    const uint32_t FH = w->fusion_hidden;
    if (!FH || !w->n_langs)
        x = ga_rms(&b, x, NULL, scale, oe, QNN_TENSOR_TYPE_APP_READ);
    else {
        x = ga_rms(&b, x, NULL, scale, oe, QNN_TENSOR_TYPE_NATIVE);
        val h = ga_fc(&b, x, &w->fusion_w0_x, NULL, 0, FH, NULL, 1.0f, NULL);
        const uint32_t lo[2] = { 0, c.fusion_off }, hi[2] = { 1, c.fusion_off + FH };
        val fb = slice(&b, c.cond, lo, hi);
        h = relu(&b, add(&b, h, fb));
        val y = ga_fc(&b, h, &w->fusion_w1, NULL, 0, m->d_model, NULL, 1.0f, w->fusion_b1);
        val out = tensor(&b, QNN_TENSOR_TYPE_APP_READ, QNN_DATATYPE_FLOAT_32, x.rank, x.d, NULL, 0);
        val in[2] = { x, y };
        node(&b, QNN_OP_ELEMENT_WISE_ADD, in, 2, &out, NULL, 0);
        x = out;
    }
    e->out[0] = x.t;

    int rc = 0;
    if (b.status)
        rc = fail(err, errlen, b.failed, b.status);
    else {
        Qnn_ProfileHandle_t prof = profile(e, 1);
        Qnn_ErrorHandle_t s = e->q.graphFinalize(e->graph, prof, NULL);
        profile_done(e, prof);
        if (s)
            rc = fail(err, errlen, "graphFinalize", s);
        else
            own_io(e);
    }
    build_free(&b);
    return rc;
}

/* ---------------------------------------------------------- the cache --- */

/* The compiled graph kept (pk_qnn_open's cache), a file the app downloads
 * for its phone's NPU: this header, then QNN's binary of the context. The
 * key is what the binary was made of: the model's checkpoint and
 * conversion as its metadata names them (source_sha256, converter), which
 * a slim file (piquito-tools slim) has byte for byte as the full file whose
 * encoder the graph holds - or, in a file without them, its own data's
 * SHA-256, the .pkf header's - and the length and layers built. The NPU
 * it was compiled for is kept too, as PIQUITO_QNN_TARGET names it, so that
 * a file of another Hexagon's is refused saying both, before QNN, whose
 * refusal names neither ("Request feature arch with value 79
 * unsupported"); and the libpiquito and the QNN that made it. The QNN is kept
 * beside the key, not in it: QNN reads an older QNN's graph and not a
 * newer one's (QAIRT 2.51's HTP backend guide, its table of SDK 2.42's
 * and 2.43's), and contextCreateFromBinary says which. PK_QNN_GRAPH's
 * number changes with this header and with the graph make_graph and
 * compile() make, so that an older one's file is made or downloaded
 * again, not run: 2 has the depthwise along the width and P point 13
 * (tools/qnn/CLIMB.md, 2026-11-03), 1 was the first the app downloaded,
 * the development's having been "pktito-qnn 1" to "pktito-qnn 6". The
 * magic keeps the project's name before Piquito, which the graphs the
 * app downloads carry. Little-endian, 616 bytes, as tools read it. */
#define PK_QNN_GRAPH        "pktito-qnn-graph 2"
#define PK_QNN_COHERE_GRAPH "pktito-qnn-cohere 1"
/* GigaAM's: cache_head's layout, its five inputs (io_shape) and one output */
#define PK_QNN_GIGAAM_GRAPH "pktito-qnn-gigaam 1"

/* the commit the Makefile built qnn.o from, for the header's made */
#ifndef PK_COMMIT
#define PK_COMMIT ""
#endif

typedef struct {
    char magic[32];              /* PK_QNN_GRAPH */
    char key[176];               /* cache_key's */
    char chip[32];               /* the NPU it was compiled for: soc,arch,vtcm,dlbc,signed */
    char made[64];               /* the libpiquito that made it: "piquito 1.0.0 e9603fd" */
    char built[64];              /* the QNN that compiled it: "v2.51.0.260929181845" */
    char names[6][16];           /* the inputs' and output's, and their ids and shapes */
    uint32_t id[6], rank[6], dims[6][4];
    uint64_t bytes;              /* the binary's, which follows */
} cache_head;
static_assert(sizeof(cache_head) == 616, "the graph file's header, as tools read it");

/* Cohere's graph file header: up to 3 outputs (x, hc, hb) -> 8 I/O tensors.
 * Little-endian, 704 bytes. */
typedef struct {
    char magic[32];              /* PK_QNN_COHERE_GRAPH */
    char key[176];
    char chip[32];
    char made[64];
    char built[64];
    uint32_t n_out, pad;         /* 1 or 3 outputs; pad = 0 */
    char names[PK_QNN_MAX_IO][16];
    uint32_t id[PK_QNN_MAX_IO], rank[PK_QNN_MAX_IO], dims[PK_QNN_MAX_IO][4];
    uint64_t bytes;
} cohere_cache_head;
static_assert(sizeof(cohere_cache_head) == 704, "Cohere graph file header");

static const char *graph_magic(const pk_qnn *e) {
    return e->is_cohere ? PK_QNN_COHERE_GRAPH : e->is_gigaam ? PK_QNN_GIGAAM_GRAPH : PK_QNN_GRAPH;
}

static size_t head_size(const pk_qnn *e) {
    return e->is_cohere ? sizeof(cohere_cache_head) : sizeof(cache_head);
}

static void cache_key(const pk_qnn *e, const pk_model *m, char *key, size_t n) {
    const char *src = pk_model_meta(m, "source_sha256"), *conv = pk_model_meta(m, "converter");
    /* GigaAM's graph with another sigmoid's form than the default's
     * (PIQUITO_QNN_SIGMOID, ga_form) is another graph */
    const char *sig = e->is_gigaam ? ga_form_name(ga_form()) : "";
    if (src && conv) {
        snprintf(key, n, "%s %s %u %u%s", src, conv, e->T0, e->layers, sig);
        return;
    }
    const pk_header *h = (const pk_header *)m->map;
    char hex[65];
    for (int i = 0; i < 32; i++)
        snprintf(hex + 2 * i, 3, "%02x", h->digest[i]);
    snprintf(key, n, "%s %u %u%s", hex, e->T0, e->layers, sig);
}

/* The Hexagon's version in a chip's words (target_words: soc,arch,...):
 * their second number, read from at most n bytes; 0 where there is none */
static unsigned hexagon(const char *w, size_t n) {
    const char *c = memchr(w, ',', n);
    unsigned v = 0;
    for (c = c ? c + 1 : w + n; c < w + n && *c >= '0' && *c <= '9'; c++)
        v = v * 10 + (unsigned)(*c - '0');
    return v;
}

/* QNN's build, as the cache keeps it */
static const char *build_id(const pk_qnn *e) {
    const char *b = NULL;
    return e->q.backendGetBuildId(&b) || !b ? "?" : b;
}

/* 1 if the n bytes at s are a string and zeros after it, as write_cache
 * leaves each of the header's (snprintf into a zeroed header) */
static int padded(const char *s, size_t n) {
    const char *z = memchr(s, 0, n);
    if (!z)
        return 0;
    while (++z < s + n)
        if (*z)
            return 0;
    return 1;
}

/* Normalized header fields extracted from either cache_head or cohere_cache_head */
typedef struct {
    char magic[32], key[176], chip[32], made[64], built[64];
    uint32_t n_io;
    char names[PK_QNN_MAX_IO][16];
    uint32_t id[PK_QNN_MAX_IO], rank[PK_QNN_MAX_IO], dims[PK_QNN_MAX_IO][4];
    uint64_t bytes;
    size_t hdr_bytes;
} parsed_head;

static int parse_head(const pk_qnn *e, const void *raw, size_t n, parsed_head *p,
                      const char *path, char *err, size_t errlen) {
    const size_t need = head_size(e);
    if (n < need) {
        snprintf(err, errlen, "%s is not a graph this libpiquito reads (%s)", path, graph_magic(e));
        return -1;
    }
    memset(p, 0, sizeof *p);
    p->hdr_bytes = need;
    if (e->is_cohere) {
        cohere_cache_head h;
        memcpy(&h, raw, sizeof h);
        if (h.pad != 0 || h.n_out != e->n_out) {
            snprintf(err, errlen, "%s: unexpected Cohere output count (%u, expected %u)", path, h.n_out, e->n_out);
            return -1;
        }
        memcpy(p->magic, h.magic, sizeof h.magic);
        memcpy(p->key, h.key, sizeof h.key);
        memcpy(p->chip, h.chip, sizeof h.chip);
        memcpy(p->made, h.made, sizeof h.made);
        memcpy(p->built, h.built, sizeof h.built);
        p->n_io = 5u + h.n_out;
        memcpy(p->names, h.names, sizeof h.names);
        memcpy(p->id, h.id, sizeof h.id);
        memcpy(p->rank, h.rank, sizeof h.rank);
        memcpy(p->dims, h.dims, sizeof h.dims);
        p->bytes = h.bytes;
    } else {
        cache_head h;
        memcpy(&h, raw, sizeof h);
        memcpy(p->magic, h.magic, sizeof h.magic);
        memcpy(p->key, h.key, sizeof h.key);
        memcpy(p->chip, h.chip, sizeof h.chip);
        memcpy(p->made, h.made, sizeof h.made);
        memcpy(p->built, h.built, sizeof h.built);
        p->n_io = 6u;
        memcpy(p->names, h.names, sizeof h.names);
        memcpy(p->id, h.id, sizeof h.id);
        memcpy(p->rank, h.rank, sizeof h.rank);
        memcpy(p->dims, h.dims, sizeof h.dims);
        p->bytes = h.bytes;
    }
    return 0;
}

/* A compiled graph's file held to what e reads for m, before QNN sees a
 * byte of its binary (docs/MEMORY_SAFETY.md): head the first n bytes of a
 * file of size bytes, path its name for err. 0, or -1 and why in err */
static int check_head(const pk_qnn *e, const pk_model *m, const void *head, size_t n, uint64_t size,
                      const char *path, char *err, size_t errlen) {
    parsed_head h;
    if (parse_head(e, head, n, &h, path, err, errlen))
        return -1;
    char want_magic[32] = { 0 }, want_key[176] = { 0 };
    snprintf(want_magic, sizeof want_magic, "%s", graph_magic(e));
    cache_key(e, m, want_key, sizeof want_key);
    if (memcmp(h.magic, want_magic, sizeof h.magic)) {
        snprintf(err, errlen, "%s is not a graph this libpiquito reads (%s)", path, graph_magic(e));
        return -1;
    }
    if (memcmp(h.key, want_key, sizeof h.key)) {
        snprintf(err, errlen, "%s is the graph of another model, length or layers", path);
        return -1;
    }
    if (!padded(h.chip, sizeof h.chip) || !padded(h.made, sizeof h.made) || !padded(h.built, sizeof h.built)) {
        snprintf(err, errlen, "%s: its header's chip, made or built is not a string padded with zeros", path);
        return -1;
    }
    if (h.chip[0] && e->chip[0] && hexagon(h.chip, sizeof h.chip) != hexagon(e->chip, sizeof e->chip)) {
        snprintf(err, errlen, "%s is the graph of the NPU %s, and this one is %s", path, h.chip, e->chip);
        return -1;
    }
    for (int k = 0; k < (int)h.n_io; k++) {
        uint32_t d[4];
        const uint32_t r = io_shape(e, k, d);
        int twice = 0;
        for (int j = 0; j < k; j++)
            twice |= h.id[j] == h.id[k] || !strncmp(h.names[j], h.names[k], sizeof h.names[k]);
        if (!h.names[k][0] || !padded(h.names[k], sizeof h.names[k]) || twice) {
            snprintf(err, errlen, "%s: its input or output %d has no name and id of its own", path, k);
            return -1;
        }
        if (h.rank[k] != r || memcmp(h.dims[k], d, sizeof d)) {
            snprintf(err, errlen, "%s: its input or output %d is not the shape of libpiquito's buffer for it", path, k);
            return -1;
        }
    }
    if (h.bytes == 0 || h.bytes >= (uint64_t)1 << 32 || h.bytes + h.hdr_bytes != size) {
        snprintf(err, errlen, "%s: its header says %llu bytes of graph, in a file of %llu", path,
                 (unsigned long long)h.bytes, (unsigned long long)size);
        return -1;
    }
    return 0;
}

/* For a graph the NPU refused, on Windows: 1, and into what which of this
 * QNN's skel and .cat isn't beside QnnHtp.dll, where ADSP_LIBRARY_PATH
 * names no folder for them. Without both the NPU runs its driver's own
 * older QNN, which says only "Can't read future blob" (snappy, QNN 2.51:
 * tools/qnn/CLIMB.md, 2026-11-08); named first, ahead of QNN's words,
 * which an error buffer of 256 may not hold */
static int no_skel(const pk_qnn *e, const char *path, char *what, size_t n) {
#ifdef _WIN32
    unsigned arch;
    char name[2][32];
    wchar_t p[MAX_PATH + 32];
    const DWORD k = GetModuleFileNameW((HMODULE)e->lib, p, MAX_PATH);
    wchar_t *slash = k && k < MAX_PATH ? wcsrchr(p, L'\\') : NULL;
    if (!slash || getenv("ADSP_LIBRARY_PATH") || sscanf(e->chip, "%*u,%u", &arch) != 1)
        return 0;
    snprintf(name[0], sizeof name[0], "libQnnHtpV%uSkel.so", arch);
    snprintf(name[1], sizeof name[1], "libqnnhtpv%u.cat", arch);
    int miss = 0;
    for (int i = 0; i < 2; i++)
        if (MultiByteToWideChar(CP_UTF8, 0, name[i], -1, slash + 1, 32) && GetFileAttributesW(p) == INVALID_FILE_ATTRIBUTES)
            miss |= 1 << i;
    if (!miss)
        return 0;
    snprintf(what, n, "%s: no %s%s%s beside QnnHtp.dll: contextCreateFromBinary", path, miss & 1 ? name[0] : "",
             miss == 3 ? " or " : "", miss & 2 ? name[1] : "");
    return 1;
#else
    (void)e, (void)path, (void)what, (void)n;
    return 0;
#endif
}

/* 0 if the cache held this graph and the NPU took it; -1, and why in err */
static int read_cache(pk_qnn *e, const pk_model *m, const char *path, char *err, size_t errlen) {
    last_error[0] = 0;
    FILE *f = pk_os_fopen(path, "rb");
    if (!f) {
        snprintf(err, errlen, "no compiled graph at %s", path);
        return -1;
    }
    const int64_t size = pk_os_file_size(f);
    unsigned char raw[sizeof(cohere_cache_head)];
    const size_t need = head_size(e);
    const size_t n = size > 0 ? fread(raw, 1, need, f) : 0;
    parsed_head h;
    if (check_head(e, m, raw, n, size > 0 ? (uint64_t)size : 0, path, err, errlen)
        || parse_head(e, raw, n, &h, path, err, errlen)) {
        fclose(f);
        return -1;
    }
    void *bin = NULL;
    int rc = -1;
    Qnn_ErrorHandle_t s;
    char what[512];
    if (!(bin = malloc(h.bytes)) || fread(bin, 1, h.bytes, f) != h.bytes)
        snprintf(err, errlen, "%s: its graph could not be read", path);
    else if ((s = e->q.contextCreateFromBinary(e->backend, e->device, NULL, bin, h.bytes, &e->context, NULL))) {
        if (!no_skel(e, path, what, sizeof what))
            snprintf(what, sizeof what, "%s, compiled by QNN %s, in QNN %s: contextCreateFromBinary", path,
                     h.built, build_id(e));
        fail(err, errlen, what, s);
    } else if ((s = e->q.graphRetrieve(e->context, "encoder", &e->graph)))
        fail(err, errlen, "graphRetrieve", s);
    else {
        /* the header's names and ids, checked; the shapes libpiquito's own,
         * which the header's are */
        for (int k = 0; k < (int)h.n_io; k++) {
            Qnn_Tensor_t *t = io(e, k);
            *t = (Qnn_Tensor_t)QNN_TENSOR_INIT;
            memcpy(e->names[k], h.names[k], sizeof e->names[k]);
            t->v1.id = h.id[k];
            t->v1.name = e->names[k];
            t->v1.type = k < 5 ? QNN_TENSOR_TYPE_APP_WRITE : QNN_TENSOR_TYPE_APP_READ;
            t->v1.dataType = QNN_DATATYPE_FLOAT_32;
            t->v1.rank = io_shape(e, k, e->dims[k]);
            t->v1.dimensions = e->dims[k];
            t->v1.memType = QNN_TENSORMEMTYPE_RAW;
        }
        rc = 0;
    }
    if (rc && e->context) {
        e->q.contextFree(e->context, NULL);
        e->context = NULL;
    }
    free(bin);
    fclose(f);
    return rc;
}

/* 1 if a graph may be written over what is at path: nothing, or a graph
 * file of libpiquito's that read_cache had no use for - one of another of its
 * formats, or of this one for this model, length, layers and chip - and
 * never another file, such as a model's, nor another model's or chip's
 * graph, which another run may want (a second PIQUITO_QNN_TARGET's) */
static int replaceable(const pk_qnn *e, const pk_model *m, const char *path) {
    FILE *f = pk_os_fopen(path, "rb");
    if (!f)
        return 1;
    unsigned char raw[sizeof(cohere_cache_head)];
    const size_t need = head_size(e);
    const size_t n = fread(raw, 1, need, f);
    fclose(f);
    const char *magic = (const char *)raw;
    if (n < 32 || strncmp(magic, "pktito-qnn", 10))
        return 0;
    if (strncmp(magic, graph_magic(e), 32))
        return 1;
    char key[176];
    cache_key(e, m, key, sizeof key);
    return n == need && !strncmp((const char *)raw + 32, key, 176)
           && !strncmp((const char *)raw + 208, e->chip, 32);
}

/* the compiled graph written to path, for the next time: into path.tmp,
 * renamed over path once whole, where replaceable allows. A failure only
 * costs the next time its compile */
static void write_cache(pk_qnn *e, const pk_model *m, const char *path) {
    Qnn_ContextBinarySize_t n = 0, got = 0;
    if (!replaceable(e, m, path)) {
        if (pk_env_int("PIQUITO_QNN_LOG", 0))
            fprintf(stderr, "qnn: %s kept: not a graph of this model and chip to write over\n", path);
        return;
    }
    if (e->q.contextGetBinarySize(e->context, &n) || n == 0)
        return;
    const size_t len = strlen(path);
    char *tmp = malloc(len + sizeof ".tmp");
    void *bin = malloc(n);
    FILE *f = NULL;
    if (tmp && bin) {
        memcpy(tmp, path, len);
        memcpy(tmp + len, ".tmp", sizeof ".tmp");
        f = pk_os_fopen(tmp, "wb");
    }
    if (f) {
        int ok = !e->q.contextGetBinary(e->context, bin, n, &got) && got > 0;
        if (ok) {
            if (e->is_cohere) {
                cohere_cache_head h;
                memset(&h, 0, sizeof h);
                snprintf(h.magic, sizeof h.magic, "%s", PK_QNN_COHERE_GRAPH);
                cache_key(e, m, h.key, sizeof h.key);
                snprintf(h.chip, sizeof h.chip, "%s", e->chip);
                snprintf(h.made, sizeof h.made, "piquito %s%s%s", PIQUITO_VERSION, *PK_COMMIT ? " " : "", PK_COMMIT);
                snprintf(h.built, sizeof h.built, "%s", build_id(e));
                h.n_out = e->n_out;
                const int nio = (int)io_count(e);
                for (int k = 0; k < nio; k++) {
                    const Qnn_Tensor_t *t = io(e, k);
                    memcpy(h.names[k], e->names[k], sizeof h.names[k]);
                    h.id[k] = t->v1.id;
                    h.rank[k] = t->v1.rank;
                    memcpy(h.dims[k], e->dims[k], sizeof h.dims[k]);
                }
                h.bytes = got;
                ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(bin, 1, got, f) == got;
            } else {
                cache_head h;
                memset(&h, 0, sizeof h);
                snprintf(h.magic, sizeof h.magic, "%s", graph_magic(e));
                cache_key(e, m, h.key, sizeof h.key);
                snprintf(h.chip, sizeof h.chip, "%s", e->chip);
                snprintf(h.made, sizeof h.made, "piquito %s%s%s", PIQUITO_VERSION, *PK_COMMIT ? " " : "", PK_COMMIT);
                snprintf(h.built, sizeof h.built, "%s", build_id(e));
                for (int k = 0; k < 6; k++) {
                    const Qnn_Tensor_t *t = io(e, k);
                    memcpy(h.names[k], e->names[k], sizeof h.names[k]);
                    h.id[k] = t->v1.id;
                    h.rank[k] = t->v1.rank;
                    memcpy(h.dims[k], e->dims[k], sizeof h.dims[k]);
                }
                h.bytes = got;
                ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(bin, 1, got, f) == got;
            }
        }
        ok = !fclose(f) && ok;
        if (!ok || pk_os_rename(tmp, path))
            pk_os_remove(tmp);
    }
    free(tmp);
    free(bin);
}

int pk_qnn_check(const pk_model *m, uint32_t frames, const char *chip, const void *head, size_t n,
                 uint64_t size, char *err, size_t errlen) {
    pk_qnn *e = calloc(1, sizeof *e);
    if (!e) {
        snprintf(err, errlen, "out of memory");
        return -1;
    }
    lengths(e, m, frames);
    snprintf(e->chip, sizeof e->chip, "%s", chip ? chip : "");
    const int rc = check_head(e, m, head, n, size, "the file", err, errlen);
    free(e);
    return rc;
}

/* ------------------------------------------------------------ the NPU --- */

/* The transcriber's own power config, for vote(), where the HTP has the
 * infrastructure (a PC's emulation has none); destroyed with the device */
static void power(pk_qnn *e) {
    QnnDevice_Infrastructure_t infra = NULL;
    if (e->q.deviceGetInfrastructure(&infra) || !infra)
        return;
    QnnHtpDevice_PerfInfrastructure_t *perf = &((QnnHtpDevice_Infrastructure_t *)infra)->perfInfra;
    uint32_t id = 0;
    if (perf->createPowerConfigId && perf->setPowerConfig && perf->destroyPowerConfigId &&
        !perf->createPowerConfigId(0, 0, &id) && id)
        e->perf = perf, e->power = id;
}

/* The HTP's clocks voted up for a run, and down after it: chapter 1 of
 * Alice's bench took the Googlebook's X1E80100 12.35 s without the vote
 * and 4.16 s with it, the S24's SM8650 2.9 to 3.4 s either way
 * (tools/qnn/CLIMB.md, "The clock vote, measured"). Held from the open to
 * the free, the vote took the Googlebook 4.05 s, but an app keeps its
 * transcriber for the process's life, and the DSP would be kept from
 * sleeping through all of the app's idle time. Up is QAIRT 2.51's HTP
 * guide's burst: DCVS off, sleep disabled at a sleep latency of 40 us, the
 * bus and core at their highest corners. Down is the guide's released
 * state, which its lower profiles fall to between runs: DCVS on, a sleep
 * latency of 65535 us and the lowest corners, the clocks DCVS's and the
 * DSP's other clients' again. The guide's burst also asks for an RPC
 * control latency of 100 us and polls for each run's end: neither made a
 * run faster, and the polling cost up to 1.6 s of system time a bench */
static void vote(pk_qnn *e, int up) {
    if (!e->power)
        return;
    /* zeros, then each its option: the SDK's
     * QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT means the same, but
     * leaves out the braces of its union's struct, which gcc's -Wall
     * warns of */
    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = { 0 };
    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
    QnnHtpPerfInfrastructure_DcvsV3_t *v = &dcvs.dcvsV3Config;
    const QnnHtpPerfInfrastructure_VoltageCorner_t corner =
        up ? DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER : DCVS_VOLTAGE_VCORNER_MIN_VOLTAGE_CORNER;
    v->contextId = e->power;
    v->setDcvsEnable = 1, v->dcvsEnable = !up;
    v->powerMode = up ? QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE
                      : QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_POWER_SAVER_MODE;
    v->setSleepLatency = 1, v->sleepLatency = up ? 40 : 65535;
    v->setSleepDisable = 1, v->sleepDisable = up;
    v->setBusParams = 1;
    v->busVoltageCornerMin = v->busVoltageCornerTarget = v->busVoltageCornerMax = corner;
    v->setCoreParams = 1;
    v->coreVoltageCornerMin = v->coreVoltageCornerTarget = v->coreVoltageCornerMax = corner;
    const QnnHtpPerfInfrastructure_PowerConfig_t *cfg[] = { &dcvs, NULL };
    e->perf->setPowerConfig(e->power, cfg);
}

/* ------------------------------------------------------- the platform --- */

/* The chip QNN compiles for, where it is not the one QNN runs on: a PC's
 * QNN has no NPU to ask (deviceGetPlatformInfo is the phone's alone), so it
 * is told one - the SoC and its Hexagon, as Qualcomm's own
 * qnn-context-binary-generator tells it, and the chip's description as
 * the phone's QNN gives it - and the graph it compiles is kept in the
 * cache for that phone to read back (pk_qnn_open). */
typedef struct {
    QnnHtpDevice_DeviceInfoExtension_t ext;
    QnnDevice_CoreInfo_t core;
    QnnDevice_HardwareDeviceInfo_t hw;
    QnnDevice_PlatformInfo_t info;
    QnnHtpDevice_CustomConfig_t soc, arch;
    QnnDevice_Config_t cfg[3];
    const QnnDevice_Config_t *list[4];
} target;

/* PIQUITO_QNN_TARGET=soc,arch,vtcm,dlbc,signed - QnnTypes.h's
 * QNN_SOC_MODEL_ number, the Hexagon version, its VTCM in MB, and whether
 * it has DLBC and a signed PD, as the phone's QNN gives them
 * (platform_log): 1 with t made from it, 0 without one, -1 for one that
 * doesn't parse */
static int target_from_env(target *t) {
    const char *v = getenv("PIQUITO_QNN_TARGET");
    unsigned soc, arch, vtcm, dlbc, sig;
    if (!v)
        return 0;
    if (sscanf(v, "%u,%u,%u,%u,%u", &soc, &arch, &vtcm, &dlbc, &sig) != 5)
        return -1;
    memset(t, 0, sizeof *t);
    t->ext.devType = QNN_HTP_DEVICE_TYPE_ON_CHIP;
    t->ext.onChipDevice.vtcmSize = vtcm;
    t->ext.onChipDevice.socModel = soc;
    t->ext.onChipDevice.signedPdSupport = sig != 0;
    t->ext.onChipDevice.dlbcSupport = dlbc != 0;
    t->ext.onChipDevice.arch = (QnnHtpDevice_Arch_t)arch;
    t->core = (QnnDevice_CoreInfo_t)QNN_DEVICE_CORE_INFO_INIT;
    t->core.v1.coreId = 0;
    t->core.v1.coreType = QNN_HTP_CORE_TYPE_NSP;
    t->hw = (QnnDevice_HardwareDeviceInfo_t)QNN_DEVICE_HARDWARE_DEVICE_INFO_INIT;
    t->hw.v1.deviceId = 0;
    t->hw.v1.deviceType = QNN_HTP_DEVICE_TYPE_ON_CHIP;
    t->hw.v1.numCores = 1;
    t->hw.v1.cores = &t->core;
    t->hw.v1.deviceInfoExtension = (QnnDevice_DeviceInfoExtension_t)&t->ext;
    t->info = (QnnDevice_PlatformInfo_t)QNN_DEVICE_PLATFORM_INFO_INIT;
    t->info.version = QNN_DEVICE_PLATFORM_INFO_VERSION_1;
    t->info.v1.numHwDevices = 1;
    t->info.v1.hwDevices = &t->hw;
    t->soc.option = QNN_HTP_DEVICE_CONFIG_OPTION_SOC;
    t->soc.socModel = soc;
    t->arch.option = QNN_HTP_DEVICE_CONFIG_OPTION_ARCH;
    t->arch.arch.deviceId = 0;
    t->arch.arch.arch = (QnnHtpDevice_Arch_t)arch;
    for (int k = 0; k < 3; k++)
        t->cfg[k] = (QnnDevice_Config_t)QNN_DEVICE_CONFIG_INIT;
    t->cfg[0].option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    t->cfg[0].customConfig = &t->soc;
    t->cfg[1].option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    t->cfg[1].customConfig = &t->arch;
    t->cfg[2].option = QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO;
    t->cfg[2].hardwareInfo = &t->info;
    for (int k = 0; k < 3; k++)
        t->list[k] = &t->cfg[k];
    t->list[3] = NULL;
    return 1;
}

/* An HTP on the chip in PIQUITO_QNN_TARGET's words: soc,arch,vtcm,dlbc,signed */
static void target_words(const QnnHtpDevice_DeviceInfoExtension_t *x, char *out, size_t n) {
    snprintf(out, n, "%u,%u,%zu,%d,%d", x->onChipDevice.socModel, (unsigned)x->onChipDevice.arch,
             x->onChipDevice.vtcmSize, x->onChipDevice.dlbcSupport, x->onChipDevice.signedPdSupport);
}

/* PIQUITO_QNN_LOG: the chip as its QNN says, a device a line on stderr,
 * with the PIQUITO_QNN_TARGET that names it to a PC */
static void platform_log(const pk_qnn *e) {
    const QnnDevice_PlatformInfo_t *p = NULL;
    if (!pk_env_int("PIQUITO_QNN_LOG", 0) || !e->q.deviceGetPlatformInfo || e->q.deviceGetPlatformInfo(e->log, &p) || !p)
        return;
    for (uint32_t i = 0; i < p->v1.numHwDevices; i++) {
        const QnnDevice_HardwareDeviceInfoV1_t *h = &p->v1.hwDevices[i].v1;
        const QnnHtpDevice_DeviceInfoExtension_t *x = (const QnnHtpDevice_DeviceInfoExtension_t *)h->deviceInfoExtension;
        fprintf(stderr, "qnn: device %u, type %u, %u cores", h->deviceId, h->deviceType, h->numCores);
        for (uint32_t c = 0; c < h->numCores; c++)
            fprintf(stderr, "%s%u (type %u)", c ? ", " : ": ", h->cores[c].v1.coreId, h->cores[c].v1.coreType);
        if (x && x->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP) {
            char w[64];
            target_words(x, w, sizeof w);
            fprintf(stderr, "; PIQUITO_QNN_TARGET=%s", w);
        }
        fputc('\n', stderr);
    }
    if (e->q.deviceFreePlatformInfo)
        e->q.deviceFreePlatformInfo(e->log, p);
}

/* The NPU QNN runs on, in target_words' words, into out: 0; -1 where
 * QNN describes no chip (a PC's: target, above), -2 where the chip it
 * describes has no NPU */
static int own_chip(pk_qnn *e, char *out, size_t n) {
    const QnnDevice_PlatformInfo_t *p = NULL;
    if (!e->q.deviceGetPlatformInfo || e->q.deviceGetPlatformInfo(e->log, &p) || !p)
        return -1;
    int rc = -2;
    for (uint32_t i = 0; rc && i < p->v1.numHwDevices; i++) {
        const QnnHtpDevice_DeviceInfoExtension_t *x =
            (const QnnHtpDevice_DeviceInfoExtension_t *)p->v1.hwDevices[i].v1.deviceInfoExtension;
        if (x && x->devType == QNN_HTP_DEVICE_TYPE_ON_CHIP) {
            target_words(x, out, n);
            rc = 0;
        }
    }
    if (e->q.deviceFreePlatformInfo)
        e->q.deviceFreePlatformInfo(e->log, p);
    return rc;
}

#ifdef _WIN32
/* why load_htp loaded no QnnHtp.dll, for dl_why */
static _Thread_local char htp_why[3 * MAX_PATH + 64];

/* QnnHtp.dll from dir, whose first n characters are a folder and its
 * backslash; one that is there but won't load says why in htp_why */
static HMODULE htp_in(wchar_t *dir, size_t n) {
    if (n + sizeof "QnnHtp.dll" > MAX_PATH)
        return NULL;
    wcscpy(dir + n, L"QnnHtp.dll");
    HMODULE h = LoadLibraryExW(dir, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    const DWORD why = GetLastError();
    char u[3 * MAX_PATH];
    if (!h && !htp_why[0] && GetFileAttributesW(dir) != INVALID_FILE_ATTRIBUTES &&
        WideCharToMultiByte(CP_UTF8, 0, dir, -1, u, sizeof u, NULL, NULL))
        snprintf(htp_why, sizeof htp_why, "%s did not load (error %lu)", u, (unsigned long)why);
    return h;
}

/* QnnHtp.dll where Windows finds a program's own DLLs, but not in the
 * current folder: beside the module this code is in (libpiquito.dll, for
 * Python's ctypes or Node's koffi, or the program that links libpiquito.a);
 * the program's folder, System32 or one the program added; PATH's folders
 * named in full, as for a program go run or cargo run builds elsewhere
 * (examples/README.md). Its stub, skel and .cat go beside it */
static HMODULE load_htp(void) {
    static const char here = 0;
    HMODULE self = NULL, h = NULL;
    wchar_t dir[MAX_PATH + 1], *slash;
    char u[3 * MAX_PATH] = "this program";
    htp_why[0] = 0;
    DWORD n = GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                 (LPCWSTR)&here, &self)
                  ? GetModuleFileNameW(self, dir, MAX_PATH)
                  : 0;
    if (n && n < MAX_PATH && (slash = wcsrchr(dir, L'\\'))) {
        WideCharToMultiByte(CP_UTF8, 0, dir, -1, u, sizeof u, NULL, NULL);
        h = htp_in(dir, (size_t)(slash + 1 - dir));
    }
    if (!h && !(h = LoadLibraryExW(L"QnnHtp.dll", NULL, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) &&
        GetLastError() != ERROR_MOD_NOT_FOUND && !htp_why[0])
        snprintf(htp_why, sizeof htp_why, "QnnHtp.dll did not load (error %lu)", (unsigned long)GetLastError());
    n = h ? 0 : GetEnvironmentVariableW(L"PATH", NULL, 0);
    wchar_t *path = n ? malloc(n * sizeof *path) : NULL;
    if (path && GetEnvironmentVariableW(L"PATH", path, n) < n)
        for (wchar_t *d = path, *end; !h && *d; d = *end ? end + 1 : end) {
            end = d + wcscspn(d, L";");
            size_t k = (size_t)(end - d);
            /* a relative folder is the current folder's */
            if (k < 3 || k >= MAX_PATH || !((d[1] == L':' && (d[2] == L'\\' || d[2] == L'/')) || (d[0] == L'\\' && d[1] == L'\\')))
                continue;
            for (size_t i = 0; i < k; i++)
                dir[i] = d[i] == L'/' ? L'\\' : d[i];
            if (dir[k - 1] != L'\\')
                dir[k++] = L'\\';
            h = htp_in(dir, k);
        }
    free(path);
    if (!h && !htp_why[0])
        snprintf(htp_why, sizeof htp_why, "QnnHtp.dll is not beside %s%s or on PATH", u,
                 self != GetModuleHandleW(NULL) ? " or the program," : "");
    return h;
}
#endif

/* why the HTP library didn't load */
static const char *dl_why(void) {
#ifdef _WIN32
    return htp_why;
#else
    return dlerror();
#endif
}

/* QNN's HTP library loaded, and its log, backend and device made: for the
 * chip QNN runs on, or with t for the one t describes. 0, or -1 with why
 * in err */
static int open_device(pk_qnn *e, target *t, char *err, size_t errlen) {
    last_error[0] = 0;
    /* Windows on Snapdragon: QnnHtp.dll (load_htp) and beside it, for each
     * Hexagon the program serves, its stub and the DSP's skel and .cat (a
     * V73's QnnHtpV73Stub.dll, libQnnHtpV73Skel.so and libqnnhtpv73.cat) */
#ifdef _WIN32
    e->lib = (void *)load_htp();
    get_providers_fn gp = e->lib ? (get_providers_fn)(void (*)(void))GetProcAddress((HMODULE)e->lib, "QnnInterface_getProviders") : NULL;
#else
    e->lib = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    get_providers_fn gp = e->lib ? (get_providers_fn)dlsym(e->lib, "QnnInterface_getProviders") : NULL;
#endif
    const QnnInterface_t **prov = NULL;
    uint32_t np = 0;
    if (!gp || gp(&prov, &np) || np == 0 || prov[0]->apiVersion.coreApiVersion.major != QNN_API_VERSION_MAJOR) {
        snprintf(err, errlen, "no QNN HTP library: %s", e->lib ? "no provider of QNN 2" : dl_why());
        return -1;
    }
    e->q = prov[0]->QNN_INTERFACE_VER_NAME;
    Qnn_ErrorHandle_t s;
    /* QNN makes no message past the level it is given: its warnings, or
     * as far as PIQUITO_QNN_LOG asks, up to its debug messages */
    int level = pk_env_int("PIQUITO_QNN_LOG", 0);
    level = level < QNN_LOG_LEVEL_WARN ? QNN_LOG_LEVEL_WARN : level > QNN_LOG_LEVEL_DEBUG ? QNN_LOG_LEVEL_DEBUG : level;
    if (e->q.logCreate(log_cb, (QnnLog_Level_t)level, &e->log))
        e->log = NULL;
    if ((s = e->q.backendCreate(e->log, NULL, &e->backend)))
        return fail(err, errlen, "backendCreate", s);
    /* a chip named to compile for is a PC's to be told, which has no NPU
     * of its own to ask (PIQUITO_QNN_TARGET): a phone runs its own. An x86
     * build is a PC's, though its QNN describes a chip: the one it emulates
     * (30,68,4,0,0 in QNN 2.51), which no graph is compiled for */
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
    const int pc = 1;
#else
    const int pc = 0;
#endif
    char own[32];
    if (t && !pc && own_chip(e, own, sizeof own) == 0) {
        snprintf(err, errlen, "PIQUITO_QNN_TARGET names a chip for a PC to compile for, and this one has an NPU, %s", own);
        return -1;
    }
    if ((s = e->q.deviceCreate(e->log, t ? t->list : NULL, &e->device)))
        return fail(err, errlen, "deviceCreate", s);
    return 0;
}

int pk_qnn_target(char *out, size_t n, char *err, size_t errlen) {
    pk_qnn *e = calloc(1, sizeof *e);
    if (!e) {
        snprintf(err, errlen, "out of memory");
        return -1;
    }
    int rc = open_device(e, NULL, err, errlen);
    if (!rc && (rc = own_chip(e, out, n)))
        snprintf(err, errlen, rc == -1 ? "QNN describes no chip here" : "QNN finds no NPU on the chip");
    pk_qnn_free(e);
    return rc ? -1 : 0;
}

/* The graph made and compiled, into a context of its own, and kept in
 * cache where there is one: 0, or -1 with why in err */
static int compile(pk_qnn *e, const pk_model *m, const char *cache, char *err, size_t errlen) {
    Qnn_ErrorHandle_t s;
    last_error[0] = 0;           /* not a cache's refusal (read_cache) */
    if ((s = e->q.contextCreate(e->backend, e->device, NULL, &e->context)))
        return fail(err, errlen, "contextCreate", s);
    /* the compiler's highest optimization; the HTP's fp16 sigmoid of high
     * precision (SiLU's, GLU's); and at O=3 the compiler's P point 13, one
     * of the "pre-defined point[s] in the compiler's internal configuration
     * space" QNN's HTP guide leaves to be measured. With it the SM8750's
     * chunk is 94.7 ms to 134.0 without, the SM8650's 110.3 to 111.8 and the
     * X1E80100's 172.7 to 172.2, and test.wav's numbers are the same to
     * every digit (tools/qnn/CLIMB.md, 2026-11-03). What a P point does can
     * change from one QNN to the next: a new QAIRT measures them again. */
    QnnHtpGraph_CustomConfig_t opt = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT, sig = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT,
                               pp = QNN_HTP_GRAPH_CUSTOM_CONFIG_INIT;
    opt.option = QNN_HTP_GRAPH_CONFIG_OPTION_OPTIMIZATION;
    opt.optimizationOption.type = QNN_HTP_GRAPH_OPTIMIZATION_TYPE_FINALIZE_OPTIMIZATION_FLAG;
    opt.optimizationOption.floatValue = 3;
    sig.option = QNN_HTP_GRAPH_CONFIG_OPTION_HIGH_PRECISION_SIGMOID;
    sig.highPrecisionSigmoid = true;
    pp.option = QNN_HTP_GRAPH_CONFIG_OPTION_FINALIZE_CONFIG;
    pp.finalizeConfig.key = "P";
    pp.finalizeConfig.value.dataType = QNN_DATATYPE_UINT_32;
    pp.finalizeConfig.value.uint32Value = 13;
    QnnGraph_Config_t g_opt = { .option = QNN_GRAPH_CONFIG_OPTION_CUSTOM, .customConfig = &opt };
    QnnGraph_Config_t g_sig = { .option = QNN_GRAPH_CONFIG_OPTION_CUSTOM, .customConfig = &sig };
    QnnGraph_Config_t g_pp = { .option = QNN_GRAPH_CONFIG_OPTION_CUSTOM, .customConfig = &pp };
    const QnnGraph_Config_t *gcfg[4] = { &g_opt, &g_sig, &g_pp, NULL };
    if ((s = e->q.graphCreate(e->context, "encoder", gcfg, &e->graph)))
        return fail(err, errlen, "graphCreate", s);
    if (e->is_cohere   ? make_cohere_graph(e, m, err, errlen)
        : e->is_gigaam ? make_gigaam_graph(e, m, err, errlen)
                       : make_graph(e, m, err, errlen))
        return -1;
    if (cache)
        write_cache(e, m, cache);
    return 0;
}

pk_qnn *pk_qnn_open(const pk_model *m, uint32_t frames, const char *cache, char *err, size_t errlen) {
    /* a slim model has no weights to make a graph of: its graph is the
     * full file's, compiled ahead of time and read from cache */
    if (m->encoder_coreml && !cache) {
        snprintf(err, errlen, "the model leaves its encoder out: give its compiled graph's file");
        return NULL;
    }
    if (!m->ga && m->n_heads > 16) {
        snprintf(err, errlen, "the graph is made for 16 heads at most, not %u", m->n_heads);
        return NULL;
    }
    pk_qnn *e = calloc(1, sizeof *e);
    if (!e) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    if (pthread_mutex_init(&e->run, NULL)) {
        free(e);
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    lengths(e, m, frames);
    /* PIQUITO_QNN_LAYERS=k: the graph through layer k only (0, the
     * subsampling), its stream the output, to find where the NPU's
     * numbers part from the CPU's (encoder.c's PIQUITO_QNN_CHECK) */
    const char *nl = getenv("PIQUITO_QNN_LAYERS");
    if (nl) {
        char *end = (char *)nl;
        unsigned long k = 0;
        if (nl[0] >= '0' && nl[0] <= '9')
            k = strtoul(nl, &end, 10);
        if (end == nl || *end || k > m->n_layers) {
            snprintf(err, errlen, "PIQUITO_QNN_LAYERS is a number of the encoder's layers, 0 to its %u", m->n_layers);
            pk_qnn_free(e);
            return NULL;
        }
        e->layers = (uint32_t)k;
        if (e->layers < m->n_layers)
            e->n_out = 1u;
        if (m->ga && e->layers < m->n_layers) {
            snprintf(err, errlen, "PIQUITO_QNN_LAYERS: GigaAM's graph is the whole encoder");
            pk_qnn_free(e);
            return NULL;
        }
    }
    if (m->ga && ga_form() < 0) {
        snprintf(err, errlen, "PIQUITO_QNN_SIGMOID is exp, native or tanh");
        pk_qnn_free(e);
        return NULL;
    }
    if (m->ga && !e->n_cond) {
        snprintf(err, errlen, "the QNN graph is made for GigaAM's language input, which this model has none of");
        pk_qnn_free(e);
        return NULL;
    }
    if (m->encoder_coreml && e->layers < m->n_layers) {
        snprintf(err, errlen, "PIQUITO_QNN_LAYERS is checked against the CPU's encoder, which the model leaves out");
        pk_qnn_free(e);
        return NULL;
    }
    target t;
    const int other = target_from_env(&t);
    if (other < 0) {
        snprintf(err, errlen, "PIQUITO_QNN_TARGET is soc,arch,vtcm,dlbc,signed, as a phone's PIQUITO_QNN_LOG gives it");
        pk_qnn_free(e);
        return NULL;
    }
    if (open_device(e, other ? &t : NULL, err, errlen)) {
        pk_qnn_free(e);
        return NULL;
    }
    e->other = other;
    /* the NPU the graph is for: the one named, else this one */
    if (other)
        target_words(&t.ext, e->chip, sizeof e->chip);
    else if (own_chip(e, e->chip, sizeof e->chip))
        e->chip[0] = 0;
    if (!other) {
        platform_log(e);
        power(e);
    }
    if (!cache || read_cache(e, m, cache, err, errlen))
        if (m->encoder_coreml || compile(e, m, cache, err, errlen)) {
            pk_qnn_free(e);
            return NULL;
        }
    /* the inputs' and outputs' buffers, of their shapes' sizes */
    const int nio = (int)io_count(e);
    for (int k = 0; k < nio; k++) {
        uint32_t d[4];
        const size_t n = count(io_shape(e, k, d), d);
        float **p = k < 5 ? &e->buf[k] : &e->x[k - 5];
        *p = calloc(n, sizeof(float));
        if (!*p) {
            snprintf(err, errlen, "out of memory");
            pk_qnn_free(e);
            return NULL;
        }
        io(e, k)->v1.clientBuf.data = *p;
        io(e, k)->v1.clientBuf.dataSize = (uint32_t)(n * sizeof(float));
    }
    return e;
}

void pk_qnn_free(pk_qnn *e) {
    if (!e)
        return;
    if (e->context)
        e->q.contextFree(e->context, NULL);
    if (e->power)
        e->perf->destroyPowerConfigId(e->power);
    if (e->device)
        e->q.deviceFree(e->device);
    if (e->backend)
        e->q.backendFree(e->backend);
    if (e->log)
        e->q.logFree(e->log);
    for (int k = 0; k < 5; k++)
        free(e->buf[k]);
    for (int k = 0; k < PK_QNN_MAX_OUT; k++)
        free(e->x[k]);
    /* libQnnHtp.so stays loaded: QNN's documentation has it loaded once a
     * process */
    pthread_mutex_destroy(&e->run);
    free(e);
}

uint32_t pk_qnn_frames(const pk_qnn *e) { return e->T0; }

uint32_t pk_qnn_layers(const pk_qnn *e) { return e->layers; }

uint32_t pk_qnn_cond_len(const pk_qnn *e) { return e->n_cond; }

/* pk_qnn_encode_cond's call, and encode_taps pk_qnn_encode_taps's, with
 * e->run held */
static uint32_t encode_cond(pk_qnn *e, const float *feat, uint32_t T0, const float *cond, float *x) {
    if (T0 == 0 || T0 > e->T0 || e->other || !cond)
        return 0;
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2;
    memcpy(e->buf[0], feat, (size_t)T0 * e->n_mels * sizeof(float));
    memset(e->buf[0] + (size_t)T0 * e->n_mels, 0, (size_t)(e->T0 - T0) * e->n_mels * sizeof(float));
    for (uint32_t t = 0; t < e->T0; t++)
        e->buf[1][t] = t < T0;
    for (uint32_t t = 0; t < e->T1; t++)
        e->buf[2][t] = t < T1;
    for (uint32_t t = 0; t < e->T2; t++)
        e->buf[3][t] = t < T2;
    memcpy(e->buf[4], cond, (size_t)e->n_cond * sizeof(float));
    Qnn_ProfileHandle_t prof = profile(e, 0);
    vote(e, 1);
    Qnn_ErrorHandle_t s = e->q.graphExecute(e->graph, e->in, 5, e->out, 1, prof, NULL);
    vote(e, 0);
    profile_done(e, prof);
    if (s)
        return 0;
    memcpy(x, e->x[0], (size_t)T2 * e->d * sizeof(float));
    return T2;
}

static uint32_t encode_taps(pk_qnn *e, const float *feat, uint32_t T0, float *x, float *hc, float *hb) {
    /* a graph for another chip is the cache's alone: here the CPU's
     * encoder runs (an x86 QNN would emulate the NPU's, at a fifth of real
     * time on a Ryzen 9 9950X); GigaAM's takes its language as well
     * (pk_qnn_encode_cond) */
    if (T0 == 0 || T0 > e->T0 || e->other || e->is_gigaam)
        return 0;
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    memcpy(e->buf[0], feat, (size_t)T0 * e->n_mels * sizeof(float));
    memset(e->buf[0] + (size_t)T0 * e->n_mels, 0, (size_t)(e->T0 - T0) * e->n_mels * sizeof(float));
    for (uint32_t t = 0; t < e->T1; t++)
        e->buf[1][t] = t < T1;
    for (uint32_t t = 0; t < e->T2; t++)
        e->buf[2][t] = t < T2;
    for (uint32_t t = 0; t < e->T3; t++) {
        e->buf[3][t] = t < T3;
        e->buf[4][t] = t < T3 ? 0.0f : -10000.0f;
    }
    Qnn_ProfileHandle_t prof = profile(e, 0);
    vote(e, 1);
    Qnn_ErrorHandle_t s = e->q.graphExecute(e->graph, e->in, 5, e->out, e->n_out, prof, NULL);
    vote(e, 0);
    profile_done(e, prof);
    if (s)
        return 0;
    const size_t bytes = (size_t)T3 * e->d * sizeof(float);
    memcpy(x, e->x[0], bytes);
    if (e->n_out >= 3) {
        if (hc)
            memcpy(hc, e->x[1], bytes);
        if (hb)
            memcpy(hb, e->x[2], bytes);
    }
    return T3;
}

uint32_t pk_qnn_encode_cond(pk_qnn *e, const float *feat, uint32_t T0, const float *cond, float *x) {
    if (!e->is_gigaam)
        return pk_qnn_encode_taps(e, feat, T0, x, NULL, NULL);
    pthread_mutex_lock(&e->run);
    const uint32_t Te = encode_cond(e, feat, T0, cond, x);
    pthread_mutex_unlock(&e->run);
    return Te;
}

uint32_t pk_qnn_encode_taps(pk_qnn *e, const float *feat, uint32_t T0, float *x, float *hc, float *hb) {
    pthread_mutex_lock(&e->run);
    const uint32_t Te = encode_taps(e, feat, T0, x, hc, hb);
    pthread_mutex_unlock(&e->run);
    return Te;
}

uint32_t pk_qnn_encode(pk_qnn *e, const float *feat, uint32_t T0, float *x) {
    return pk_qnn_encode_taps(e, feat, T0, x, NULL, NULL);
}
