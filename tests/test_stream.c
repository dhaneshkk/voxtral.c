/* Streaming tests that don't need the real model.
 *
 * They run the real mel, conv stem, encoder, adapter and stream code on a tiny
 * random model (VOX_TINY_MODEL), written to a temporary directory. Only the
 * decoder network is replaced, so that tests can choose when it emits EOS and can
 * check which part of the audio it was given.
 *
 * This checks that no audio is lost on the way, not transcription quality. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define vox_decoder_forward mock_decoder_forward
#define vox_decoder_prefill mock_decoder_prefill
#define vox_adapter_forward mock_adapter_forward
#include "voxtral.c"
#undef vox_decoder_forward
#undef vox_decoder_prefill
#undef vox_adapter_forward
float *vox_adapter_forward(vox_ctx_t *ctx, const float *enc_out, int len, int *out_len);

#define MAX_TOKENS 20000
#define DELAY 6

/* ---- Mocks ---- */

static float real_out[MAX_TOKENS][VOX_DEC_DIM]; /* true adapter output */
static int n_adapter;
static int written[MAX_TOKENS];  /* times the audio token had its text written */
static int context_start;        /* first audio token the decoder context holds */
static int max_context, steps, prefills;
static int eos_after[8];         /* audio tokens at which the decoder emits EOS */
static int always_eos;
static int bad_prompt;

/* Run the real adapter, then hand the stream tokens that just carry their index. */
float *mock_adapter_forward(vox_ctx_t *ctx, const float *enc_out, int len, int *out_len) {
    float *out = vox_adapter_forward(ctx, enc_out, len, out_len);
    for (int i = 0; i < *out_len; i++) {
        memcpy(real_out[n_adapter], out + i * VOX_DEC_DIM, VOX_DEC_DIM * sizeof(float));
        out[i * VOX_DEC_DIM] = (float)n_adapter++;
    }
    return out;
}

/* Token embeddings are zero in the tiny model, so x[0] is the adapter index. */
void mock_decoder_prefill(vox_ctx_t *ctx, const float *x, int len) {
    prefills++;
    for (int i = 0; i < LEFT_PAD_TOKENS; i++)
        if ((int)x[i * VOX_DEC_DIM] != (int)x[0] + i) bad_prompt = 1;
    context_start = (int)x[LEFT_PAD_TOKENS * VOX_DEC_DIM];
    for (int i = LEFT_PAD_TOKENS; i < len; i++)
        if ((int)x[i * VOX_DEC_DIM] != context_start + i - LEFT_PAD_TOKENS) bad_prompt = 1;
    ctx->kv_cache_len = len;
}

int mock_decoder_forward(vox_ctx_t *ctx, const float *x, float *logits) {
    (void)logits;
    int pos = (int)x[0];
    steps++;
    if (++ctx->kv_cache_len > max_context) max_context = ctx->kv_cache_len;
    for (int i = 0; i < 8; i++) {
        if (eos_after[i] && pos == LEFT_PAD_TOKENS + eos_after[i]) {
            eos_after[i] = 0;
            return TOKEN_EOS;
        }
    }
    if (always_eos) return TOKEN_EOS;
    if (pos - DELAY >= context_start) written[pos - DELAY]++;
    return TOKEN_TEXT_MIN;
}

/* ---- Tiny model files ---- */

typedef struct { char name[160]; int d0, d1, d2; int zero; } tensor_def_t;
static tensor_def_t defs[256];
static int n_defs;

static void def(int d0, int d1, int d2, const char *fmt, int layer) {
    tensor_def_t *t = &defs[n_defs++];
    snprintf(t->name, sizeof(t->name), fmt, layer);
    t->d0 = d0; t->d1 = d1; t->d2 = d2; t->zero = 0;
}

static void define_model(void) {
    #define EMB "mm_streams_embeddings.embedding_module."
    #define ENC EMB "whisper_encoder."
    #define LAYER ENC "transformer.layers.%d."
    int e = VOX_ENC_DIM, d = VOX_DEC_DIM;
    int eq = VOX_ENC_HEADS * VOX_ENC_HEAD_DIM;
    int dq = VOX_DEC_HEADS * VOX_DEC_HEAD_DIM, dkv = VOX_DEC_KV_HEADS * VOX_DEC_HEAD_DIM;
    def(VOX_VOCAB_SIZE, d, 1, EMB "tok_embeddings.weight%.0d", 0);
    defs[0].zero = 1;
    def(d, e * VOX_DOWNSAMPLE, 1, EMB "audio_language_projection.0.weight%.0d", 0);
    def(d, d, 1, EMB "audio_language_projection.2.weight%.0d", 0);
    def(e, VOX_MEL_BINS, 3, ENC "conv_layers.0.conv.weight%.0d", 0);
    def(e, 1, 1, ENC "conv_layers.0.conv.bias%.0d", 0);
    def(e, e, 3, ENC "conv_layers.1.conv.weight%.0d", 0);
    def(e, 1, 1, ENC "conv_layers.1.conv.bias%.0d", 0);
    def(e, 1, 1, ENC "transformer.norm.weight%.0d", 0);
    def(d, 1, 1, "norm.weight%.0d", 0);
    for (int i = 0; i < VOX_ENC_LAYERS; i++) {
        def(eq, e, 1, LAYER "attention.wq.weight", i);
        def(eq, e, 1, LAYER "attention.wk.weight", i);
        def(eq, e, 1, LAYER "attention.wv.weight", i);
        def(e, eq, 1, LAYER "attention.wo.weight", i);
        def(eq, 1, 1, LAYER "attention.wq.bias", i);
        def(eq, 1, 1, LAYER "attention.wv.bias", i);
        def(e, 1, 1, LAYER "attention.wo.bias", i);
        def(e, 1, 1, LAYER "attention_norm.weight", i);
        def(VOX_ENC_HIDDEN, e, 1, LAYER "feed_forward.w1.weight", i);
        def(e, VOX_ENC_HIDDEN, 1, LAYER "feed_forward.w2.weight", i);
        def(VOX_ENC_HIDDEN, e, 1, LAYER "feed_forward.w3.weight", i);
        def(e, 1, 1, LAYER "feed_forward.w2.bias", i);
        def(e, 1, 1, LAYER "ffn_norm.weight", i);
    }
    for (int i = 0; i < VOX_DEC_LAYERS; i++) {
        def(VOX_ADA_NORM_DIM, d, 1, "layers.%d.ada_rms_norm_t_cond.0.weight", i);
        def(d, VOX_ADA_NORM_DIM, 1, "layers.%d.ada_rms_norm_t_cond.2.weight", i);
        def(dq, d, 1, "layers.%d.attention.wq.weight", i);
        def(dkv, d, 1, "layers.%d.attention.wk.weight", i);
        def(dkv, d, 1, "layers.%d.attention.wv.weight", i);
        def(d, dq, 1, "layers.%d.attention.wo.weight", i);
        def(d, 1, 1, "layers.%d.attention_norm.weight", i);
        def(VOX_DEC_HIDDEN, d, 1, "layers.%d.feed_forward.w1.weight", i);
        def(d, VOX_DEC_HIDDEN, 1, "layers.%d.feed_forward.w2.weight", i);
        def(VOX_DEC_HIDDEN, d, 1, "layers.%d.feed_forward.w3.weight", i);
        def(d, 1, 1, "layers.%d.ffn_norm.weight", i);
    }
}

static char dir[] = "/tmp/voxtral_test_XXXXXX";

static void write_file(const char *name, const void *data, size_t len) {
    char path[256];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(data, 1, len, f) != len) { perror(path); exit(1); }
    fclose(f);
}

static void write_safetensors(const char *json, const void *data, size_t data_len) {
    uint64_t hlen = strlen(json);
    char *buf = malloc(8 + hlen + data_len);
    memcpy(buf, &hlen, 8);
    memcpy(buf + 8, json, hlen);
    if (data_len) memcpy(buf + 8 + hlen, data, data_len);
    write_file("consolidated.safetensors", buf, 8 + hlen + data_len);
    free(buf);
}

/* Write the model, leaving out tensor `skip` and halving tensor `shrink` (-1: none). */
static void write_model(int skip, int shrink) {
    size_t total = 0, off = 0, len = 1;
    for (int i = 0; i < n_defs; i++)
        total += (size_t)defs[i].d0 * defs[i].d1 * defs[i].d2 * 2;
    uint16_t *data = calloc(total, 1);
    char *json = malloc((size_t)n_defs * 300 + 16);
    strcpy(json, "{");
    srand(1);
    for (int i = 0; i < n_defs; i++) {
        if (i == skip) continue;
        tensor_def_t *t = &defs[i];
        int d0 = (i == shrink) ? t->d0 / 2 : t->d0;
        size_t n = (size_t)d0 * t->d1 * t->d2;
        for (size_t j = 0; j < n && !t->zero; j++) {
            float v = ((float)rand() / (float)RAND_MAX - 0.5f) * 0.4f;
            uint32_t bits;
            memcpy(&bits, &v, 4);
            data[off / 2 + j] = (uint16_t)(bits >> 16);
        }
        len += sprintf(json + len, "%s\"%s\":{\"dtype\":\"BF16\",\"shape\":[%d,%d,%d],"
                       "\"data_offsets\":[%zu,%zu]}", len > 1 ? "," : "",
                       t->name, d0, t->d1, t->d2, off, off + n * 2);
        off += n * 2;
    }
    json[len++] = '}';
    while (len % 8) json[len++] = ' '; /* keep tensors aligned */
    json[len] = '\0';
    write_safetensors(json, data, off);
    free(json); free(data);
}

/* ---- Tests ---- */

static int failures;

static void check(int ok, const char *what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) failures++;
}

typedef struct {
    double seconds, feed, interval;
    int continuous;
    int metal_cache;    /* fixed-size encoder KV cache, as with the Metal backend */
    int flush_at;       /* call vox_stream_flush() after this many seconds */
} run_t;

/* Feed noise and return the number of audio tokens whose text was never written. */
static int run(run_t r) {
    n_adapter = max_context = steps = prefills = bad_prompt = 0;
    memset(written, 0, sizeof(written));
    vox_ctx_t *ctx = vox_load(dir);
    if (!ctx) { printf("FAIL: can't load the tiny model\n"); exit(1); }
    if (r.metal_cache) {
        vox_encoder_kv_cache_preallocate(ctx, VOX_ENC_WINDOW + VOX_ENC_MAX_CHUNK);
        ctx->enc_kv_cache_is_shared = 1;
    }
    vox_stream_t *s = vox_stream_init(ctx);
    vox_stream_set_continuous(s, r.continuous);
    if (r.interval > 0) vox_set_processing_interval(s, (float)r.interval);

    int total = (int)(r.seconds * 16000), chunk = (int)(r.feed * 16000), err = 0;
    float *audio = malloc((size_t)total * sizeof(float));
    srand(2);
    for (int i = 0; i < total; i++) audio[i] = (float)rand() / (float)RAND_MAX - 0.5f;
    for (int i = 0; i < total; i += chunk) {
        err |= vox_stream_feed(s, audio + i, total - i < chunk ? total - i : chunk);
        if (r.flush_at && i + chunk == r.flush_at * 16000) err |= vox_stream_flush(s);
    }
    err |= vox_stream_finish(s);
    if (err) printf("  stream reported an error\n");

    int lost = 0, tokens = (total + 1279) / 1280;
    for (int i = 0; i < tokens; i++) lost += !written[LEFT_PAD_TOKENS + i];
    if (lost) printf("  %.2f s of %.2f s of audio lost\n", lost * 0.08, r.seconds);
    if (bad_prompt) { printf("  malformed decoder prompt\n"); lost++; }
    free(audio);
    vox_stream_free(s);
    vox_free(ctx);
    return lost;
}

static void test_chunking(void) {
    static float ref[MAX_TOKENS][VOX_DEC_DIM];
    char what[128];
    check(run((run_t){.seconds = 30, .feed = 1, .metal_cache = 1}) == 0, "1 s feeds");
    int n_ref = n_adapter;
    memcpy(ref, real_out, sizeof(ref));

    /* However audio is split, the network output must be the same. */
    static const run_t runs[] = {
        {.seconds = 30, .feed = 30, .metal_cache = 1},
        {.seconds = 30, .feed = 30},
        {.seconds = 30, .feed = 1, .interval = 5, .metal_cache = 1},
        {.seconds = 30, .feed = 1, .interval = 6, .metal_cache = 1},
        {.seconds = 30, .feed = 1, .interval = 20, .metal_cache = 1},
        {.seconds = 30, .feed = 0.01, .interval = 0.01},
        {.seconds = 30, .feed = 0.02, .interval = 0.02},
        {.seconds = 30, .feed = 0.03, .interval = 0.03},
        {.seconds = 30, .feed = 0.05, .interval = 0.05},
        {.seconds = 30, .feed = 0.1, .interval = 0.1},
    };
    for (size_t i = 0; i < sizeof(runs) / sizeof(runs[0]); i++) {
        snprintf(what, sizeof(what), "feed %.2f s, interval %.2f s%s: nothing lost",
                 runs[i].feed, runs[i].interval, runs[i].metal_cache ? ", Metal cache" : "");
        check(run(runs[i]) == 0, what);
        float diff = 0;
        for (int t = 0; t < n_ref; t++)
            for (int j = 0; j < VOX_DEC_DIM; j++)
                diff = fmaxf(diff, fabsf(ref[t][j] - real_out[t][j]));
        snprintf(what, sizeof(what), "  same adapter output (max diff %.1e)", diff);
        check(n_adapter == n_ref && diff < 1e-3f, what);
    }
}

static void test_restarts(void) {
    for (int continuous = 0; continuous < 2; continuous++) {
        for (int one_shot = 0; one_shot < 2; one_shot++) {
            char what[128];
            eos_after[0] = 6; eos_after[1] = 250; eos_after[2] = 252; eos_after[3] = 600;
            int lost = run((run_t){.seconds = 60, .feed = one_shot ? 60 : 1,
                                   .continuous = continuous});
            snprintf(what, sizeof(what), "EOS during the audio, continuous=%d, one shot=%d",
                     continuous, one_shot);
            check(lost == 0 && prefills == 5, what);
        }
    }

    eos_after[0] = 757; /* 60 s are 750 tokens */
    check(run((run_t){.seconds = 60, .feed = 1}) == 0 && prefills == 1, "EOS after the audio ends decoding");

    eos_after[0] = 380; /* inside the padding added by the flush at 30 s */
    check(run((run_t){.seconds = 60, .feed = 1, .flush_at = 30}) == 0 && prefills == 2, "EOS while flushing: decoding resumes with new audio");

    always_eos = 1; /* nothing is written in this case */
    run((run_t){.seconds = 60, .feed = 60});
    check(steps < 750, "a decoder that only emits EOS terminates");
    run((run_t){.seconds = 60, .feed = 0.25, .continuous = 1});
    check(steps < 750, "same on a live stream");
    always_eos = 0;

    check(run((run_t){.seconds = 200, .feed = 0.256, .continuous = 1}) == 0 && prefills == 2,
          "200 s live stream: a KV restart loses nothing");
    check(run((run_t){.seconds = 200, .feed = 200, .continuous = 1}) == 0 &&
          max_context <= STREAM_MAX_DECODE_KV + 1, "same in one shot, bounded KV cache");
}

static int load_fails(void) {
    vox_ctx_t *ctx = vox_load(dir);
    vox_free(ctx);
    return ctx == NULL;
}

static void test_bad_files(void) {
    int missing_ok = 1, shape_ok = 1;
    printf("Loading damaged files, error messages are expected\n");
    for (int i = 0; i < n_defs; i++) {
        write_model(i, -1);
        missing_ok &= load_fails();
        write_model(-1, i);
        shape_ok &= load_fails();
    }
    check(missing_ok, "any missing tensor fails the load");
    check(shape_ok, "any wrong tensor size fails the load");

    /* Every truncation of a valid header, and a truncated escape */
    const char *json = "{\"__metadata__\":{\"a\":\"b\"},\"t\\n\":{\"dtype\":\"BF16\","
                       "\"shape\":[2,2],\"data_offsets\":[0,8]}}";
    char cut[256], path[256];
    int ok = 1;
    for (size_t n = 0; n <= strlen(json); n++) {
        snprintf(cut, sizeof(cut), "%.*s", (int)n, json);
        write_safetensors(cut, "12345678", 8);
        ok &= load_fails();
    }
    write_safetensors("{\"t\":{\"dtype\":\"BF16\",\"shape\":[4294967296,4294967296],"
                      "\"data_offsets\":[0,8]}}", "12345678", 8);
    ok &= load_fails();
    check(ok, "damaged safetensors headers fail the load");

    snprintf(path, sizeof(path), "%s/bad.json", dir);
    json = "{\"config\":{\"a\\\"\":[\"\\\\\"]},\"l\":[\"\\\"\"],\"vocab\":[{\"rank\":0,"
           "\"token_bytes\":\"eA==\",\"token_str\":\"\\u0041\\n\"}]}";
    for (size_t n = 1; n <= strlen(json); n++) {
        write_file("bad.json", json, n);
        vox_tokenizer_free(vox_tokenizer_load(path));
    }
    check(1, "damaged tokenizer files don't crash");
    remove(path);
}

int main(void) {
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }
    define_model();
    write_model(-1, -1);
    const char *tok = "{\"vocab\":[{\"rank\":0,\"token_bytes\":\"eA==\"}]}";
    write_file("tekken.json", tok, strlen(tok));

    test_chunking();
    test_restarts();
    test_bad_files();

    char path[256];
    snprintf(path, sizeof(path), "%s/tekken.json", dir); remove(path);
    snprintf(path, sizeof(path), "%s/consolidated.safetensors", dir); remove(path);
    rmdir(dir);
    printf("test_stream: %d failures\n", failures);
    return failures != 0;
}
