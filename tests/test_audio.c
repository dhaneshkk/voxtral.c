/* Tests for WAV parsing and resampling. Built with the release flags, because the
 * old resampler was at its worst with -O3 -ffast-math. */
#include "voxtral_audio.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void check(int ok, const char *what, double value) {
    printf("%s: %s (%.1f)\n", ok ? "ok  " : "FAIL", what, value);
    if (!ok) failures++;
}

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

/* Build a mono 16-bit WAV with a sine tone. Returns the size. */
static size_t make_wav(uint8_t **out, uint32_t rate, double freq, size_t frames,
                       uint32_t data_size) {
    uint8_t *b = calloc(44 + frames * 2, 1);
    memcpy(b, "RIFF....WAVEfmt ", 16);
    put32(b + 16, 16);
    b[20] = 1; b[22] = 1;
    put32(b + 24, rate);
    b[34] = 16;
    memcpy(b + 36, "data", 4);
    put32(b + 40, data_size);
    for (size_t i = 0; i < frames; i++) {
        int16_t v = (int16_t)lrint(16000 * sin(2 * M_PI * fmod(freq * i / rate, 1)));
        memcpy(b + 44 + i * 2, &v, 2);
    }
    *out = b;
    return 44 + frames * 2;
}

/* SNR in dB of one second of a resampled tone, starting at second `at`. */
static double tone_snr(const float *x, double freq, int at) {
    double err = 0, sig = 0;
    for (int i = 0; i < 16000; i++) {
        size_t k = (size_t)at * 16000 + i;
        double t = 16000 / 32768.0 * sin(2 * M_PI * fmod(freq * k / 16000, 1));
        err += (x[k] - t) * (x[k] - t);
        sig += t * t;
    }
    return 10 * log10(sig / (err + 1e-30));
}

int main(void) {
    static const int rates[] = {8000, 44100, 48000};
    uint8_t *wav;
    char what[128];
    int n;

    for (int r = 0; r < 3; r++) {
        size_t frames = (size_t)rates[r] * 900;
        size_t size = make_wav(&wav, rates[r], 1000, frames, frames * 2);
        float *x = vox_parse_wav_buffer(wav, size, &n);
        check(x && n == 900 * 16000, "15 minute file has the right length", n);
        for (int at = 1; x && at < 900; at += 299) {
            double snr = tone_snr(x, 1000, at);
            snprintf(what, sizeof(what), "%d Hz: SNR in dB at %d s", rates[r], at);
            check(snr > 60, what, snr);
        }
        free(x); free(wav);
    }

    /* 10 kHz can't be represented at 16 kHz: it must be removed, not aliased. */
    size_t size = make_wav(&wav, 48000, 10000, 96000, 192000);
    float *x = vox_parse_wav_buffer(wav, size, &n);
    double p = 0;
    for (int i = 1000; i < n - 1000; i++) p += x[i] * x[i];
    p = 10 * log10(p / (n - 2000) / (pow(16000 / 32768.0, 2) / 2));
    check(p < -60, "10 kHz tone residual in dB", p);
    free(x); free(wav);

    /* Sizes left unset by a piped ffmpeg */
    uint32_t unset[] = {0, 0xFFFFFFFF};
    for (int i = 0; i < 2; i++) {
        size = make_wav(&wav, 16000, 440, 1600, unset[i]);
        x = vox_parse_wav_buffer(wav, size, &n);
        check(x && n == 1600, "unset data size uses the rest of the file", n);
        free(x); free(wav);
    }

    /* Bad sample rates are errors, not crashes */
    uint32_t bad[] = {0, 0xFFFFFFFB, 400000};
    for (int i = 0; i < 3; i++) {
        size = make_wav(&wav, 16000, 440, 1600, 3200);
        put32(wav + 24, bad[i]);
        x = vox_parse_wav_buffer(wav, size, &n);
        check(x == NULL, "bad sample rate rejected", bad[i]);
        free(x); free(wav);
    }

    printf("test_audio: %d failures\n", failures);
    return failures != 0;
}
