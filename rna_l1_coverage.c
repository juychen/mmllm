/* rna_l1_coverage.c -- single-pass per-cell-type (L1) coverage accumulation from a
 * coordinate-sorted SAM stream (stdin), e.g. `samtools view merged.bam | this`.
 *
 * For every alignment whose CB tag matches one of the supplied per-L1 barcode
 * lists, the aligned blocks (CIGAR M/=/X, skipping N and soft clips) add their
 * overlap length to the bin that contains them -- the same convention as
 * deeptools bamCoverage --binSize N on a barcode-subset BAM (blocks mode, no
 * read extension, no fragment merge).  The CPM denominator is left to the
 * caller (see totals.tsv).
 *
 * Output, one per L1: <prefix>.<L1>.bin holding, per chromosome in header
 * order: uint32 name_len | name | uint32 nbin | uint32[nbin] coverage bases.
 * Plus <prefix>.meta.tsv and <prefix>.totals.tsv.
 *
 * build: gcc -O2 -o rna_l1_coverage rna_l1_coverage.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define MAXL1 16
#define MAXCHROM 512

typedef struct { char *name; uint32_t len; } Chrom;
static Chrom chroms[MAXCHROM];
static int nchrom = 0;

static uint64_t enc_bc(const char *s, int *ok) {
    uint64_t k = 0; int i = 0;
    for (; i < 31 && s[i]; i++) {
        char c = s[i];
        if (c == '-' || c == ' ') break;
        uint8_t v;
        switch (c) {
            case 'A': v = 0; break; case 'C': v = 1; break;
            case 'G': v = 2; break; case 'T': v = 3; break;
            default: *ok = 0; return 0;
        }
        k |= ((uint64_t)v) << (2 * i);
    }
    if (i < 12) { *ok = 0; return 0; }
    *ok = 1;
    return k | ((uint64_t)1 << 62);
}

typedef struct { uint64_t *keys; int32_t *vals; uint32_t mask; } Hash;

static void hash_init(Hash *h, uint32_t want) {
    uint32_t n = 1; while (n < want * 2u) n <<= 1;
    h->keys = calloc(n, sizeof(uint64_t));
    h->vals = calloc(n, sizeof(int32_t));
    h->mask = n - 1;
}
static void hash_put(Hash *h, uint64_t k, int32_t v) {
    uint32_t i = (uint32_t)((k * 1099511628211ULL) >> 18) & h->mask;
    while (h->keys[i]) { if (h->keys[i] == k) return; i = (i + 1) & h->mask; }
    h->keys[i] = k; h->vals[i] = v;
}
static int32_t hash_get(Hash *h, uint64_t k) {
    uint32_t i = (uint32_t)((k * 1099511628211ULL) >> 18) & h->mask;
    while (h->keys[i]) {
        if (h->keys[i] == k) return h->vals[i];
        i = (i + 1) & h->mask;
    }
    return -1;
}

int main(int argc, char **argv) {
    const char *prefix = NULL;
    uint32_t bin = 25;
    int nl1 = 0;
    char *l1name[MAXL1]; const char *l1file[MAXL1];
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--prefix")) prefix = argv[++i];
        else if (!strcmp(argv[i], "--bin")) bin = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--l1")) {
            char *s = argv[++i];
            char *p = strchr(s, ':');
            if (!p || nl1 >= MAXL1) { fprintf(stderr, "bad --l1 %s\n", s); return 1; }
            *p = 0; l1name[nl1] = s; l1file[nl1] = p + 1; nl1++;
        }
    }
    if (!prefix || !nl1) { fprintf(stderr, "usage: --prefix P --bin 25 --l1 NAME:FILE ...\n"); return 1; }

    Hash H; hash_init(&H, 1u << 20);
    uint64_t *nbc = calloc((size_t)nl1, sizeof(uint64_t));
    for (int l = 0; l < nl1; l++) {
        FILE *f = fopen(l1file[l], "r");
        if (!f) { fprintf(stderr, "cannot open %s\n", l1file[l]); return 1; }
        char buf[256];
        while (fgets(buf, sizeof buf, f)) {
            char *c = strpbrk(buf, "\r\n ");
            if (c) *c = 0;
            if (!buf[0]) continue;
            int ok; uint64_t k = enc_bc(buf, &ok);
            if (!ok) continue;
            hash_put(&H, k, l);
            nbc[l]++;
        }
        fclose(f);
    }

    FILE *out[MAXL1];
    for (int l = 0; l < nl1; l++) {
        char p[4096];
        snprintf(p, sizeof p, "%s.%s.bin", prefix, l1name[l]);
        out[l] = fopen(p, "wb");
        if (!out[l]) { perror(p); return 1; }
        setvbuf(out[l], NULL, _IOFBF, 1 << 22);
    }

    char curname[128] = "";
    uint32_t curlen = 0, nbin = 0;
    uint32_t *arr[MAXL1];
    for (int l = 0; l < nl1; l++) arr[l] = NULL;
    int have_chrom = 0;

    char *line = NULL; size_t cap = 0; ssize_t n;
    uint64_t n_reads = 0, n_hit = 0, n_total = 0;
    uint64_t *hits = calloc((size_t)nl1, sizeof(uint64_t));

    while ((n = getline(&line, &cap, stdin)) > 0) {
        if (line[0] == '@') {
            if (!strncmp(line, "@SQ", 3)) {
                char *sn = strstr(line, "\tSN:"), *ln = strstr(line, "\tLN:");
                if (sn && ln && nchrom < MAXCHROM) {
                    sn += 4;
                    char *e = sn; while (*e && *e != '\t' && *e != '\n') e++;
                    chroms[nchrom].name = strndup(sn, (size_t)(e - sn));
                    chroms[nchrom].len = (uint32_t)strtoul(ln + 4, NULL, 10);
                    nchrom++;
                }
            }
            continue;
        }
        if (!line[0] || line[0] == '\n') continue;

        char *f[11]; int nf = 0; char *p = line;
        while (nf < 11 && p) {
            f[nf++] = p;
            char *q = strchr(p, '\t');
            if (!q) { p = NULL; break; }
            *q = 0; p = q + 1;
        }
        if (nf < 6) continue;
        int flag = atoi(f[1]);
        if (flag & 0x4) continue;   /* deeptools counts secondary/supplementary/duplicates */
        n_total++;
        const char *rname = f[2];
        if (rname[0] == '*') continue;

        if (strcmp(curname, rname)) {
            if (have_chrom) {
                for (int l = 0; l < nl1; l++) {
                    uint32_t nl = (uint32_t)strlen(curname);
                    fwrite(&nl, 4, 1, out[l]);
                    fwrite(curname, 1, nl, out[l]);
                    fwrite(&nbin, 4, 1, out[l]);
                    fwrite(arr[l], 4, nbin, out[l]);
                    memset(arr[l], 0, (size_t)nbin * 4);
                }
            }
            strncpy(curname, rname, sizeof curname - 1);
            curname[sizeof curname - 1] = 0;
            curlen = 0;
            for (int i = 0; i < nchrom; i++)
                if (!strcmp(chroms[i].name, curname)) { curlen = chroms[i].len; break; }
            nbin = curlen ? (curlen + bin - 1) / bin : 0;
            have_chrom = nbin > 0;
            if (have_chrom) {
                for (int l = 0; l < nl1; l++) {
                    arr[l] = realloc(arr[l], (size_t)nbin * 4);
                    memset(arr[l], 0, (size_t)nbin * 4);
                }
            }
        }
        if (!have_chrom) continue;

        int l = -1;
        for (char *t = p; t && *t; ) {
            if (t[0] == 'C' && t[1] == 'B' && t[2] == ':' && t[3] == 'Z' && t[4] == ':') {
                int ok; uint64_t k = enc_bc(t + 5, &ok);
                if (ok) l = hash_get(&H, k);
                break;
            }
            char *q = strchr(t, '\t');
            if (!q) break;
            t = q + 1;
        }
        if (l < 0) continue;
        n_reads++; n_hit++; hits[l]++;

        long pos = atol(f[3]) - 1;
        const char *c = f[5];
        while (*c) {
            long len = 0;
            while (*c >= '0' && *c <= '9') { len = len * 10 + (*c - '0'); c++; }
            char op = *c; if (op) c++;
            if (op == 'M' || op == '=' || op == 'X') {
                long a = pos < 0 ? 0 : pos;
                long b = pos + len;
                if (b > (long)curlen) b = (long)curlen;
                if (b > a) {
                    uint32_t i0 = (uint32_t)(a / bin), i1 = (uint32_t)((b - 1) / bin);
                    if (i1 >= nbin) i1 = nbin - 1;
                    for (uint32_t i = i0; i <= i1; i++) arr[l][i] += 1;
                }
                pos = b;
            } else if (op == 'N' || op == 'D') {
                pos += len;
            }
        }
    }
    if (have_chrom) {
        for (int l = 0; l < nl1; l++) {
            uint32_t nl = (uint32_t)strlen(curname);
            fwrite(&nl, 4, 1, out[l]);
            fwrite(curname, 1, nl, out[l]);
            fwrite(&nbin, 4, 1, out[l]);
            fwrite(arr[l], 4, nbin, out[l]);
        }
    }
    for (int l = 0; l < nl1; l++) fclose(out[l]);
    if (nchrom == 0) { fprintf(stderr, "FATAL: no @SQ header seen -- prepend `samtools view -H BAM`\n"); return 2; }

    char mp[4096];
    snprintf(mp, sizeof mp, "%s.meta.tsv", prefix);
    FILE *mf = fopen(mp, "w");
    fprintf(mf, "#bin\t%u\n", bin);
    for (int i = 0; i < nchrom; i++) fprintf(mf, "%s\t%u\n", chroms[i].name, chroms[i].len);
    fclose(mf);

    snprintf(mp, sizeof mp, "%s.totals.tsv", prefix);
    FILE *tf = fopen(mp, "w");
    fprintf(tf, "l1\tn_barcodes\tn_reads_assigned\n");
    for (int l = 0; l < nl1; l++)
        fprintf(tf, "%s\t%llu\t%llu\n", l1name[l],
                (unsigned long long)nbc[l], (unsigned long long)hits[l]);
    fprintf(tf, "TOTAL_BARCODED_READS\t-\t%llu\n", (unsigned long long)n_reads);
    fprintf(tf, "TOTAL_READS\t-\t%llu\n", (unsigned long long)n_total);
    fclose(tf);
    fprintf(stderr, "total_reads=%llu barcoded_reads=%llu\n", (unsigned long long)n_total, (unsigned long long)n_reads);
    return 0;
}
