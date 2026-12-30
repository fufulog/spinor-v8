#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>

/* Pure-C streaming converter: TinyStoriesV2-GPT4-train.txt -> ts_train_500m.bin
   Matches ts_train.bin exactly: splits on "<|endoftext|>", strips leading/trailing
   whitespace on each story, joins complete stories with 0x00, drops trailing partial story. */
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.txt> <out.bin>\n", argv[0]);
        return 1;
    }
    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror(argv[1]); return 1; }
    fseek(fin, 0, SEEK_END);
    size_t flen = (size_t)ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(flen + 1);
    if (!buf) { fprintf(stderr, "OOM %zu\n", flen); return 1; }
    if (fread(buf, 1, flen, fin) != flen) { perror("fread"); return 1; }
    buf[flen] = 0;
    fclose(fin);

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror(argv[2]); return 1; }
    static uint8_t outbuf[1 << 20];
    size_t opos = 0;

    const char *sep = "<|endoftext|>";
    size_t seplen = 13;
    size_t pos = 0, n_docs = 0, total_out = 0;
    while (pos < flen) {
        uint8_t *hit = (uint8_t *)memmem(buf + pos, flen - pos, sep, seplen);
        if (!hit) break; /* drop trailing incomplete story cleanly */
        size_t end = (size_t)(hit - buf);
        size_t s = pos, e = end;
        while (s < e && isspace(buf[s])) s++;
        while (e > s && isspace(buf[e - 1])) e--;
        if (e > s) {
            if (n_docs > 0) {
                if (opos == sizeof(outbuf)) { fwrite(outbuf, 1, opos, fout); opos = 0; }
                outbuf[opos++] = 0x00;
                total_out++;
            }
            size_t len = e - s;
            size_t off = 0;
            while (off < len) {
                size_t chunk = len - off;
                size_t room = sizeof(outbuf) - opos;
                if (chunk > room) chunk = room;
                memcpy(outbuf + opos, buf + s + off, chunk);
                opos += chunk;
                off += chunk;
                total_out += chunk;
                if (opos == sizeof(outbuf)) { fwrite(outbuf, 1, opos, fout); opos = 0; }
            }
            n_docs++;
        }
        pos = end + seplen;
    }
    if (opos > 0) fwrite(outbuf, 1, opos, fout);
    fclose(fout);
    free(buf);
    printf("Converted %s -> %s: %zu complete stories, %zu bytes (%.2f MB)\n",
           argv[1], argv[2], n_docs, total_out, (double)total_out / (1024.0 * 1024.0));
    return 0;
}
